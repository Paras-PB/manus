"""Metric learning with manuscript-disjoint model selection."""
import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dataset import manifest
from audit import audit
from encoder import SIZE, VERSION, augment, build_encoder, cache_page, encode
from decision import pairs, calibrate, report, sequences


def select(rows, split):
    return [r for r in rows if r["split"]==split]


def embeddings(model, rows):
    model.eval()
    return np.stack([encode(model,np.load(r["tiles"])) for r in rows])


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(choice)


def supcon_loss(z: torch.Tensor, y: torch.Tensor, temperature: float = 0.08) -> torch.Tensor:
    """Supervised contrastive loss with safe diagonal and empty-positive masking."""
    zf = F.normalize(z.float(), dim=-1)
    n = zf.shape[0]
    if n < 2:
        return zf.sum() * 0.0
    self_mask = torch.eye(n, device=zf.device, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~self_mask
    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return zf.sum() * 0.0
    sim = (zf @ zf.T) / temperature
    logits = sim[valid]
    self_m = self_mask[valid]
    pos_m = pos_mask[valid]
    row_max = logits.masked_fill(self_m, float("-inf")).max(dim=1, keepdim=True).values.detach()
    shifted = logits - row_max
    exp_shifted = torch.exp(shifted.clamp(max=80.0)).masked_fill(self_m, 0.0)
    log_denom = torch.log(exp_shifted.sum(dim=1, keepdim=True).clamp_min(1e-12))
    log_prob = shifted - log_denom
    mean_log_pos = (log_prob * pos_m).sum(dim=1) / pos_counts[valid]
    return -mean_log_pos.mean()


def multi_similarity_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 50.0,
    base: float = 0.5,
    eps: float = 0.1,
) -> torch.Tensor:
    """Multi-Similarity loss (Wang et al., 2019) with stable logsumexp reduction."""
    zf = F.normalize(z.float(), dim=-1)
    n = zf.shape[0]
    if n < 2:
        return zf.sum() * 0.0
    self_mask = torch.eye(n, device=zf.device, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~self_mask
    neg_mask = y[:, None] != y[None, :]
    has_pos = pos_mask.any(dim=1)
    has_neg = neg_mask.any(dim=1)
    if not (has_pos.any() or has_neg.any()):
        return zf.sum() * 0.0
    sim = zf @ zf.T
    min_pos = sim.masked_fill(~pos_mask, float("inf")).min(dim=1, keepdim=True).values
    max_neg = sim.masked_fill(~neg_mask, float("-inf")).max(dim=1, keepdim=True).values
    pos_bound = torch.where(has_neg[:, None], max_neg, torch.full_like(max_neg, float("inf")))
    neg_bound = torch.where(has_pos[:, None], min_pos, torch.full_like(min_pos, float("-inf")))
    mined_pos = pos_mask & (sim - eps < pos_bound)
    mined_neg = neg_mask & (sim + eps > neg_bound)
    zeros = torch.zeros((n, 1), device=zf.device, dtype=zf.dtype)
    pos_logits = (-alpha * (sim - base)).masked_fill(~mined_pos, float("-inf"))
    neg_logits = (beta * (sim - base)).masked_fill(~mined_neg, float("-inf"))
    pos_term = torch.logsumexp(torch.cat((zeros, pos_logits), dim=1), dim=1) / alpha
    neg_term = torch.logsumexp(torch.cat((zeros, neg_logits), dim=1), dim=1) / beta
    active = has_pos | has_neg
    return (pos_term + neg_term)[active].mean()


def sample(pool, same_book, rng, count, hard_book_prob: float = 0.65):
    # Inject hard negatives when the training set has a multi-hand book.
    hands = list(pool)
    chosen = []
    if same_book and count >= 2 and rng.random() < hard_book_prob:
        chosen = list(rng.choice(same_book[rng.integers(len(same_book))],2,replace=False))
    rest = [h for h in hands if h not in chosen]
    chosen.extend(rng.choice(rest,count-len(chosen),replace=False))
    pages = []
    for h in chosen:
        choices = pool[h]
        u = choices[rng.integers(len(choices))]
        other = [r for r in choices if r["book"]!=u["book"]]
        other = other or [r for r in choices if r is not u]
        v = other[rng.integers(len(other))]
        for row in (u,v):
            pages.append(augment(np.load(row["tiles"]),rng))
    return torch.from_numpy(np.stack(pages)),torch.tensor([hands.index(h) for h in chosen]).repeat_interleave(2)


def export_onnx(model: torch.nn.Module, out_path: Path) -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("ONNX export requested, but the 'onnx' package is not installed.") from exc
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randint(0, 256, (1, 4, SIZE, SIZE), dtype=torch.uint8)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(out_path),
        input_names=["tiles"],
        output_names=["embedding"],
        dynamic_axes={"tiles": {0: "batch", 1: "num_tiles"}, "embedding": {0: "batch"}},
        opset_version=17,
    )


def _make_scheduler(opt, steps: int, warmup: int, base_lr: float = 0.002, eta_min: float = 0.00005):
    if warmup <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)
    min_ratio = eta_min / base_lr

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        if steps <= warmup:
            return 1.0
        progress = min(max(float(step_idx - warmup) / float(max(1, steps - warmup)), 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    rows = manifest(args.csv)
    targets = {r.get("target","writer") for r in rows}
    if len(targets)!=1 or not targets <= {"book","writer"}:
        raise ValueError("Use a single label type per run")
    target_type = targets.pop()
    out = Path(args.out)
    out.mkdir(exist_ok=False,parents=True)
    shutil.copyfile(args.csv,out/"split.csv")
    for i,r in enumerate(rows):
        try:
            r["tiles"] = cache_page(r)
        except ValueError as e:
            raise ValueError(f'{r["path"]} - {e}') from e
        if i%50==0:
            print("Cached",i+1,"of",len(rows),flush=True)
    train_rows,val,held = (select(rows,s) for s in ("train","val","test"))
    pool,books = {},{}
    for r in train_rows:
        pool.setdefault(r["writer"],[]).append(r)
        books.setdefault(r["book"],set()).add(r["writer"])
    multi = [sorted(g) for g in books.values() if len(g)>=2]
    model = build_encoder(args.arch).to(device=device, memory_format=torch.channels_last)
    ema_model = None
    if args.ema is not None:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
    print(
        sum(p.numel() for p in model.parameters()),
        f"encoder parameters (arch={args.arch}, device={device}, amp={use_amp}, loss={args.loss})",
        flush=True,
    )
    # Auxiliary writer prototypes stabilize tiny batches and are discarded after training.
    head = torch.nn.Parameter(torch.randn(len(pool),128,device=device))
    opt = torch.optim.AdamW([*model.parameters(),head],lr=.002,weight_decay=.01)
    schedule = _make_scheduler(opt, args.steps, args.warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = -1.
    start = time.perf_counter()
    for step in range(1,args.steps+1):
        model.train()
        x,y = sample(pool,multi,rng,min(args.batch_writers,len(pool)),args.hard_book_prob)
        x = x.to(device, non_blocking=device.type == "cuda")
        y = y.to(device, non_blocking=device.type == "cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            z = model(x)
        zf = z.float()
        if args.loss == "contrast":
            logits = zf @ zf.T
            target = torch.arange(len(zf), device=device) ^ 1
            penalized = logits - .08 * F.one_hot(target, len(zf))
            metric_loss = F.cross_entropy(penalized.fill_diagonal_(-100) / .08, target)
        elif args.loss == "supcon":
            metric_loss = supcon_loss(zf, y)
        elif args.loss == "ms":
            metric_loss = multi_similarity_loss(zf, y)
        else:
            raise ValueError(f"Unknown loss {args.loss!r}")
        identity = F.cross_entropy(16 * zf @ F.normalize(head.float()).T, y)
        loss = metric_loss + .35 * identity
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        scaler.step(opt)
        scaler.update()
        if ema_model is not None:
            # Ramp decay early so short runs do not evaluate mostly random initialization.
            ema_decay = min(args.ema, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)
        schedule.step()
        if step%args.every==0 or step==args.steps:
            eval_model = ema_model if ema_model is not None else model
            d,t = pairs(val,embeddings(eval_model,val))
            threshold,ba = calibrate(d,t)
            val_report = report(d,t,threshold)
            val_auc = float(val_report.get("auc", ba))
            record = dict(
                step=step,
                loss=float(loss.item()),
                validation=ba,
                val_ba=ba,
                val_auc=val_auc,
                threshold=threshold,
                seconds=round(time.perf_counter()-start,2),
            )
            print(record,flush=True)
            with (out/"history.jsonl").open("a") as f:
                print(json.dumps(record),file=f)
            score = val_auc if args.select == "auc" else ba
            if score>best:
                best = score
                torch.save(
                    dict(
                        model=eval_model.state_dict(),
                        version=VERSION,
                        arch=args.arch,
                        target=target_type,
                        **record,
                    ),
                    out/"best.pt",
                )
    ck = torch.load(out/"best.pt",map_location=device,weights_only=True)
    model = build_encoder(ck.get("arch","v1")).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(ck["model"])
    threshold = ck["threshold"]
    z = embeddings(model,held)
    result = dict(
        target=target_type,
        arch=ck.get("arch","v1"),
        select_metric=args.select,
        config=vars(args),
        best_step=ck["step"],
        validation=best,
        val_ba=ck.get("val_ba", ck.get("validation")),
        val_auc=ck.get("val_auc"),
        threshold=threshold,
        test=report(*pairs(held,z),threshold),
        same_book={b:report(*pairs(held,z,b),threshold)
                   for b in sorted({r["book"] for r in held})},
        artificial_sequences=sequences(held,z,threshold),
    )
    if target_type=="book":
        del result["same_book"],result["artificial_sequences"]
    if args.audit:
        result["scan_stress"] = audit(model,held,z,threshold)
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if args.export_onnx:
        try:
            export_onnx(model, out / "best.onnx")
            print(f"Exported ONNX model to {out / 'best.onnx'}", flush=True)
        except RuntimeError as exc:
            print(f"ONNX export skipped: {exc}", flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--out",default="runs/first")
    parser.add_argument("--steps",type=int,default=2500)
    parser.add_argument("--every",type=int,default=125)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--arch",choices=("v1","v2"),default="v1")
    parser.add_argument("--loss",choices=("contrast","supcon","ms"),default="contrast")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--amp",action="store_true")
    parser.add_argument("--batch-writers",type=int,default=6)
    parser.add_argument("--warmup",type=int,default=0)
    parser.add_argument("--ema",nargs="?",const=0.995,default=None,type=float)
    parser.add_argument("--hard-book-prob",type=float,default=0.65)
    parser.add_argument("--select",choices=("ba","auc"),default="ba")
    parser.add_argument("--export-onnx",action="store_true")
    args = parser.parse_args()
    if min(args.steps,args.every,args.batch_writers)<1:
        parser.error("Steps, evaluation interval, and batch-writers must be positive")
    if args.warmup<0:
        parser.error("Warmup must be non-negative")
    if args.ema is not None and not 0.0 < args.ema < 1.0:
        parser.error("EMA decay must lie strictly between 0 and 1")
    if not 0.0 <= args.hard_book_prob <= 1.0:
        parser.error("hard-book-prob must lie between 0 and 1")
    train(args)
