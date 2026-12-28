"""CPU metric learning with manuscript-disjoint model selection."""
import argparse, json, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dataset import manifest
from audit import audit
from encoder import Manus, cache_page, encode, augment, VERSION
from decision import pairs, calibrate, report, sequences


def select(rows, split):
    return [r for r in rows if r["split"]==split]


def embeddings(model, rows):
    model.eval()
    return np.stack([encode(model,np.load(r["tiles"])) for r in rows])


def sample(pool, same_book, rng, count):
    # Inject hard negatives when the training set has a multi-hand book.
    hands = list(pool)
    chosen = []
    if same_book and rng.random()<.65:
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


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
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
    model = Manus().to(memory_format=torch.channels_last)
    print(sum(p.numel() for p in model.parameters()),"encoder parameters",flush=True)
    # Auxiliary writer prototypes stabilize tiny batches and are discarded after training.
    head = torch.nn.Parameter(torch.randn(len(pool),128))
    opt = torch.optim.AdamW([*model.parameters(),head],lr=.002,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.00005)
    best = -1.
    start = time.perf_counter()
    for step in range(1,args.steps+1):
        model.train()
        x,y = sample(pool,multi,rng,min(6,len(pool)))
        z = model(x)
        logits = z@z.T
        target = torch.arange(len(z))^1
        penalized = logits - .08*F.one_hot(target,len(z))
        contrast = F.cross_entropy(penalized.fill_diagonal_(-100)/.08,target)
        identity = F.cross_entropy(16*z@F.normalize(head).T,y)
        loss = contrast + .35*identity
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        schedule.step()
        if step%args.every==0 or step==args.steps:
            d,t = pairs(val,embeddings(model,val))
            threshold,ba = calibrate(d,t)
            record = dict(step=step,loss=loss.item(),validation=ba,threshold=threshold,
                          seconds=round(time.perf_counter()-start,2))
            print(record,flush=True)
            with (out/"history.jsonl").open("a") as f:
                print(json.dumps(record),file=f)
            if ba>best:
                best = ba
                torch.save(dict(model=model.state_dict(),version=VERSION,target=target_type,**record),out/"best.pt")
    ck = torch.load(out/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(ck["model"])
    threshold = ck["threshold"]
    z = embeddings(model,held)
    result = dict(target=target_type,config=vars(args),best_step=ck["step"],validation=best,
                  threshold=threshold,test=report(*pairs(held,z),threshold),
                  same_book={b:report(*pairs(held,z,b),threshold)
                             for b in sorted({r["book"] for r in held})},
                  artificial_sequences=sequences(held,z,threshold))
    if target_type=="book":
        del result["same_book"],result["artificial_sequences"]
    if args.audit:
        result["scan_stress"] = audit(model,held,z,threshold)
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--out",default="runs/first")
    parser.add_argument("--steps",type=int,default=2500)
    parser.add_argument("--every",type=int,default=125)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    if min(args.steps,args.every)<1:
        parser.error("Steps and evaluation interval must be positive")
    train(args)
