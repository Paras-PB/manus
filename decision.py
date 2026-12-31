"""Descriptive pair and boundary metrics. Rows must correspond to distinct samples."""
import numpy as np


def pairs(rows,z,book=None):
    i,j = np.triu_indices(len(z),1)
    h = np.array([r["writer"] for r in rows])
    b = np.array([r["book"] for r in rows])
    if book is not None:
        sel = (b[i]==book)&(b[j]==book)
        i,j = i[sel], j[sel]
    return 1-(z@z.T)[i,j], h[i]!=h[j]


def calibrate(d,y):
    # Include only decision points between distinct distances, handle ties together.
    order = np.argsort(d)
    v,t = d[order], y[order]
    cuts = np.r_[0,np.flatnonzero(np.diff(v)>0)+1,len(t)]
    tp = np.r_[0,np.cumsum(t)][cuts]
    ba = .5*(1-tp/t.sum()+(cuts-tp)/(~t).sum())
    idx = cuts[ba.argmax()]
    lo = -1. if idx==0 else v[idx-1]
    hi = 3. if idx==len(v) else v[idx]
    return float((lo+hi)/2),float(ba.max())


def report(d,y,threshold):
    same,other = d[~y],d[y]
    info = {"same_pairs":len(same),"different_pairs":len(other)}
    if len(same) and len(other):
        ds = np.sort(same)
        auc = (np.searchsorted(ds,other,"left")+np.searchsorted(ds,other,"right")).mean()/(2*len(ds))
        info.update(auc=float(auc), balanced_accuracy=float(
            .5*((same<=threshold).mean()+(other>threshold).mean())),
            false_switch_rate=float((same>threshold).mean()),
            missed_change_rate=float((other<=threshold).mean()))
    return info


def local_scores(z):
    """Score all adjacent boundaries using only the first three distance diagonals."""
    n = len(z)
    signal = np.zeros(n)
    if n<2:
        return signal
    adjacent,skip,outer = [
        np.clip(1-np.einsum("ij,ij->i",z[:-i],z[i:]),0,2) for i in (1,2,3)
    ]
    signal[1:] = adjacent
    if n>=3:
        signal[1] = .75*adjacent[0]+.25*skip[0]
        signal[-1] = .75*adjacent[-1]+.25*skip[-1]
    if n>=4:
        across = np.stack([adjacent[1:-1],skip[:-1],skip[1:],outer])
        signal[2:-1] = .5*(adjacent[1:-1]+np.median(across,axis=0))
    return signal


def _representatives(indices,cap=256):
    """Keep bounded, evenly spaced coverage of long runs for return matching."""
    if len(indices)<=cap:
        return indices
    return np.asarray(indices)[np.linspace(0,len(indices)-1,cap).round().astype(int)]


def scan(z,threshold,minimum=2):
    if minimum<1:
        raise ValueError("Minimum run must be positive")
    n = len(z)
    signal = local_scores(z)
    # Mask excluded neighbors instead of comparing against every previous cut.
    allowed = np.ones(n,dtype=bool)
    allowed[:minimum] = False
    allowed[max(0,n-minimum+1):] = False
    cuts = [0,n]
    for i in np.argsort(-signal):
        if signal[i]<=threshold:
            break
        if allowed[i]:
            cuts.append(int(i))
            allowed[i-minimum+1:i+minimum] = False
    cuts.sort()
    labels = np.zeros(n,dtype=int)
    groups = []
    for a,b in zip(cuts,cuts[1:]):
        run = z[_representatives(np.arange(a,b))]
        scores = [np.median(np.clip(1-run@z[_representatives(idx)].T,0,2)) for idx in groups]
        if not scores or min(scores)>threshold:
            groups.append([])
            k = len(groups)-1
        else:
            k = int(np.argmin(scores))
        labels[a:b] = k
        groups[k].extend(range(a,b))
    return labels,signal


def sequences(rows,z,threshold,seed=92):
    rng = np.random.default_rng(seed)
    results = {}
    for book in sorted({r["book"] for r in rows}):
        pool = {}
        for i,r in enumerate(rows):
            if r["book"]==book:
                pool.setdefault(r["writer"],[]).append(i)
        trials = [(a,b) for a in pool for b in pool
                  if a!=b and len(pool[a])>=6 and len(pool[b])>=3]
        if not trials:
            continue
        hit = fp = missed = returns = clean = controls = 0
        for t in range(100):
            a,b = trials[t%len(trials)]
            u = rng.choice(pool[a],6,replace=False)
            v = rng.choice(pool[b],3,replace=False)
            labels,_ = scan(z[np.r_[u[:3],v,u[3:]]],threshold)
            pred = set((np.flatnonzero(np.diff(labels))+1).tolist())
            hit += len(pred & {3,6})
            missed += len({3,6}-pred)
            fp += len(pred-{3,6})
            returns += int(pred=={3,6} and labels[0]==labels[-1])
            if len(pool[a])>=9:
                controls += 1
                single,_ = scan(z[rng.choice(pool[a],9,replace=False)],threshold)
                clean += int(np.all(single==0))
        results[book] = dict(trials=100, exact_boundary_f1=2*hit/(2*hit+fp+missed),
                             exact_ABA=returns/100, controls=controls,
                             unchanged=clean/controls if controls else None)
    return results


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalize rows while leaving zero rows unchanged."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.zeros_like(x, dtype=np.float64)
    np.divide(x, norms, out=out, where=norms > 1e-12)
    return out


def _merge_runs(
    prefix: np.ndarray,
    ends: list[int],
    threshold: float,
) -> np.ndarray:
    """Assign shared labels to runs whose average cross-page cosine distance fits."""
    n = int(prefix.shape[0] - 1)
    labels = np.empty(n, dtype=int)
    groups: list[tuple[np.ndarray, int]] = []
    for a, b in zip(ends, ends[1:]):
        # Average cross-page cosine distance factorizes into a dot of group means.
        mean = (prefix[b] - prefix[a]) / (b - a)
        d = [1.0 - float(mean @ (total / count)) for total, count in groups]
        if not d or min(d) > threshold:
            k = len(groups)
            groups.append((np.zeros_like(mean), 0))
        else:
            k = int(np.argmin(d))
        total, count = groups[k]
        groups[k] = (total + mean * (b - a), count + b - a)
        labels[a:b] = k
    return labels


def _adaptive_penalty(x: np.ndarray, minimum: int, threshold: float | None) -> float:
    """Estimate a book-adaptive SSE penalty from first-difference noise.

    For isotropic noise with variance tau^2 = E[||x_t - mu||^2], adjacent
    differences d_t = x_{t+1} - x_t satisfy E[||d_t||^2] = 2*tau^2. Using
    0.5 * median(sq) directly estimates tau^2 with a 50% breakdown point
    against step jumps (adding MAD inflates the penalty on bimodal jump
    sequences, suppressing true changes). Multiplying by log(max(n, 2)) exceeds
    the null extreme-value SSE gain across moderate/high embedding dimensions
    while retaining power on short composite volumes.
    """
    n = len(x)
    if n > 1:
        sq = np.sum(np.diff(x, axis=0) ** 2, axis=1)
        noise_var = 0.5 * float(np.median(sq))
    else:
        noise_var = 0.0
    pen = noise_var * float(np.log(max(n, 2)))
    if threshold is not None:
        pen = max(pen, 2.0 * float(threshold) * minimum)
    elif pen <= 0.0:
        pen = 1e-12
    return float(pen)


def sustained(z, threshold, minimum=2):
    """Minimize within-run squared error plus a cost per new segment.

    For unit vectors ||a - b||^2 = 2*(1 - a@b), so splitting a minimum-length
    run off a long baseline at cosine distance `threshold` reduces SSE by up to
    2*threshold*minimum. Rows are L2-normalized internally (zero rows kept).
    This is exploratory, with no probability interpretation.
    """
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Expected 2D array of embeddings")
    n = len(x)
    if minimum < 1 or n < minimum:
        raise ValueError("Invalid minimum run")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Threshold must be finite and non-negative")
    x = _unit_rows(x)
    prefix = np.vstack((np.zeros(x.shape[1]), x.cumsum(0)))
    norm = np.r_[0., np.cumsum(np.einsum("ij,ij->i", x, x))]
    displacements = np.diff(x, axis=0)
    noise = float(np.median(np.sum(displacements ** 2, axis=1))) if n > 1 else 0.
    cost = max(2.0 * float(threshold) * minimum, noise * float(np.log(max(n, 2))))
    best, prev = np.full(n + 1, np.inf), np.zeros(n + 1, dtype=int)
    best[0] = -cost
    for stop in range(minimum, n + 1):
        start = np.arange(stop - minimum + 1)
        sums = prefix[stop] - prefix[start]
        within = np.maximum(
            0.0,
            norm[stop] - norm[start] - np.einsum("ij,ij->i", sums, sums) / (stop - start),
        )
        objective = best[start] + within + cost
        prev[stop] = objective.argmin()
        best[stop] = objective[prev[stop]]
    ends = [n]
    while ends[-1]:
        ends.append(int(prev[ends[-1]]))
    ends.reverse()
    return _merge_runs(prefix, ends, float(threshold))


def pelt(
    z: np.ndarray,
    threshold: float | None = None,
    minimum: int = 2,
    penalty: float | None = None,
    merge_threshold: float | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Globally optimal change-point detection via PELT (Killick et al. 2012).

    Minimizes sum(within_SSE) + penalty * K over unit-normalized rows using O(1)
    prefix-sum segment costs. Because within_SSE is superadditive, the exact
    pruning inequality has K_prune = 0: candidate s is dominated by q > s once
    best[s] + cost(s, q) > best[q] (since penalty is already folded into
    best[q]). Pruning is delayed to q = t + 1 - minimum so q is guaranteed
    eligible for every future endpoint T >= t + 1 when minimum > 1.
    """
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Expected 2D array of embeddings")
    n = len(x)
    if minimum < 1 or n < minimum:
        raise ValueError("Invalid minimum run")
    if threshold is not None and (not np.isfinite(threshold) or threshold < 0):
        raise ValueError("Threshold must be finite and non-negative")
    if penalty is not None and (not np.isfinite(penalty) or penalty < 0):
        raise ValueError("Penalty must be finite and non-negative")
    if merge_threshold is not None and (not np.isfinite(merge_threshold) or merge_threshold < 0):
        raise ValueError("merge_threshold must be finite and non-negative")

    x = _unit_rows(x)
    prefix = np.vstack((np.zeros(x.shape[1], dtype=np.float64), x.cumsum(0)))
    norm = np.r_[0.0, np.cumsum(np.einsum("ij,ij->i", x, x))]
    cost = _adaptive_penalty(x, minimum, threshold) if penalty is None else float(penalty)

    best = np.full(n + 1, np.inf, dtype=np.float64)
    prev = np.zeros(n + 1, dtype=int)
    best[0] = -cost
    candidates = np.empty(0, dtype=int)

    for stop in range(minimum, n + 1):
        enter = stop - minimum
        if np.isfinite(best[enter]):
            candidates = np.append(candidates, enter)
        if candidates.size:
            sums = prefix[stop] - prefix[candidates]
            lengths = stop - candidates
            within = np.maximum(
                0.0,
                norm[stop] - norm[candidates] - np.einsum("ij,ij->i", sums, sums) / lengths,
            )
            objective = best[candidates] + within + cost
            pick = int(np.argmin(objective))
            prev[stop] = int(candidates[pick])
            best[stop] = float(objective[pick])

        # Delay pruning until q = stop + 1 - minimum is eligible for all future stops.
        q = stop + 1 - minimum
        if stop < n and q > 0 and np.isfinite(best[q]) and candidates.size:
            earlier = candidates[candidates < q]
            if earlier.size:
                sums_q = prefix[q] - prefix[earlier]
                within_q = np.maximum(
                    0.0,
                    norm[q] - norm[earlier] - np.einsum("ij,ij->i", sums_q, sums_q) / (q - earlier),
                )
                keep = best[earlier] + within_q <= best[q] + 1e-12
                candidates = np.concatenate((earlier[keep], candidates[candidates >= q]))

    ends = [n]
    while ends[-1]:
        ends.append(int(prev[ends[-1]]))
    ends.reverse()

    if merge_threshold is not None:
        cutoff = float(merge_threshold)
    elif threshold is not None:
        cutoff = float(threshold)
    else:
        # Leave-one-out within-segment cosine distance matches cross-segment expectation.
        within_dists: list[np.ndarray] = []
        for a, b in zip(ends, ends[1:]):
            seg_len = b - a
            if seg_len >= 2:
                seg_sum = prefix[b] - prefix[a]
                loo_mean = (seg_sum - x[a:b]) / (seg_len - 1)
                d_loo = np.maximum(0.0, 1.0 - np.einsum("ij,ij->i", x[a:b], loo_mean))
                within_dists.append(d_loo)
        if within_dists:
            all_d = np.concatenate(within_dists)
            med_d = float(np.median(all_d))
            mad_d = float(np.median(np.abs(all_d - med_d)))
            cutoff = max(1e-6, med_d + 3.0 * mad_d)
        else:
            cutoff = 1e-6

    labels = _merge_runs(prefix, ends, cutoff)
    cuts = (np.flatnonzero(np.diff(labels)) + 1).tolist()
    return labels, cuts


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances clamped non-negative."""
    aa = np.einsum("ij,ij->i", a, a)[:, None]
    bb = np.einsum("ij,ij->i", b, b)[None, :]
    return np.maximum(0.0, aa + bb - 2.0 * (a @ b.T))


def mmd_scores(
    z: np.ndarray,
    window: int = 4,
    gamma: float | None = None,
) -> np.ndarray:
    """Scale-free two-sample RBF MMD^2 boundary score for each position 0..n-1.

    Index 0 is always 0.0. At each boundary i, compares [max(0, i-window):i]
    against [i:min(n, i+window)] using unbiased MMD^2 (clamped >= 0) for window
    sizes >= 2 (exact biased form when either side has size 1), divided by the
    local pooled within-window kernel distance plus a small scale-relative floor.
    """
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Expected 2D array of embeddings")
    if window < 1:
        raise ValueError("window must be positive")
    if gamma is not None and (not np.isfinite(gamma) or gamma <= 0):
        raise ValueError("gamma must be finite and positive")

    n = len(x)
    scores = np.zeros(n, dtype=np.float64)
    if n < 2:
        return scores

    cap = min(n, 128)
    sub_idx = np.linspace(0, n - 1, cap).round().astype(int) if n > cap else np.arange(n)
    sub_d2 = _sq_dists(x[sub_idx], x[sub_idx])
    tri = sub_d2[np.triu_indices(len(sub_idx), 1)]
    pos = tri[tri > 0.0]
    if pos.size == 0:
        return scores

    if gamma is None:
        gamma = 1.0 / float(np.median(pos))
    global_within = float(np.median(1.0 - np.exp(-gamma * pos)))
    floor = max(1e-12, 0.05 * global_within)

    for i in range(1, n):
        left = x[max(0, i - window):i]
        right = x[i:min(n, i + window)]
        m, k = len(left), len(right)
        k_lr = np.exp(-gamma * _sq_dists(left, right))
        cross_mean = float(k_lr.mean())

        within_num = 0.0
        within_den = 0
        if m >= 2:
            k_ll = np.exp(-gamma * _sq_dists(left, left))
            ll_sum = float(k_ll.sum() - np.trace(k_ll))
            ll_cnt = m * (m - 1)
            ll_mean = ll_sum / ll_cnt
            within_num += (1.0 - ll_mean) * ll_cnt
            within_den += ll_cnt
        else:
            ll_mean = 1.0

        if k >= 2:
            k_rr = np.exp(-gamma * _sq_dists(right, right))
            rr_sum = float(k_rr.sum() - np.trace(k_rr))
            rr_cnt = k * (k - 1)
            rr_mean = rr_sum / rr_cnt
            within_num += (1.0 - rr_mean) * rr_cnt
            within_den += rr_cnt
        else:
            rr_mean = 1.0

        raw = max(0.0, ll_mean + rr_mean - 2.0 * cross_mean)
        spread = within_num / within_den if within_den > 0 else global_within
        scores[i] = raw / (spread + floor)
    return scores


def whiten_in_book(z: np.ndarray, shrink: float = 0.25) -> np.ndarray:
    """Shrinkage-whitening inside the dual/SVD subspace, followed by L2 norm.

    Computes (1 - shrink) * Cov + shrink * (tr(Cov) / r) * I over the r active
    singular directions so n < d (e.g., 20 pages x 1280 dims) is fast and
    well-conditioned. Constant or single-row inputs return L2-normalized rows.
    """
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Expected 2D array of embeddings")
    if not np.isfinite(shrink) or not (0.0 <= shrink <= 1.0):
        raise ValueError("shrink must be in [0, 1]")
    n = len(x)
    if n == 0:
        return np.empty_like(x, dtype=np.float64)
    if n == 1:
        return _unit_rows(x)

    xc = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    eig = (s ** 2) / (n - 1)
    max_eig = float(eig.max()) if eig.size else 0.0
    if max_eig <= 1e-15:
        return _unit_rows(x)

    tol = max(max_eig * 1e-12, 1e-15)
    active = eig > tol
    eig_r = eig[active]
    r = int(eig_r.size)
    if r == 0:
        return _unit_rows(x)

    mu = float(eig_r.sum() / r)
    reg_eig = (1.0 - shrink) * eig_r + shrink * mu
    scale = s[active] / np.sqrt(np.maximum(reg_eig, 1e-15))
    whitened = (u[:, active] * scale) @ vt[active, :]
    return _unit_rows(whitened)


def robust_pool(vectors: np.ndarray, trim: float = 0.15) -> np.ndarray:
    """L2-normalized trimmed mean resisting stain/rubrication/damage outliers."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("Expected non-empty 2D array")
    if not np.isfinite(trim) or not (0.0 <= trim < 0.5):
        raise ValueError("trim must be in [0, 0.5)")

    u = _unit_rows(x)
    valid = np.linalg.norm(u, axis=1) > 1e-12
    u = u[valid]
    if len(u) == 0:
        return np.zeros(x.shape[1], dtype=np.float64)
    if len(u) <= 2 or trim == 0.0:
        mean = u.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / norm if norm > 1e-12 else np.zeros_like(mean)

    center = np.median(u, axis=0)
    c_norm = float(np.linalg.norm(center))
    if c_norm <= 1e-12:
        center = u.mean(axis=0)
        c_norm = float(np.linalg.norm(center))
    if c_norm <= 1e-12:
        mean = u.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / norm if norm > 1e-12 else np.zeros_like(mean)
    center /= c_norm

    dist = 1.0 - (u @ center)
    drop = min(len(u) - 1, int(np.round(trim * len(u))))
    keep = np.argsort(dist)[: len(u) - drop]
    pooled = u[keep].mean(axis=0)
    norm = float(np.linalg.norm(pooled))
    return pooled / norm if norm > 1e-12 else np.zeros_like(pooled)
