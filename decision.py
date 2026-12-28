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


def scan(z,threshold,minimum=2):
    # Match pages across each boundary symmetrically. Adjacent pages carry half the vote.
    n = len(z)
    distance = np.clip(1-z@z.T,0,2)
    signal = np.zeros(n)
    for i in range(1,n):
        cross = distance[max(0,i-2):i,i:i+2]
        signal[i] = .5*(distance[i-1,i]+np.median(cross))
    cuts = [0,n]
    for i in np.argsort(-signal):
        if signal[i]>threshold and min(abs(i-j) for j in cuts)>=minimum:
            cuts.append(int(i))
    cuts.sort()
    # Reuse a letter when most cross-segment comparisons support a returning hand.
    labels = np.zeros(n,dtype=int)
    groups = []
    for a,b in zip(cuts,cuts[1:]):
        scores = [np.median(distance[a:b,idx]) for idx in groups]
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


def sustained(z, threshold, minimum=2):
    """Minimize within-run squared error plus a cost per new segment.

    The noise estimate comes from adjacent pages in this volume. The fixed floor
    charges the gain from separating two minimum-length runs at the pair cutoff.
    This is exploratory, with no probability interpretation.
    """
    x = np.asarray(z, dtype=np.float64)
    n = len(x)
    if minimum<1 or n<minimum:
        raise ValueError("Invalid minimum run")
    prefix = np.vstack((np.zeros(x.shape[1]), x.cumsum(0)))
    norm = np.r_[0., np.cumsum(np.einsum("ij,ij->i",x,x))]
    displacements = np.diff(x,axis=0)
    noise = np.median(np.sum(displacements**2,axis=1)) if n>1 else 0.
    cost = max(threshold*minimum, noise*np.log(max(n,2)))
    best,prev = np.full(n+1,np.inf),np.zeros(n+1,dtype=int)
    best[0] = -cost
    for stop in range(minimum,n+1):
        start = np.arange(stop-minimum+1)
        sums = prefix[stop]-prefix[start]
        within = norm[stop]-norm[start]-np.einsum("ij,ij->i",sums,sums)/(stop-start)
        objective = best[start]+within+cost
        prev[stop] = objective.argmin()
        best[stop] = objective[prev[stop]]
    ends = [n]
    while ends[-1]:
        ends.append(prev[ends[-1]])
    ends.reverse()
    labels = np.empty(n,dtype=int)
    groups = []
    for a,b in zip(ends,ends[1:]):
        # Average cross-page cosine distance factorizes into a dot of group means.
        mean = (prefix[b]-prefix[a])/(b-a)
        d = [1-mean@(total/count) for total,count in groups]
        if not d or min(d)>threshold:
            k = len(groups)
            groups.append((np.zeros_like(mean),0))
        else:
            k = int(np.argmin(d))
        total,count = groups[k]
        groups[k] = (total+mean*(b-a),count+b-a)
        labels[a:b] = k
    return labels
