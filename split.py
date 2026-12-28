"""Assign whole connected writer/manuscript components together."""
import csv, random, argparse
from pathlib import Path


def grouped(rows, test_books, seed):
    components = {}
    for row in rows:
        h,b = row["writer"].strip(),row["book"].strip()
        if not h or not b:
            raise ValueError("Every sample needs verified writer and book IDs")
        ends = [("hand",h),("book",b)]
        joined = set(ends)
        for key in ends:
            joined.update(components.get(key,set()))
        for key in joined:
            components[key] = joined
    groups = sorted(set(tuple(sorted(x)) for x in components.values()))
    rng = random.Random(seed)
    rng.shuffle(groups)
    if any(("book",b) not in components for b in test_books):
        raise ValueError("A requested test book does not occur verbatim in the inventory")
    split = {}
    for g in groups:
        if any(("book",b) in g for b in test_books):
            split[g] = "test"
    n = sum(k=="hand" for k,v in components)
    for phase in ("test","val"):
        def count():
            return sum(k=="hand" for g in split if split[g]==phase for k,v in g)
        for g in groups:
            if count()>=max(2,round(.15*n)):
                break
            if g not in split:
                split[g] = phase
    for g in groups:
        split.setdefault(g,"train")
    for phase in ("train","val","test"):
        if sum(k=="hand" for g in groups if split[g]==phase for k,v in g)<2:
            raise ValueError("Could not allocate disjoint groups. Inspect the inventory or change seed.")
    for row in rows:
        key = ("hand",row["writer"].strip())
        row["split"] = split[tuple(sorted(components[key]))]
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inventory")
    p.add_argument("--test-book",action="append",default=[])
    p.add_argument("--seed",type=int,default=42)
    args = p.parse_args()
    with open(args.inventory,encoding="utf-8-sig",newline="") as f:
        rows = grouped(list(csv.DictReader(f)),args.test_book,args.seed)
    with Path("labels.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["path","writer","book","split"])
        writer.writeheader()
        writer.writerows(rows)
    for phase in ("train","val","test"):
        subset = [r for r in rows if r["split"]==phase]
        print(phase,len(subset),"images",len(set(r["writer"] for r in subset)),"hands")
