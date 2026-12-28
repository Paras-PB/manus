"""Reproduce book-proxy pretraining on a subset of CATMuS Medieval Segmentation."""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

REV = "e8fb686763d061627fd78f9b516a4db37ac25d5a"
BASE = "https://huggingface.co/datasets/CATMuS/medieval-segmentation/resolve/" + REV


def fetch(name):
    dest = Path("data/catmus") / name
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        try:
            with urlopen(BASE+"/"+name, timeout=60) as f, Image.open(f) as image:
                image.draft("L", (1600, 2100))
                gray = image.convert("L")
                gray.thumbnail((2400, 3000))
                part = dest.with_suffix(".part")
                gray.save(part, format="JPEG", quality=95)
                part.replace(dest)
            return
        except Exception as error:
            if i==2:
                raise RuntimeError(name) from error
            time.sleep(2**i)


if __name__=="__main__":
    with open("catmus_subset.json") as f:
        names = json.load(f)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(fetch,names)):
            if i%10==0:
                print(i+1,len(names),flush=True)
    with open("catmus.csv","w",newline="") as f:
        out = csv.writer(f)
        out.writerow(["path","writer","book","split","target"])
        for name,split in names.items():
            book = Path(name).parent.name
            out.writerow(["data/catmus/"+name,"proxy-"+book,book,split,"book"])
