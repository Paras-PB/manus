"""Build the offline reader example from eight held-out CATMuS page tile sets."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from encoder import patches

if __name__=="__main__":
    with open("catmus.csv",newline="") as f:
        test = [r for r in csv.DictReader(f) if r["split"]=="test"]
    sample = test[:2]+test[5:9]+test[2:4]
    tiles = []
    for row in sample:
        with Image.open(row["path"]) as image:
            tiles.append(patches(image))
    np.savez_compressed("models/example.npz",tiles=np.stack(tiles),
                        names=[str(Path(r["path"]).relative_to("data/catmus")) for r in sample])
