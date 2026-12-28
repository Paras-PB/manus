"""Download verified record files and inventory local images for attribution."""
import argparse, csv, hashlib, json, shutil, zipfile
from pathlib import Path
from urllib.request import urlopen

RECORD = "https://zenodo.org/api/records/1202106"
ROOT = Path("data")
IMAGES = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".jp2", ".pgm"}


def download():
    ROOT.mkdir(exist_ok=True)
    with urlopen(RECORD, timeout=60) as response:
        record = json.load(response)
    for f in record["files"]:
        filename = f["key"]
        if filename != Path(filename).name or ":" in filename or "\\" in filename:
            raise ValueError(filename)
        path = ROOT / filename
        part = path.with_suffix(path.suffix + ".part")
        if not path.exists():
            print("Downloading", filename, f["size"], flush=True)
            with urlopen(f["links"]["self"], timeout=180) as response, part.open("wb") as dst:
                shutil.copyfileobj(response, dst, 1024 * 1024)
        src = path if path.exists() else part
        algo, expected = f["checksum"].split(":")
        h = hashlib.new(algo)
        with src.open("rb") as reader:
            for block in iter(lambda: reader.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"Checksum failed for {src}")
        if src == part:
            part.rename(path)
        if path.suffix.lower() == ".zip":
            dest = ROOT / path.stem
            with zipfile.ZipFile(path) as z:
                for item in z.infolist():
                    target = (dest / item.filename).resolve()
                    if not target.is_relative_to(dest.resolve()) or item.is_dir():
                        continue
                    if target.suffix.lower() not in IMAGES | {".txt", ".csv", ".xml", ".pdf"}:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        if target.stat().st_size != item.file_size:
                            raise ValueError(f"Check incomplete extraction of {target}")
                        continue
                    temp = target.with_suffix(target.suffix + ".part")
                    with z.open(item) as reader, temp.open("wb") as out:
                        shutil.copyfileobj(reader, out)
                    temp.rename(target)
        elif path.suffix.lower() not in IMAGES | {".txt", ".csv", ".pdf", ".xml"}:
            print("Extract manually within data if this is an archive:", path)


def inventory():
    paths = sorted(p for p in ROOT.rglob("*") if p.suffix.lower() in IMAGES and p.is_file()
                   and "__MACOSX" not in p.parts and not p.name.startswith("._"))
    if not paths:
        raise SystemExit("Extract the images under data/ first.")
    with open("inventory.csv", "x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["path", "writer", "book", "split"])
        writer.writerows([p.as_posix(), "", "", ""] for p in paths)
    print(len(paths), "samples. Verify writer and book labels against doc.pdf before training.")


def manifest(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [{k: v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
    owners = {}
    writers = {}
    for row in rows:
        name, hand, book, split = (row[k] for k in ("path", "writer", "book", "split"))
        if not hand or not book or split not in ("train","val","test") or not Path(name).is_file():
            raise ValueError(f"Missing file, label or split in {row}")
        with open(name, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if ("hash",digest) in owners:
            raise ValueError(f"Duplicate file content at {name}")
        row["digest"] = digest
        for kind, key in (("hash",digest),("writer",hand),("book",book)):
            if owners.setdefault((kind,key), split) != split:
                raise ValueError(f"Split leakage for {kind} {key}")
        writers.setdefault((split,hand),[]).append(name)
    for s in ("train","val","test"):
        counts = [len(v) for (split,_),v in writers.items() if split == s]
        if len(counts)<2 or min(counts)<2:
            raise ValueError(f"{s} requires at least 2 writers with 2 distinct samples each")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download-after-review", action="store_true",
                   help="Use only after reviewing the record's research-use terms")
    if p.parse_args().download_after_review:
        download()
    inventory()
