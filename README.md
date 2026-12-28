# Manus

Manus compares handwriting across a sequence of pages. There are two separate models.

* The small verifier in synthetic.json was trained from scratch on simulated strokes. Run `python demo.py` and open demo.html to reproduce a 12-page illustration without installing anything else.
* The 661,800-parameter PyTorch encoder needs labelled manuscript images. This distribution has no historical checkpoint. Its Python pipeline and UI have not been executed in the build session. Treat them as experimental.

## Local Windows setup

Use 64-bit Python 3.11 or 3.12. In PowerShell inside the project, run

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest -v

Below, replace python with .\.venv\Scripts\python.exe in PowerShell or use an activated environment. On Linux use python3 -m venv .venv and source .venv/bin/activate first. Dependencies and training images are the only downloads. Set MANUS_THREADS to cap CPU use. OpenCV uses one thread and Torch defaults to at most six.

## Data and attribution

Read the [Zenodo record](https://zenodo.org/records/1202106) and [documentation](https://zenodo.org/records/1202106/files/doc.pdf?download=1) first. Observe the record's access, use, attribution and redistribution terms. Keep all scans, patches, private labels and learned historical weights out of public repositories. Allow space for archives, extraction and cache.

    python dataset.py --download-after-review

This asks the record API for the file list, verifies checksums and extracts recognized files from ZIPs. Archive layout and labels have not been inspected in this session. For other formats, manually extract the images to data/ and run python dataset.py without a flag. It creates inventory.csv once. Check all rows against the documentation, remove non-samples and assign a global writer ID and a canonical physical book ID to every path. Do not use a shelfmark alone if that shelfmark is reused across collections. Exclude duplicate crops and mixed-hand samples, and never substitute a training image for a missing test image. Save as UTF-8 CSV.

    path,writer,book,split
    data/example/page01.jpg,verified_hand_id,Cod. Sang. 603,

That row illustrates the format only. The script uses exact matches. Give all three hands in that book the same book ID if confirmed by the source. Run

    python split.py inventory.csv --test-book "Cod. Sang. 603"

This makes labels.csv using whole writer/book connected components. Review the counts and assignments. You can instead supply your own labels.csv with train, val and test in split. Each split needs two or more writers and at least two separate images per writer. The loader rejects overlapping IDs and identical file bytes. It cannot catch relabelled books, shared pages in differently encoded images or overlapping crops. Validate those by hand.

## Fit and inspect

    python train.py labels.csv --audit
    python -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false

The default run writes runs/first/best.pt, split.csv, history.jsonl and metrics.json. Use a fresh --out path for subsequent runs and point MANUS_MODEL at that run's best.pt. Load only your own trusted weights. Hardware throughput is unmeasured. The CPU loop processes one raw page at a time to cache up to 24 normalized 128x128 tiles per image. Allow roughly 345 MiB for 920 full caches. Rejected pages stop preparation with the offending path so their attribution and scan can be reviewed. The reader supports PDF, JPEG, TIFF and PNG, sorts filenames numerically and holds uploaded documents, page samples and an N by N distance matrix in memory. Use individual page scans and crop two-page spreads first. The default minimum segment is two pages when four or more pages are present. Reduce to one for short insertions.

## What the real model optimizes

The shared tower learns from pairs of different page images per writer. Each page draws four randomly perturbed tiles. Spatial means and deviations describe feature responses, and averaging their projections suppresses exact layout. An angular contrastive loss and temporary writer classifier train the encoder. Multi-hand books supply harder writer pairs where available. Actual handwriting, script, blur, line spacing and scanner artifacts may all survive normalization.

Only validation data select the checkpoint and cosine distance threshold. Test metrics include pair AUC, balanced accuracy and per-book error rates when both classes exist. The optional audit alters one scan's luminance, contrast and shading before normalization and measures classification flips. A small flip rate cannot rule out all shortcuts. Pair observations reuse samples. Do not infer independent sample counts from pair counts or retune on the reserved book.

A local boundary score averages adjacent distance with median cross-window distance. A minimum separation suppresses nearby peaks. A median comparison with earlier groups can propose returning hands. The pair threshold is a heuristic for boundaries. Synthetic sequences use 3 + 3 + 3 different held-out samples from two hands in one book. They require six samples of A and three of B. Controls require nine of A. The 100 draws per eligible book reuse samples between trials. Exact boundary F1 and exact A-B-A recovery are separate from pair accuracy. Empty results indicate inadequate labels or counts. These sequences cannot establish historical page order, named authorship or a real switch.

## Reproduce the procedural experiment

With Node 18+ run `node benchmark.js` to test the supplied weights, or `node strokes.js` to retrain and overwrite synthetic.json. The fixed seeds generate 56 training, 12 validation and 24 test hands with six raster pages each. The 409-parameter MLP uses symmetric differences of orientation and local turning histograms. The lowest validation loss occurred at epoch 10 of 15. The sampled test in the JSON uses 3,000 draws with replacement. The exhaustive benchmark uses every distinct unordered pair and checks symmetry.

| Synthetic test | Correct | Total |
| --- | ---: | ---: |
| Same hand | 349 | 360 |
| Different hands | 9,582 | 9,936 |

Balanced accuracy was 96.69% on the generator. This separate model has no historical validation and its weights are never loaded by the CNN. The short demo's true changes were pages 5 and 9 and both were flagged at a cutoff of 0.5.
