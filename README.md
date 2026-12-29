# Manus

Manus locates possible handwriting changes in page scans. It works offline after the initial package installation. The bundled 599,232-parameter Siamese CNN was trained from scratch on real medieval pages with book labels. No transcription is required.

For a consistently scanned book, try **Your scans → Fast contours**. In the [136-side Beowulf comparison](FIELD_TEST.md#complete-beowulf-sequence) it found the documented change at 172v with zero extra flags. Median processing time fell from 146.6 to 35.6 ms per page compared with Stroke contours. This book informed resolution selection. Results on other collections were mixed.

## Choose a comparison

- **Stroke contours** is the default for your scans. It compares the way ink edges turn at four distances and skips CNN inference unless you supply references. On 28 additional Beowulf pages it scored 87.1% balanced accuracy across page pairs, versus 75.2% for the original CNN.
- **Fast contours** is available under **Your scans** for full pages at similar magnification. It decodes a smaller grayscale image, uses a non-overlapping grid and skips the CNN. It can lose faint or sparse writing. Select Stroke contours for small crops, sparse scans or large changes in scale.
- **Combined** is the sample default. A 46-dimensional learned projection combines the final CNN code, four intermediate layers and stroke contours. It scored 91.6% balanced accuracy on 17 additional books. It caught more planted book transitions and raised more false alarms than the original CNN.
- **Original CNN** reproduces the earlier study. Custom checkpoints use this mode and their own threshold.
- **Two known hands** fits a separate classifier to your labelled examples using fast signatures in Fast contours mode and both CNN and contour features otherwise. Its A and B labels correspond to the reference sets, independently of timeline letters.

Switch comparison method before reading your scans. Thresholds are specific to each method. Start with the default and inspect candidate transitions alongside their neighboring pages. See the [fast method benchmarks](FIELD_TEST.md) for real manuscript results, transfer to different texts and calibration with known hands. The [second-round evaluation](EVALUATION.md) covers the other three modes and memory usage.

## Start locally

On Windows install Python 3.11 or 3.12 and double-click **Start-Manus.cmd** in the extracted folder. The first run downloads the CPU packages. Subsequent launches work offline. The launcher expects the Windows py command. It was written on Linux and has not been exercised on Windows.

For manual setup on Linux or in an activated Windows environment use Python 3.11 or 3.12. In the project root run

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python -m unittest -v
    python -m streamlit run app.py --server.address localhost

In Windows PowerShell replace the activation command with `.\.venv\Scripts\Activate.ps1`. If local policy disables activation scripts, run the remaining commands with `.\.venv\Scripts\python.exe` in place of python. The tested environment used Python 3.12, PyTorch 2.16.0+cpu, OpenCV 4.14, NumPy 2.3.5, Pillow 13.0, pypdfium2 5.13 and Streamlit 1.69 on Linux. MANUS_THREADS caps Torch threads. OpenCV uses one thread.

- **Sample pages** compares eight pages from two held-out BnF books. The source changes at pages 3 and 7. Page crops and weights are included.
- **Your scans** accepts single-page images, multi-frame TIFF and PDF. Files are sorted by natural filename and then by page. Crop spreads first. Use a new session when changing checkpoints. The local model defaults to models/catmus.pt unless runs/first/best.pt or MANUS_MODEL is supplied. Load only trusted weights.
- **Known hands** accepts two equal sets of reference scans, at least two per hand. Keep these separate from target images. The readout is fitted in memory and forces a binary choice. It cannot reject an unknown third hand. The reference and timeline letters are independent. With Fast contours and four or more examples per hand, Detection settings can optionally use a threshold fitted to the references. Leave this off unless the references are representative. Compare both settings before relying on a boundary. Angles and gaps refer to the six visible crops.
- **Beowulf study** presents stored numerical results without distributing the British Library scans. See [sources and terms](SOURCES.md).

## Original CNN and reference study

| Experiment | Evaluation | Result |
| --- | --- | --- |
| Unseen book comparison | 40 CATMuS pages, 8 held-out volumes, 780 pairs | 86.0% balanced accuracy, 0.935 ROC AUC |
| Lighting stress test | Alter one scan per pair, both directions | 4.9% of decisions flipped |
| Planted book transitions | All 56 ordered pairs of the eight books, A–B–A | 102 of 112 exact boundaries found, 5 extra flags |
| Frozen CNN on Beowulf | 24 individual single-hand pages, 276 pairs | 79.2% balanced accuracy, 0.847 ROC AUC |
| Two-hand reference classifier | 24 labelled training sides, 24 initial and 30 further single-hand test sides | 54 of 54 matched the edition |
| Wider Beowulf sequence | 56 sides with one documented switch | Strongest split at 172v, 6 extra local flags |

The samples are correlated. The Beowulf results cover **one manuscript and two hands**. No writer labels from this volume were used to train the CNN or set its pair threshold. The reference classifier does use other pages by the same two writers. An ink-contour-only reference classifier also got 24 of 24 in the initial comparison. The numbers do not establish general writer identification accuracy or demonstrate that a CNN always improves on contour features.

The edition places the change on the third line of 172v, British Library 175v. The model works at page resolution. The initial window 166r–178v was deliberately centered on the known switch. Only 172v was flagged. The wider window covers 156r–178v and 180r–184v. The local detector also flagged 159v, 163v, 180r, 181v, 183r and 184r. Folio 179 is outside the two search ranges, so 180r follows a gap. Removing the mixed page, one side was left out of the original pair test to balance the classes. The extended classifier count adds only the 30 new sides.

**Sustained changes** is an optional exploratory mode developed after inspecting this case. It fits whole segments by dynamic programming, penalizing new runs using adjacent-page variation. It reduced extra flags in the extended window to one (163v), but lost sensitivity on short constructed changes. Local and sustained exact boundary F1 were 0.932 and 0.895. Each left 7 of 8 unchanged book controls quiet. A strongest split always exists in a sufficiently long sequence. Even the first-hand-only control has a low permutation tail, so ordered changes alone cannot prove authorship.

All stored measurements live in [results](results). These are decision scores, not probabilities or forensic conclusions. Ink, page damage, scanning hardware, layout, script and production history can all confound them.

## Reproduce book training and evaluation

    python catmus.py
    python train.py catmus.csv --out runs/catmus --steps 500 --every 50 --audit
    python sequences.py
    python example.py

The pinned [CATMuS](SOURCES.md) subset contains five pages per book, partitioned into 47 training, 7 validation and 8 test books. The inventory marks book supervision explicitly. The run selected step 450 by validation balanced accuracy. Its threshold is 0.14379. The training loop took about 58 seconds on the two-CPU Linux worker after preprocessing, excluding test and audit time. Hardware and package versions affect timings and numerical results. The example and sequence scripts use the packaged model. Keep the original models directory intact if comparing runs.

For the independent case study, supply locally authorized daylight images named by edition folio such as 172v.jpg. Include both r and v for 144–149, 156–178, 180–184 and 185–190. No download is needed to inspect the stored study. The classifier fits a ridge regression to 128 learned features and 1,024 contour histogram bins, balancing the scales using only 144–149 and 185–190.

    python study.py path/to/folios
    python robustness.py path/to/folios --out runs/study/robustness.json

The first command reproduces the original analysis and writes a fresh readout under runs/study. The second tests the shipped reference weights. Both use the shipped CATMuS encoder.

## Train on the Uppsala labels

Zenodo returned HTTP 403 during this build. The 46-writer benchmark and Cod. Sang. 603 remain untested.

Read the [Zenodo record](https://zenodo.org/records/1202106) and [documentation](https://zenodo.org/records/1202106/files/doc.pdf?download=1) first. Observe the record's access, use, attribution and redistribution terms. Keep all scans, patches, private labels and learned historical weights out of public repositories. Allow space for archives, extraction and cache.

    python dataset.py --download-after-review

This asks the record API for the file list, verifies checksums and extracts recognized files from ZIPs. Archive layout and labels have not been inspected in this session. For other formats, manually extract the images to data/ and run python dataset.py without a flag. It creates inventory.csv once. Check all rows against the documentation, remove non-samples and assign a global writer ID and a canonical physical book ID to every path. Do not use a shelfmark alone if that shelfmark is reused across collections. Exclude duplicate crops and mixed-hand samples, and never substitute a training image for a missing test image. Save as UTF-8 CSV.

    path,writer,book,split
    data/example/page01.jpg,verified_hand_id,Cod. Sang. 603,

That row illustrates the format only. The script uses exact matches. Give all three hands in that book the same book ID if confirmed by the source. Run

    python split.py inventory.csv --test-book "Cod. Sang. 603"

This makes labels.csv using whole writer/book connected components. Review the counts and assignments. You can instead supply your own labels.csv with train, val and test in split. Each split needs two or more writers and at least two separate images per writer. The loader rejects overlapping IDs and identical file bytes. It cannot catch relabelled books, shared pages in differently encoded images or overlapping crops. Validate those by hand.

### Fit and inspect

    python train.py labels.csv --audit
    python -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false

The default run writes runs/first/best.pt, split.csv, history.jsonl and metrics.json. Use a fresh --out path for subsequent runs and point MANUS_MODEL at that run's best.pt. Load only your own trusted weights. The CPU loop processes one raw page at a time to cache up to 24 normalized 128x128 tiles per image. Allow roughly 345 MiB for 920 full caches. Rejected pages stop preparation with the offending path so their attribution and scan can be reviewed. The reader supports PDF, JPEG, TIFF and PNG, sorts filenames numerically and holds uploaded documents, page samples and page codes in memory. Use individual page scans and crop two-page spreads first. The default minimum segment is two pages when four or more pages are present. Reduce to one for short insertions.

## What the real model optimizes

The shared tower learns from pairs of different page images per writer. Each page draws four randomly perturbed tiles. Spatial means and deviations describe feature responses, and averaging their projections suppresses exact layout. An angular contrastive loss and temporary writer classifier train the encoder. Multi-hand books supply harder writer pairs where available. Actual handwriting, script, blur, line spacing and scanner artifacts may all survive normalization.

Only validation data select the checkpoint and cosine distance threshold. Test metrics include pair AUC, balanced accuracy and per-book error rates when both classes exist. The optional audit alters one scan's luminance, contrast and shading before normalization and measures classification flips. A small flip rate cannot rule out all shortcuts. Pair observations reuse samples. Do not infer independent sample counts from pair counts or retune on the reserved book.

A local boundary score averages adjacent distance with median cross-window distance. A minimum separation suppresses nearby peaks. A median comparison with earlier groups can propose returning hands. The pair threshold is a heuristic for boundaries. Synthetic sequences use 3 + 3 + 3 different held-out samples from two hands in one book. They require six samples of A and three of B. Controls require nine of A. The 100 draws per eligible book reuse samples between trials. Exact boundary F1 and exact A-B-A recovery are separate from pair accuracy. Empty results indicate inadequate labels or counts. These sequences cannot establish historical page order, named authorship or a real switch.

## Reproduce the early procedural experiment

The separate simulation can run without the ML dependencies. Use `python demo.py` and open demo.html.

With Node 18+ run `node benchmark.js` to test the supplied weights, or `node strokes.js` to retrain and overwrite synthetic.json. The fixed seeds generate 56 training, 12 validation and 24 test hands with six raster pages each. The 409-parameter MLP uses symmetric differences of orientation and local turning histograms. The lowest validation loss occurred at epoch 10 of 15. The sampled test in the JSON uses 3,000 draws with replacement. The exhaustive benchmark uses every distinct unordered pair and checks symmetry.

| Synthetic test | Correct | Total |
| --- | ---: | ---: |
| Same hand | 349 | 360 |
| Different hands | 9,582 | 9,936 |

Balanced accuracy was 96.69% on the generator. This separate model has no historical validation and its weights are never loaded by the CNN. The short demo's true changes were pages 5 and 9 and both were flagged at a cutoff of 0.5.
