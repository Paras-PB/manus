# Manus

Manus flags possible handwriting changes in page scans. It runs offline after package installation and requires no transcription.

The repository ships a 599,232-parameter Siamese CNN trained on CATMuS book labels, classical contour and grayscale-orientation descriptors, out-of-fold calibrated LDA projections in `models/quill_metric.npz`, and three change-point detectors (`Local`, `Sustained`, and threshold-free `PELT` with `MMD^2` scores).

## Real manuscript benchmarks

All models were trained or calibrated strictly on CATMuS `train` books. No Beowulf or Uppsala images were used for fitting or threshold selection. Every number below comes from saved JSON files under [results/](results/).

### Uppsala multi-hand same-codex (104 pages, 6 codices, 13 scribes)

These pages come from six St. Gallen manuscripts (`Cod. Sang. 186, 562, 565, 603, 726, and 990`) served via e-codices IIIF at 1200 px width. Each pair compares scribes inside the same codex, so parchment and camera differences cannot separate them. See [results/uppsala_and_pelt.json](results/uppsala_and_pelt.json).

| Mode | Same-book AUC | Local F1 (fixed threshold) | PELT F1 (no threshold) | Quiet controls (PELT) | Median ms/page |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cnn` (bundled) | 0.8613 | 0.7200 | 0.7586 | 4/13 | 243.0 |
| `shape` (bundled) | 0.8696 | 0.6667 | 0.8966 | 11/13 | n/a |
| `fast` (bundled, 98/104) | 0.8003 | 0.5818 | 0.8148 | 11/12 | 42.4 |
| `joint` (bundled) | 0.9513 | 0.5455 | 0.9333 | 11/13 | 243.2 |
| `soft_lda` (no CNN) | 0.9193 | 0.4545 | 0.9333 | 12/13 | 147.0 |
| `quill_lda` (no CNN) | 0.9278 | 0.1143 | 0.8772 | 10/13 | 320.5 |
| `joint_quill` | 0.9180 | 0.3077 | 0.9333 | 10/13 | 573.5 |

`joint` has the highest overall same-book AUC because it scores 0.9194 on the hardest codex, `Cod. Sang. 562`. `soft_lda` scores 1.0000 AUC on `Cod. Sang. 186`, `726`, and `990`, 0.9924 on `603`, and 0.9994 on `565`, but drops to 0.7494 on `562`. With `whiten_in_book`, `fast` rises from 0.8003 to 0.8871 same-book AUC.

### Electronic Beowulf, 136 sides (switch at 172v line 3)

All 136 sides from 129r through 198v in edition order, excluding mixed side 172v from pair metrics. `fast` used the first 98 sides to choose its 1024 px resolution, so treat its Beowulf score as development data. See [results/uppsala_and_pelt.json](results/uppsala_and_pelt.json) and [results/complete.json](results/complete.json).

| Mode | AUC | Extra local flags | Extra PELT flags | Found 172v | Median ms/page |
| --- | ---: | ---: | ---: | --- | ---: |
| `cnn` | 0.7259 | 20 | 3 | yes | 546.4 |
| `shape` | 0.9378 | 2 | 2 | yes | n/a |
| `joint` | 0.8928 | 10 | 0 | yes | 546.6 |
| `fast` (dev codex) | 0.9972 | 0 | 0 | yes | 75.9 |
| `soft_raw` (no CNN) | 0.9477 | n/a | 3 | yes | n/a |
| `soft_lda` (no CNN) | 0.9161 | 0 | 0 | yes | 291.9 |
| `quill_lda` (no CNN) | 0.9268 | 0 | 0 | yes | 500.4 |
| `joint_quill` | 0.9190 | 0 | 0 | yes | 1045.6 |

### CATMuS external, 85 unseen pages (17 books, 8 unseen institutions)

Zero book or institution overlap with the 47 training books. `soft_lda` and `quill_lda` use 5-fold book-disjoint out-of-fold calibration strictly on the 47 training books. See [results/comparison.json](results/comparison.json) and [results/coverage.json](results/coverage.json).

| Mode | Accepted pages | AUC | Balanced accuracy | Planted A-B-A F1 | False flags | Quiet controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn` | 85/85 | 0.9676 | 89.8% | 0.9320 | 29 | 16/17 |
| `shape` | 85/85 | 0.9527 | 87.0% | 0.9105 | 77 | 13/17 |
| `fast` | 80/85 | 0.9188 | 85.4% | n/a | n/a | n/a |
| `joint` | 85/85 | 0.9910 | 91.6% | 0.9679 | 34 | 14/17 |
| `soft_lda` | 85/85 | 0.9921 | 94.9% | 0.9935 | 1 | 15/17 |
| `quill_lda` | 85/85 | 0.9897 | 94.9% | 0.9880 | 4 | 16/17 |

`soft_lda` processed all 325 real pages across Beowulf, Uppsala, and CATMuS external with zero exclusions. `fast` rejected 11 of 189 unseen pages (6 Uppsala pages and 5 pages of `cod-sang-18`). On this Windows laptop CPU, isolated median time per page on CATMuS external was 108.3 ms for `soft_lda` and 172.7 ms for `quill_lda`.

## Quick start

```powershell
git clone https://github.com/dhrrishitvdeka/manus.git
cd manus
```

Follow [Start locally](#start-locally). Open **Sample pages** to run the bundled BnF example, or open **Your scans** to upload images or a PDF. Click **Read manuscript**, inspect the flagged boundaries, and export the timeline CSV. Treat every boundary as a candidate for human review.

## Modes and detectors

- **Stroke contours** compares ink-edge turn histograms at four arc distances and skips CNN inference unless references are uploaded.
- **Soft-Scharr LDA** computes a 64-dimensional grayscale orientation histogram on an adaptive text-block crop, projects it with `models/quill_metric.npz`, and skips the CNN. It ran 1.65 to 1.87 times faster than `cnn` and `joint` on Uppsala and Beowulf with zero dropped pages.
- **Quill-Hinge LDA** combines contour hinge, chord stroke-width by tangent angle, soft grayscale Scharr, and scale-normalized run lengths, then projects with `models/quill_metric.npz` without the CNN.
- **Fast contours** decodes a smaller grayscale image with a non-overlapping grid. It is the fastest mode on clean full-page scans at uniform scale, but it drops sparse pages and performs worse on unseen Uppsala codices.
- **Combined** projects the CNN embedding, intermediate feature statistics, and contour hinge into 46 dimensions. It has the highest overall same-book AUC on Uppsala.
- **Original CNN** reproduces the bundled 599,232-parameter book-proxy model. Custom checkpoints run in this mode with their saved threshold.
- **Adaptive (PELT / MMD)** runs threshold-free pruned exact linear-time change-point detection with standardized RBF MMD^2 scores and optional in-book shrinkage whitening. Use this detector for same-codex scans, because fixed cross-book thresholds miss 35% to 61% of real Uppsala scribe changes.
- **Local** uses the 3-diagonal neighborhood score with a fixed threshold. It works best on cross-book panels where the threshold matches the domain.
- **Sustained** minimizes within-run squared error with the corrected `2 * threshold * minimum` penalty scale.
- **Two known hands** fits a regularized linear readout to equal reference sets (at least two pages per hand). It forces a binary choice and cannot reject a third hand.

## Start locally

On Windows, install Python 3.11 or 3.12 and double-click `Start-Manus.cmd`. The first run installs CPU packages into `.venv/`.

For manual setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py --server.address localhost
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. Use `MANUS_THREADS` to cap Torch threads. `encoder.py`, `fast_contour.py`, and `quill.py` pin OpenCV to one thread to avoid thread-barrier overhead on 128x128 tiles.

The reader accepts PNG, JPEG, single-page or multi-frame TIFF, and PDF files. Files sort by natural filename and page number. Crop two-page spreads before uploading. The local CNN defaults to `models/catmus.pt` unless `runs/first/best.pt` or `MANUS_MODEL` is set. Load only trusted checkpoints.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Offline Streamlit reader |
| `decision.py` | Pair metrics, `scan`, fixed `sustained`, `pelt`, `mmd_scores`, `whiten_in_book`, `robust_pool` |
| `quill.py` | Adaptive text-block crop, `soft_orientation`, `quill_hinge`, line extraction |
| `encoder.py` | `Manus` v1 encoder, non-mutating `patches()`, `GeM`, `ResBlockGN`, `ManusV2` |
| `train.py` | Metric learning CLI (`contrast`, `supcon`, `ms`, CUDA/AMP, warmup, EMA, ONNX export) |
| `inference.py` | Feature dispatch, `extract_batch`, two-stage `cascade_scan` |
| `fit_quill.py` | Rebuilds `models/quill_metric.npz` with 5-fold book-disjoint OOF CV |
| `benchmarks/` | Reproducible evaluation and `ablate_upgrades.py` |
| `results/` | Saved numeric benchmark JSONs (no restricted scans) |
| `tests/` | Unit tests for all detectors, descriptors, encoder, and pipeline helpers |
| `docs/` | [Training](docs/TRAINING.md), [Field test](docs/FIELD_TEST.md), [Evaluation](docs/EVALUATION.md), [Sources](docs/SOURCES.md) |

## Known limitations

- **CATMuS trains on book labels.** Cross-book accuracy does not measure within-codex scribe accuracy.
- **Line-level handover on damaged folios.** On Beowulf 172v, parchment damage and fire staining caused `extract_lines()` to merge the 21 text lines into 4 bands, so `line_handover()` returned no split. Replace projection-based line finding with a learned line detector for damaged scans.
- **`ManusV2` is experimental and not shipped.** Under `catmus.csv` book training, both `ms` and `supcon` runs collapsed because `ManusV2` initializes 3.5 times more clustered than `Manus` v1 (`mean cosine dist = 0.0202` versus `0.0704`).
- **Hardest Uppsala codex.** `Cod. Sang. 562` separates cleanly with `joint` (0.9194 AUC) but stays below 0.77 AUC for `soft_lda`, `quill_lda`, `cnn`, and `fast`.
- **Keep private scans out of Git.** `.gitignore` excludes `data/`, `runs/`, `cache/`, `.venv/`, `*.pt`, and `*.csv`.
