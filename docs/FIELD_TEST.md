# Fast contour evaluation

[Project home](../README.md) · [Training guide](TRAINING.md) · [Benchmark scripts](../benchmarks/)

The 98-page Beowulf sequence has already been inspected. Treat it as development data and report regressions there. The goal is to reduce CPU time, avoid spurious differences between pages of the same hand, and keep 172v as the single timeline flag. Use the original book validation split for the distance cutoff. Do not use new panels to fit a descriptor or threshold.

## Additional images reserved for evaluation

The file panels.json records the sample order from [Electronic Beowulf, fifth edition](https://ebeowulf.uky.edu/eBeowulf/CD/main.html) edited by Kevin Kiernan with Ionut Emil Iacob. None of these scans are distributed here.

- **Nowell Codex** compares Alexander's Letter (123r–128v) and Judith (200r–205v), 12 sides each. The edition's [folio index](https://ebeowulf.uky.edu/eBeowulf/CD/js/json/all.json) gives the identifiers. Follow the [conventional two-hand attribution](https://en.wikipedia.org/wiki/Nowell_Codex) of the preceding prose to the first hand and Judith to the second. This probes different texts in the same composite volume by the same attributed hands. Text, damage, ruling and section differences remain potential confounds. There is no claim of an adjacent change between 128v and 200r.
- **Thorkelin transcripts** compare the first 24 manuscript images of each of two later copies, [A](https://ebeowulf.uky.edu/eBeowulf/CD/js/json/A.json) and [B](https://ebeowulf.uky.edu/eBeowulf/CD/js/json/B.json). Follow the [edition's attribution](https://ebeowulf.uky.edu/ancillarytexts.html) to James Matthews and Grímur Jónsson Thorkelin. These are different 18th-century copyists and different documents, with differences in page layout and scanning. They test transfer outside the medieval setting.

For each panel report all distinct within- and across-group page pairs with the fixed thresholds. Report balanced accuracy, AUC, same-hand false differences, different-hand misses, and automatic flags within the separate uninterrupted runs. Report exclusions if any. Do not count a fabricated join as a historical transition. Shared pages mean that pairs are correlated.

## Frozen candidate

Use grayscale JPEG draft decoding when possible and fit the long side to 1,024 pixels, with at most 1.6× upsampling. Divide out the paper estimate and use a centered non-overlapping 128-pixel grid. Keep every region that passes text-density and horizontal coverage filters. Use the existing four-distance angle descriptor without angle smoothing. Select this setting for speed and performance on the previously inspected Beowulf sequence after exploring sizes from 1,024 to 1,792 and smoothing. The smallest resolution was not the most accurate on the seven validation books. Calibrate its own threshold on those books with calibrate_fast.py. No CNN fitting or writer reference pages are involved.

## Follow-up with labelled reference pages

The fixed-cutoff test above has now been scored. It found perfect ordering of the two later copies by distance, yet a high false difference rate. This motivated a **separate** supervised test. Retain the frozen descriptor. Use the first four and, separately, all 24 previously scored sides per copyist as references. Evaluate on images 25–48 of each transcript in edition order, specified in panels.json before measuring them. These are new pages from the same documents and hands.

Fit the existing ridge classifier to the fast signatures and separately choose the distance cutoff maximizing balanced accuracy over distinct reference pairs. Require four pages per hand for the cutoff and reject duplicate signatures. Fall back to the validation cutoff if the references are uninformative. On the 48 new pages report the original and fast fixed cutoffs, the two fitted fast cutoffs, within-run flags and forced A/B page matches. Do not fit on target pages. Do not join the documents. These controls cannot measure true boundary recall.

Also run an exploratory cross-text check with 144–149 and 185–190 from Beowulf as reference folios (both sides, 12 per hand), using the first four and all 12 sides per hand. The previously scored Alexander and Judith panels are the targets. No test here involves new medieval writers.

## Results with frozen thresholds

Balanced accuracy gives equal weight to the fraction of same-hand pairs kept together and the fraction of different-hand pairs separated. One side can occur in many pairs. The numbers describe these pages, with no claim of statistical independence. Each arrow compares Stroke contours with Fast contours. Median time covers opening a local file, JPEG decoding, normalization and feature extraction on the Linux AMD EPYC worker. Disk cache can be warm. Startup, uploading, PDF rendering and the interface are outside the timing.

| Scans | Pair count | Balanced accuracy | ROC AUC | Same hand called different | Different hands missed | Median ms/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Beowulf, 98 sides, development | 4,656 | 89.5% → 96.6% | .956 → .998 | 18.1% → 6.8% | 2.9% → 0% | 153.6 → 35.9 |
| Alexander and Judith, 24 new sides | 276 | 89.3% → 89.7% | .970 → .964 | 6.8% → 6.1% | 14.6% → 14.6% | 37.0 → 23.2 |
| Later copies, 48 new sides | 1,128 | 89.2% → 88.2% | 1.000 → 1.000 | 21.6% → 23.6% | 0% → 0% | 42.1 → 23.1 |

Both methods flagged only 172v in the development sequence. The edition places the change on its third line. That mixed side stays in the sequence and is excluded from all pair calculations. Neither method raised a flag in the separate Alexander and Judith runs. Fast contours raised one false flag in transcript A at a134rv. Stroke contours raised none in either transcript. All pages were processed. See [measurements](../results/field.json).

## Learning from reference pages

There are two independent outputs. A regularized linear classifier assigns each page to reference A or B. Its output is forced even for an unknown third hand. Separately, the optional reference threshold changes the sensitivity of the timeline. The threshold is fitted only to pair distances among the labelled examples, with no input from target pages. Identical signatures are rejected. With fewer than four examples per hand, a tied or uninformative fit, or an invalid cutoff, the app retains the bundled threshold.

| Targets | References per hand | Fixed fast pair accuracy | With fitted cutoff | Correct forced A/B pages |
| --- | ---: | ---: | ---: | ---: |
| Next 48 transcript scans | 4 | 90.9% | 100% | 48/48 |
| Next 48 transcript scans | 24 | 90.9% | 100% | 48/48 |
| Alexander and Judith, exploratory | 4 | 89.7% | 89.4% | 24/24 |
| Alexander and Judith, exploratory | 12 | 89.7% | 85.3% | 24/24 |

The next 48 scans came from the **same two later copies** as their reference pages. Their layouts differ markedly. All fixed and adapted cutoffs kept the two individual control runs quiet. The old Stroke contours baseline scored 91.4% on this follow-up. At the fast fixed cutoff 101 of 552 same-hand pairs were split and all 576 different-hand pairs were separated. With four labelled pages from each copy, raising the threshold from 0.01427 to 0.09907 removed those 101 errors. The direction of change did not transfer to the medieval material, where larger cutoffs missed more real differences. The setting is therefore off by default. See the [reference scores](../results/references.json).

## Complete Beowulf sequence

The [full run](../results/complete.json) includes all 136 sides in edition order, with no invented joins or excluded scans. Each method reopens every file. Their order rotates by page. This run used an AMD EPYC 7763 Linux worker with two CPU cores of quota, two Torch threads and one OpenCV thread. Timings include JPEG decoding, page preparation and feature extraction. They exclude interface work, startup and the final timeline calculation. The 135 unmixed sides give 4,795 same-hand pairs and 4,250 different-hand pairs. All four methods found the single documented change on 172v without labelled references.

| Method | Balanced pair accuracy | AUC | Extra local flags | Median ms/page | 90th percentile ms | All 136 sides |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CNN | 67.5% | .726 | 20 | 157.7 | 240.3 | 23.36 s |
| Combined | 79.3% | .893 | 10 | 162.9 | 246.2 | 24.16 s |
| Stroke contours | 87.6% | .938 | 2 | 146.6 | 238.0 | 22.16 s |
| Fast contours | 96.2% | .997 | 0 | 35.6 | 50.1 | 5.27 s |

The earlier contour method flagged 179r and 181v as well. Its optional sustained detector removed both extras. Fast contours misclassified 316 same-hand and 39 different-hand pairs. Both its local and sustained timelines showed only 172v. The first 98 sides informed the resolution choice. This measures performance on a known manuscript and a single documented switch.

The separate fast A/B readout matched 127/127 target sides with four known examples per hand and 111/111 with 12. These calculations omit the corresponding references and mixed page. They assume the only candidates are these two writers. The published labels operate at the hand level. Physical changes to parchment, ink or the images may correlate with the annotation.

Replaying the [earlier stress test](EVALUATION.md) yielded 200/200 exact A–B–A recoveries and 197/200 quiet controls for Fast contours, versus 137/200 and 147/200 for Stroke contours. These rearrangements reuse 28 scans, 14 of which overlap development. They test constructed switches only.

## Limits on other books

The [coverage check](../results/coverage.json) used all 85 external CATMuS images. Fast contours rejected five pages from St. Gallen Cod. Sang. 18 because fewer than six regions passed the coverage tests. Stroke contours accepted all 85. On the same 80 accepted scans across 16 books, balanced **book** pair accuracy fell from 88.3% to 85.4% with Fast contours. Book labels cannot establish a handover. Keep Stroke contours as the more general scan default. Use Fast contours for batches of full, consistently scaled pages. Neither the resolution choice nor this evaluation used the Uppsala writer dataset.

## Uppsala multi-hand same-codex and PELT evaluation

[results/uppsala_and_pelt.json](../results/uppsala_and_pelt.json) records an independent test on six multi-hand St. Gallen manuscripts from Uppsala (`Cod. Sang. 186, 562, 565, 603, 726, and 990`, 13 scribes, 8 pages per scribe, 104 total pages fetched at 1200 px width via e-codices IIIF) alongside all 136 Electronic Beowulf sides. No Beowulf or Uppsala page entered training or threshold calibration.

Fixed cross-book CATMuS thresholds miss 35% to 61% of same-codex scribe changes on Uppsala. Switching to threshold-free `decision.pelt()` raises exact A-B-A boundary F1 across every method:

| Mode | Uppsala same-book AUC | Uppsala local F1 | Uppsala PELT F1 | Uppsala quiet controls | Beowulf extra local flags | Beowulf extra PELT flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn` | 0.8613 | 0.7200 | 0.7586 | 4/13 | 20 | 3 |
| `shape` | 0.8696 | 0.6667 | 0.8966 | 11/13 | 2 | 2 |
| `fast` (98/104 Uppsala) | 0.8003 | 0.5818 | 0.8148 | 11/12 | 0 | 0 |
| `joint` | 0.9513 | 0.5455 | 0.9333 | 11/13 | 10 | 0 |
| `soft_lda` | 0.9193 | 0.4545 | 0.9333 | 12/13 | 0 | 0 |
| `quill_lda` | 0.9278 | 0.1143 | 0.8772 | 10/13 | 0 | 0 |
| `joint_quill` | 0.9180 | 0.3077 | 0.9333 | 10/13 | 0 | 0 |

`prepare_adaptive()` accepted all 325 real pages across Uppsala, Beowulf, and CATMuS external. `fast` rejected 6 Uppsala pages and 5 `cod-sang-18` pages.

On Beowulf 172v, `extract_lines()` merged the 21 lines into 4 bands due to staining and fire damage, so `line_handover()` returned `index=None`. Replace horizontal projection with a learned line segmenter before trusting intra-page localization on damaged folios.

## Reproduce

Use local, authorized JPEG scans. Put the two complete sets of 48 transcript pages in a/ and b/ under one folder, with the Alexander and Judith pages in n/ under that same folder. Use the filenames in [panels.json](../panels.json). Keep the Beowulf images in a separate folder, named by edition folio such as 172v.jpg. For the full sequence use 129–130, 132–196 and 198, recto and verso. These are the 136 sides listed in the [edition index](https://ebeowulf.uky.edu/eBeowulf/CD/js/json/O.json).

    python -m benchmarks.field_test path/to/panels --beowulf path/to/folios
    python -m benchmarks.reference_test path/to/panels --beowulf path/to/folios
    python -m benchmarks.complete_test path/to/folios

The outputs go under runs/ by default. The shipped fast threshold can be rebuilt with python calibrate_fast.py after obtaining the pinned CATMuS validation pages with python catmus.py. To check coverage on the 17 extra CATMuS books, first obtain the 85 scans with python -m benchmarks.evaluate_modes --download and then run python -m benchmarks.coverage_test. The coverage command writes results/coverage.json.
