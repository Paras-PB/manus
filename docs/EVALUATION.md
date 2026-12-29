# Second round of evaluation

[Project home](../README.md) · [Training guide](TRAINING.md) · [Benchmark scripts](../benchmarks/)

These checks compare three page representations on the same images. The CNN and the preprocessing parameters remain frozen. Accuracy means balanced accuracy across same and different pairs. Each detector uses its own CATMuS validation threshold, unchanged across collections.

- **CNN** uses the original 128-dimensional output.
- **Shape** uses only the distribution of paired edge angles at four contour distances. This skips convolutional inference. The descriptor was explored previously on the original Beowulf window.
- **Joint** uses the CNN output, intermediate response averages and root mean squares, and the contour distribution. Fit a regularized discriminant projection on 47 training books. Choose the feature combination and regularization on the seven CATMuS validation books, from the seven nonempty feature subsets and regularization values 0.1, 1 and 10. All three views at 0.1 had the best validation balanced accuracy. Never evaluate these choices on the new panels before freezing the candidates.

## Fresh evaluation panels

1. The 85 files in external.json are the first five available pages per volume for 17 other CATMuS books from eight institutions represented by two or more volumes each. No book was in the original split. Report all pairs and the harder same-institution subset. These are book identity proxies. Files come from the same upstream collection.
2. Electronic Beowulf folios 143, 150–155, 191–196 and 198, both recto and verso, give 14 previously unused sides from each of two hands. Measure same-hand comparison on all distinct pairs and false alarms within each uninterrupted range of at least four sides. These additional pages share a volume and writers with the earlier study. They test transfer across folios, not generalization to new hands.
3. Artificial A–B–A switches within the two new 14-side sets provide a localization check. Use 200 seeded 3+3+3 draws of distinct pages per trial and 200 nine-page one-hand controls. Controls and constructed sequences reuse pages across trials and are not independent observations.

Report all three frozen alternatives, including regressions. The original eight CATMuS test books and earlier Beowulf windows remain useful diagnostic sets. They are already known, so report them separately. Preserve the historical checkpoint and its reported decisions.

## Measured results

All numbers below use fixed thresholds from the seven BnF validation books. Panels use different populations, so compare methods within each row. [Full measurements](../results/comparison.json) include pairing counts, false alarms and missed switches.

| Panel | Original CNN | Stroke contours | Combined |
| --- | ---: | ---: | ---: |
| New Beowulf sides, pair balanced accuracy | 75.2% | 87.1% | 82.8% |
| New Beowulf sides, pair ROC AUC | .821 | .921 | .917 |
| Reordered Beowulf sides, exact boundary F1 | .677 | .848 | .831 |
| Reordered Beowulf sides, exact A–B–A recovery | 63/200 | 137/200 | 105/200 |
| Reordered one-hand controls with no flags | 88/200 | 147/200 | 111/200 |
| New CATMuS books, pair balanced accuracy | 89.8% | 87.0% | 91.6% |
| New CATMuS books, same institution only | 90.9% | 85.6% | 91.8% |
| New CATMuS books, planted boundary F1 | .932 | .911 | .968 |
| New CATMuS book controls with no flags | 16/17 | 13/17 | 14/17 |
| Earlier CATMuS test books, pair balanced accuracy | 86.0% | 85.4% | 92.2% |

For single-volume studies the default is Stroke contours. It compared 182 same-hand and 196 different-hand pairs, with 44 false differences and three missed differences. It also flagged two changes inside the first uninterrupted 12-side control, compared with one for the CNN. All three methods were quiet on the second. This remains an aid to inspection.

Combined caught 542 of 544 planted changes in the additional book panel, up from 500. It produced 34 false flags versus 29 and recovered the full A–B–A grouping on 194 of 272 trials versus 195. Better boundary recall did not improve every outcome. The sample defaults to Combined because it illustrates a transition across books. User-trained checkpoints retain their own CNN and threshold.

The original CATMuS test and Beowulf experiments in the README used the original CNN. The original Beowulf study's perfect reference score used known pages of the two hands. The new pair benchmarks use no such labelled examples for prediction. Page pairs and constructed sequences share images. The choice of defaults followed these experiments. New manuscripts with authoritative multi-hand labels are necessary for independent validation.

## Speed and memory

[CPU timing data](../results/latency.json) compare commit 71a8ce6 and the optimized project on the same Linux worker using two Torch threads, OpenCV on one thread and an AMD EPYC CPU. A warmup precedes three rounds over 12 Beowulf page images. Per-page medians include decoding, normalization, tile selection and representation extraction. They exclude startup, UI rendering, explanations, file upload, fitting and sequence analysis.

| Task | Earlier | Optimized |
| --- | ---: | ---: |
| Decode and select tiles | 177.1 ms | 141.3 ms |
| Full CNN path | 192.0 ms | 159.1 ms |
| Stroke contours | — | 146.7 ms |
| Combined | — | 161.8 ms |
| CNN and contour features for references | 229.4 ms | 157.6 ms |

The default contour path takes about 24% less time per page than the earlier CNN path. The original CNN path itself takes about 17% less time. Exact tile selection and contour histograms matched the original on a 41-page spot check. Image preparation now uses a 256-bin histogram, a lookup table and sums over a shared grid. All closed contours in a page share a vectorized buffer, with offsets wrapped inside each path.

The isolated timeline benchmark repeats each of seven normalized random 128-dimensional vectors 1,000 times. Both versions found all seven runs. Peak traced allocation for the scan fell from 373.84 MiB to 0.97 MiB, with precomputed vectors excluded. This is not whole-process memory or a test with 7,000 real page images. The new local detector reads three distance diagonals. Repeated-hand comparisons use at most 256 evenly spaced pages per group or run, which approximates the previous median on long sections. The optional sustained detector still uses quadratic time.

## Reproduction

Start in the project root after the README installation steps. No downloads are needed to use any local inference mode. To reproduce the additional book scores, run the following command. It downloads the 85 scans listed in external.json, with source details in SOURCES.md.

    python -m benchmarks.evaluate_modes --download

Include the following optional argument to run the within-book panel on locally authorized folio images. Supply both sides of every leaf listed in section 2 above, for example 143r.jpg and 143v.jpg.

    python -m benchmarks.evaluate_modes --folios path/to/folios

The output defaults to runs/comparison.json. When catmus.csv is present the script also checks the previous eight test books. To refit the projection on the original corpus, run python catmus.py followed by python fit_metric.py in a separate project copy. This replaces models/metric.npz. The projection is paired with the bundled CNN weights.

To time your own CPU use the following command with both sides of leaves 160, 166, 172, 175, 178 and 184. For the earlier baseline copy the current benchmarks/latency.py into a checkout of commit 71a8ce6. Set MANUS_THREADS=2 and OPENBLAS_NUM_THREADS=1 in the environment for the reported thread limits.

    python -m benchmarks.latency path/to/folios
