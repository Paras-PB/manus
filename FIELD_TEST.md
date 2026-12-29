# Fast contour evaluation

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
