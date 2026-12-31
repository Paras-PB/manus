# Sources and reuse

[Project home](../README.md) · [Training guide](TRAINING.md) · [Benchmark scripts](../benchmarks/)

## CATMuS Medieval Segmentation

Thibault Clérice, Ariane Pinche, Malamatenia Vlachou-Efstathiou, Alix Chagué, Jean-Baptiste Camps, et al. (2024). [CATMuS Medieval, a multilingual large-scale cross-century dataset in Latin script for handwritten text recognition and beyond](https://inria.hal.science/hal-04453952).

[Segmentation dataset](https://huggingface.co/datasets/CATMuS/medieval-segmentation/tree/e8fb686763d061627fd78f9b516a4db37ac25d5a) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The selection in catmus_subset.json creates a new split by book. It does not follow the upstream layout-analysis splits. The book model learned from normalized grayscale page regions. The offline example includes modified images from the following two BnF holdings, converted to grayscale, cropped, locally contrast-normalized, rescaled, tiled and reordered.

- [Espagnol 256](https://huggingface.co/datasets/CATMuS/medieval-segmentation/tree/e8fb686763d061627fd78f9b516a4db37ac25d5a/data/train/paris-bnf-esp-256), files 001–004.
- [Nouvelles acquisitions françaises 6213](https://huggingface.co/datasets/CATMuS/medieval-segmentation/tree/e8fb686763d061627fd78f9b516a4db37ac25d5a/data/train/paris-bnf-naf-6213), files 001–004.

The later evaluation uses 85 more scans from the same pinned CATMuS release, listed by upstream file path in external.json. Only the inventory and numeric results for these scans are bundled.

The archive models/example.npz retains the original relative paths. Use example.py after catmus.py to rebuild it. Keep these credits and license with redistributed example data.

## Cotton Vitellius A. xv

Kevin Kiernan, ed., with Ionut Emil Iacob, software engineer. [Electronic Beowulf, fifth edition](https://ebeowulf.uky.edu/eBeowulf/CD/main.html), 2026. Daylight images copyright The British Library Board. Editorial material copyright Kevin Kiernan. See [rights and acknowledgments](https://ebeowulf.uky.edu/about.html). No facsimiles from this volume are distributed here.

The scribe ranges in the edition's search controls place the change at 172v line 3, British Library 175v. Consult the [edition folio index](https://ebeowulf.uky.edu/eBeowulf/CD/js/json/O.json) for the numbering. The saved two-hand classifier and numeric traces are specific to these attributed sections. They do not identify those individuals in other books.

The [fast comparison](FIELD_TEST.md) also uses Alexander’s Letter, Judith and the two later [Thorkelin transcripts](https://ebeowulf.uky.edu/ancillarytexts.html) from Electronic Beowulf. See that report for the page lists, attributions and limitations. Only numerical results and identifiers are bundled from those sources.

## Uppsala

Mats Dahllöf (2018). [Medieval Book Hand Scribes](https://doi.org/10.5281/zenodo.1202106). Published under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). No images from this record are distributed here or used in the bundled weights. The multi-hand same-codex benchmark in [results/uppsala_and_pelt.json](../results/uppsala_and_pelt.json) stores numerical results from six St. Gallen manuscripts (`Cod. Sang. 186, 562, 565, 603, 726, and 990`) accessed via e-codices IIIF at 1200 px width. Review the record and documentation for applicable research conditions before downloading.
