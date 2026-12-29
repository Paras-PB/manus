# Procedural experiment

Run these commands inside the simulation directory. Return to the [main project](../README.md) for the trained model.

The separate simulation can run without the ML dependencies. Use `python demo.py` and open demo.html.

With Node 18+ run `node benchmark.js` to test the supplied weights, or `node strokes.js` to retrain and overwrite synthetic.json. The fixed seeds generate 56 training, 12 validation and 24 test hands with six raster pages each. The 409-parameter MLP uses symmetric differences of orientation and local turning histograms. The lowest validation loss occurred at epoch 10 of 15. The sampled test in the JSON uses 3,000 draws with replacement. The exhaustive benchmark uses every distinct unordered pair and checks symmetry.

| Synthetic test | Correct | Total |
| --- | ---: | ---: |
| Same hand | 349 | 360 |
| Different hands | 9,582 | 9,936 |

Balanced accuracy was 96.69% on the generator. This separate model has no historical validation and its weights are never loaded by the CNN. The short demo's true changes were pages 5 and 9 and both were flagged at a cutoff of 0.5.
