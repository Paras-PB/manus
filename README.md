# Manus

Manus locates possible handwriting changes in page scans. It works offline after the initial package installation. The bundled 599,232-parameter Siamese CNN was trained from scratch on real medieval pages with book labels. No transcription is required.

For a consistently scanned book, try **Your scans → Fast contours**. In the [136-side Beowulf comparison](docs/FIELD_TEST.md#complete-beowulf-sequence) it found the documented change at 172v with zero extra flags. Median processing time fell from 146.6 to 35.6 ms per page compared with Stroke contours. This book informed resolution selection. Results on other collections were mixed.

## Quick start

    git clone https://github.com/Paras-PB/manus.git
    cd manus

Follow the [local installation steps](#start-locally). Open **Sample pages** to try the bundled example, or select **Your scans** and upload a sequence. Choose **Read manuscript**, inspect the flagged boundaries and export a CSV. Treat the timeline as a guide for human review. Layout, damage and scanning conditions can all affect the result.

## Choose a comparison

- **Stroke contours** is the default for your scans. It compares the way ink edges turn at four distances and skips CNN inference unless you supply references. On 28 additional Beowulf pages it scored 87.1% balanced accuracy across page pairs, versus 75.2% for the original CNN.
- **Fast contours** is available under **Your scans** for full pages at similar magnification. It decodes a smaller grayscale image, uses a non-overlapping grid and skips the CNN. It can lose faint or sparse writing. Select Stroke contours for small crops, sparse scans or large changes in scale.
- **Combined** is the sample default. A 46-dimensional learned projection combines the final CNN code, four intermediate layers and stroke contours. It scored 91.6% balanced accuracy on 17 additional books. It caught more planted book transitions and raised more false alarms than the original CNN.
- **Original CNN** reproduces the earlier study. Custom checkpoints use this mode and their own threshold.
- **Two known hands** fits a separate classifier to your labelled examples using fast signatures in Fast contours mode and both CNN and contour features otherwise. Its A and B labels correspond to the reference sets, independently of timeline letters.

Switch comparison method before reading your scans. Thresholds are specific to each method. Start with the default and inspect candidate transitions alongside their neighboring pages. See the [fast method benchmarks](docs/FIELD_TEST.md) for real manuscript results, transfer to different texts and calibration with known hands. The [second-round evaluation](docs/EVALUATION.md) covers the other three modes and memory usage.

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
- **Beowulf study** presents stored numerical results without distributing the British Library scans. See [sources and terms](docs/SOURCES.md).

## Project guide

| Goal | Location |
| --- | --- |
| Reproduce training and prepare writer labels | [Training guide](docs/TRAINING.md) |
| Compare methods and understand limitations | [Full manuscript study](docs/FIELD_TEST.md) and [earlier evaluation](docs/EVALUATION.md) |
| Review dataset permissions and credits | [Sources](docs/SOURCES.md) |
| Inspect reproducible experiments | [Benchmarks](benchmarks/) and [saved results](results/) |
| Inspect weights and regression checks | [Models](models/) and [tests](tests/) |
| Run the original synthetic experiment | [Simulation](simulation/) |

Keep private scans in the ignored `data/` directory and local training outputs in `runs/`. The bundled CNN learned book identity on CATMuS. Generalization to unseen medieval scribes remains unverified.
