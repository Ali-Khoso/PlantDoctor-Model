# Plant Doctor Model

Trains the leaf disease classifier used by the [Plant Doctor iOS app](https://github.com/Ali-Khoso/PlantDoctor) and exports it
to Core ML. This is project 2 of 3 in the Plant Doctor portfolio:

1. **Plant Doctor iOS app**: the offline iPhone app.
2. **Plant Doctor Model** (this repo): PlantVillage → PyTorch → `PlantDiseaseClassifier.mlpackage`.
3. **Roman Urdu plant-care chatbot**: not started.

## Download the project

**Clone it with Git:**

```bash
git clone https://github.com/Ali-Khoso/PlantDoctor-Model.git
cd PlantDoctor-Model
```

**Or download it without Git:** click the green **Code** button at the top of this page, choose **Download ZIP**, extract it and open the `PlantDoctor-Model-main` folder.

## Quick start

Needs a Mac with Apple Silicon (training uses the GPU through PyTorch MPS), Python 3.9+ and about 2 GB of disk.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
scripts/download_data.sh                      # PlantVillage color images, about 920 MB
.venv/bin/python scripts/prepare_data.py      # leak-free splits + reports/data_report.md
.venv/bin/python scripts/train.py             # about 85 minutes on an M2; --resume continues a stopped run
.venv/bin/python scripts/evaluate.py          # reports/evaluation.md, about 6 minutes
.venv/bin/python scripts/export_coreml.py     # handoff/ for the app
.venv/bin/python -m unittest discover -s tests -t .
```

## Try it on a photo

The exported model is in the repo, so this needs no dataset download or training (macOS only):

```bash
.venv/bin/python scripts/predict.py handoff/SampleImages/reference_01.jpg
```

## Results

MobileNetV3-Large, 4.25 M parameters, fine-tuned from ImageNet. Version 1.0.0.

| Check | Result |
|---|---:|
| Top-1 accuracy, 10,420 held-out lab photos | **99.73%** |
| Lowest class recall (corn gray leaf spot) | 94.3% |
| Accuracy with the leaf pasted over a busy background (artificial) | **about 62%** |
| Core ML picks the same class as PyTorch, 1,000 photos | 100% |
| Core ML file size | 8.6 MB |

**The lab score does not carry over to phone photos.** Every PlantVillage photo has one leaf on a plain
background, and accuracy falls sharply when the background changes. It has not been tested on real field photos.

The app says "Not sure" below 60% confidence. The exported model is kept cautious on purpose (temperature
1.0, not the fitted 0.51), so that rule catches 60% of mistakes on busy backgrounds instead of 19%.
Details: [evaluation](reports/evaluation.md), [backgrounds](reports/backgrounds.md), [export](reports/export.md).

The committed run was interrupted after epoch 4 and resumed without its optimizer state, so a fresh run
will give slightly different weights.

## Data

- **Dataset:** PlantVillage color images, 54,305 photos of single leaves in 38 classes across 14 crops
  (Mohanty, Hughes and Salathé 2016). License **CC BY-SA 3.0**. The source commit is pinned in
  [`plantdoctor_model/config.py`](plantdoctor_model/config.py).
- **Splits:** the official 80/20 train/test lists, with two fixes made by
  [`plantdoctor_model/splits.py`](plantdoctor_model/splits.py):
  - Photos of the same leaf are grouped, using the leaf map, copy-style file names (`… copy`, `… 1`)
    and identical bytes. **289 official test images share a leaf with a training image and are removed**,
    so the test score is not inflated by near-duplicates.
  - 10% of the training leaves, taken as whole groups per class, become the validation set.

  | Split | Images |
  |---|---:|
  | Train | 39,160 |
  | Validation | 4,436 |
  | Test | 10,420 |

  The split files are committed in [`splits/`](splits). Details per class are in [`reports/data_report.md`](reports/data_report.md).
- **Labels:** [`splits/labels.json`](splits/labels.json) is the model's output order. It is identical to
  the app's `labels.json`, and a test checks this.

## Project layout

```text
plantdoctor_model/   config, splits, labels, data, model, metrics
scripts/             download_data, prepare_data, train, evaluate, stress_backgrounds, export_coreml, predict
splits/              train.csv, val.csv, test.csv, labels.json
reports/             data, training log, evaluation, backgrounds, export
handoff/             what the app needs: Core ML model, labels, reference photos, note
tests/               unittest, no extra dependencies
```

## Credits

PlantVillage dataset: Mohanty, S. P., Hughes, D. P. and Salathé, M. (2016), *Using Deep Learning for
Image-Based Plant Disease Detection*, Frontiers in Plant Science 7:1419. Images under CC BY-SA 3.0.
