# Plant Doctor Model

Trains the leaf disease classifier used by the [Plant Doctor iOS app](../PlantDoctor) and exports it
to Core ML. This is project 2 of 3 in the Plant Doctor portfolio:

1. **Plant Doctor iOS app**: the offline iPhone app.
2. **Plant Doctor Model** (this repo): PlantVillage → PyTorch → `PlantDiseaseClassifier.mlpackage`.
3. **Roman Urdu plant-care chatbot**: not started.

## Quick start

Needs a Mac with Apple Silicon (training uses the GPU through PyTorch MPS), Python 3.9+ and about 2 GB of disk.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
scripts/download_data.sh                      # PlantVillage color images, about 920 MB
.venv/bin/python scripts/prepare_data.py      # leak-free splits + reports/data_report.md
.venv/bin/python -m unittest discover -s tests -t .
```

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
plantdoctor_model/   config (paths, constants), splits, labels
scripts/             download_data.sh, prepare_data.py
splits/              train.csv, val.csv, test.csv, labels.json
reports/             data_report.md
tests/               unittest, no extra dependencies
```

## Credits

PlantVillage dataset: Mohanty, S. P., Hughes, D. P. and Salathé, M. (2016), *Using Deep Learning for
Image-Based Plant Disease Detection*, Frontiers in Plant Science 7:1419. Images under CC BY-SA 3.0.
