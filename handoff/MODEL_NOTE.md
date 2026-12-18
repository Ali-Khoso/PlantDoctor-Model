# Model hand-off note

The note promised in Section 13 of the app spec.

| | |
|---|---|
| File | `PlantDiseaseClassifier.mlpackage` (ML Program, iOS 17+, 16-bit weights, 8.6 MB) |
| Version | 1.0.0 (in the model's metadata, shown in the app's About screen) |
| Architecture | MobileNetV3-Large, fine-tuned from ImageNet |
| Input | `image`: RGB, 224 x 224. Vision scales the photo; use `.centerCrop` |
| Normalization | Inside the model. Pass plain 0–255 RGB, do no extra scaling |
| Outputs | `classLabel` (string) and `classLabel_probs` (probability per class, adds up to 1) |
| Confidence | Deliberately cautious (temperature 1.0): it understates accuracy on clean photos so that "Not sure" catches more mistakes on messy ones. See `reports/backgrounds.md` |
| Classes | 38, order in `labels.json` (identical to the app's) |

Check results: on 1,000 test images, PyTorch and Core ML agree on the top class
100.0% of the time, and probabilities differ by at most 0.0166.
Accuracy is in `reports/evaluation.md`.

**Limitation:** trained on lab photos (one leaf, plain background). Accuracy on field photos will be
lower, so keep the app's "Not sure" rule and disclaimer.
