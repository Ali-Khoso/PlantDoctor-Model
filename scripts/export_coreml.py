"""Exports the trained model to Core ML and builds the hand-off folder for the app.

    .venv/bin/python scripts/export_coreml.py [--name mobilenetv3]

Needs runs/<name>/best.pt and calibration.json (from evaluate.py). Writes handoff/:
    PlantDiseaseClassifier.mlpackage   image in, class label + calibrated probabilities out
    labels.json                        the model's class order
    SampleImages/reference_01-10.jpg   test images and expected.json, for the app's reference test
    MODEL_NOTE.md                      input size, normalization, version
and reports/export.md with the PyTorch vs Core ML parity check.
"""

import argparse
import json
import random
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plantdoctor_model import config  # noqa: E402
from plantdoctor_model.data import eval_transform  # noqa: E402
from plantdoctor_model.labels import save_labels  # noqa: E402
from plantdoctor_model.model import ProbabilityModel, load_checkpoint  # noqa: E402
from plantdoctor_model.splits import read_split  # noqa: E402

LICENSE = ("Trained on the PlantVillage dataset (Mohanty, Hughes and Salathé 2016), images under CC BY-SA 3.0. "
           "Lab photos of single leaves; accuracy on field photos is lower.")
PROBS = "classLabel_probs"


def convert(model: torch.nn.Module, labels: list[str], temperature: float, checkpoint: dict) -> ct.models.MLModel:
    wrapped = ProbabilityModel(model.cpu().float(), temperature).eval()
    example = torch.rand(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    traced = torch.jit.trace(wrapped, example)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        # Pixels 0–255 become 0–1 here; ImageNet normalization happens inside the model.
        inputs=[ct.ImageType(name="image", shape=example.shape, scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
        classifier_config=ct.ClassifierConfig(labels),
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
    )

    spec = mlmodel.get_spec()
    old = spec.description.predictedProbabilitiesName
    if old != PROBS:
        ct.utils.rename_feature(spec, old, PROBS)
    mlmodel = ct.models.MLModel(spec, weights_dir=mlmodel.weights_dir)

    mlmodel.author = "Plant Doctor project"
    mlmodel.license = LICENSE
    mlmodel.version = config.MODEL_VERSION
    mlmodel.short_description = (f"Plant leaf disease classifier: {len(labels)} PlantVillage classes across 14 crops. "
                                 "MobileNetV3-Large fine-tuned from ImageNet, calibrated with temperature scaling.")
    mlmodel.input_description["image"] = f"Photo of one leaf, RGB. Vision scales it to {config.IMAGE_SIZE} x {config.IMAGE_SIZE} (use center crop)."
    mlmodel.output_description["classLabel"] = "Most likely class, for example Tomato___Late_blight"
    mlmodel.output_description[PROBS] = "Calibrated probability for every class (they add up to 1)"
    mlmodel.user_defined_metadata.update({
        "input_size": str(config.IMAGE_SIZE),
        "input_preprocessing": "RGB 0-255, scaled to 0-1; ImageNet mean/std normalization inside the model",
        "crop": "center crop (Vision .centerCrop)",
        "temperature": f"{temperature:.4f}",
        "app_confidence_threshold": str(config.APP_CONFIDENCE_THRESHOLD),
        "architecture": "mobilenet_v3_large",
        "training_epoch": str(checkpoint["epoch"]),
        "validation_accuracy": f"{checkpoint['val_acc']:.4f}",
        "dataset": "PlantVillage color, leak-free split (see reports/data_report.md)",
        "exported": date.today().isoformat(),
    })
    return mlmodel


def preprocess(path: Path) -> tuple[PILImage.Image, torch.Tensor]:
    """The same 224 x 224 center crop for both runtimes, so only the model itself is compared."""
    with PILImage.open(path) as image:
        tensor = eval_transform()(image.convert("RGB"))
    pil = PILImage.fromarray((tensor.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    return pil, (torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).float() / 255).unsqueeze(0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="mobilenetv3")
    p.add_argument("--parity-sample", type=int, default=1000)
    args = p.parse_args()

    run_dir = config.RUNS_DIR / args.name
    model, checkpoint = load_checkpoint(run_dir / "best.pt", "cpu")
    labels = checkpoint["labels"]
    temperature = json.loads((run_dir / "calibration.json").read_text())["temperature"]

    out = config.HANDOFF_DIR
    package = out / f"{config.MODEL_NAME}.mlpackage"
    if package.exists():
        shutil.rmtree(package)
    out.mkdir(parents=True, exist_ok=True)
    mlmodel = convert(model, labels, temperature, checkpoint)
    mlmodel.save(str(package))
    save_labels(out / "labels.json", labels)
    print(f"saved {package}")

    # Parity: same pixels into PyTorch (float32) and Core ML (float16, CPU + Neural Engine).
    torch_model = ProbabilityModel(model, temperature).eval()
    coreml = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.ALL)
    test = read_split(config.SPLITS_DIR / "test.csv")
    sample = random.Random(config.SEED).sample(test, min(args.parity_sample, len(test)))
    agree, diffs, records = 0, [], []
    for image in sample:
        pil, tensor = preprocess(config.DATASET_DIR / image.path)
        with torch.no_grad():
            pt = torch_model(tensor)[0].numpy()
        cm = coreml.predict({"image": pil})
        cm_probs = np.array([cm[PROBS][label] for label in labels])
        agree += int(pt.argmax() == cm_probs.argmax())
        diffs.append(float(np.abs(pt - cm_probs).max()))
        records.append((image, labels[int(pt.argmax())], float(pt.max()), cm["classLabel"]))

    pil, _ = preprocess(config.DATASET_DIR / sample[0].path)
    for _ in range(5):
        coreml.predict({"image": pil})
    start = time.perf_counter()
    for _ in range(50):
        coreml.predict({"image": pil})
    latency_ms = (time.perf_counter() - start) / 50 * 1000

    references = pick_references(records, out / "SampleImages")
    size_mb = sum(f.stat().st_size for f in package.rglob("*") if f.is_file()) / 1e6
    parity = {
        "images": len(sample), "top1_agreement": agree / len(sample),
        "max_prob_diff": max(diffs), "mean_max_prob_diff": float(np.mean(diffs)),
        "latency_ms_mac": latency_ms, "package_mb": size_mb, "temperature": temperature,
    }
    write_note(out, labels, parity, checkpoint)
    write_report(parity, references)
    print(json.dumps(parity, indent=2))


def pick_references(records, folder: Path) -> list[tuple[str, str, str, float]]:
    """10 confident, correct test images from 10 different crops, for the app's reference test."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    chosen, crops = [], set()
    for image, predicted, confidence, coreml_label in sorted(records, key=lambda r: r[0].path):
        crop = image.label.split("___")[0]
        if predicted == image.label == coreml_label and confidence >= 0.9 and crop not in crops:
            chosen.append((image, confidence))
            crops.add(crop)
        if len(chosen) == 10:
            break
    expected, credits = {}, []
    for n, (image, confidence) in enumerate(chosen, 1):
        name = f"reference_{n:02d}.jpg"
        shutil.copyfile(config.DATASET_DIR / image.path, folder / name)
        expected[name] = image.label
        credits.append((name, image.label, Path(image.path).name, confidence))
    (folder / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    lines = ["# Reference images", "",
             "Test-split images (never used in training) that both PyTorch and Core ML classify correctly.",
             "From the PlantVillage dataset (Mohanty, Hughes and Salathé 2016), **CC BY-SA 3.0**.", "",
             "| File | Class | Original file name |", "|---|---|---|"]
    lines += [f"| {name} | {label} | `{original}` |" for name, label, original, _ in credits]
    (folder / "CREDITS.md").write_text("\n".join(lines) + "\n")
    return credits


def write_note(out: Path, labels: list[str], parity: dict, checkpoint: dict) -> None:
    (out / "MODEL_NOTE.md").write_text(f"""# Model hand-off note

The note promised in Section 13 of the app spec.

| | |
|---|---|
| File | `{config.MODEL_NAME}.mlpackage` (ML Program, iOS 17+, 16-bit weights, {parity['package_mb']:.1f} MB) |
| Version | {config.MODEL_VERSION} (in the model's metadata, shown in the app's About screen) |
| Architecture | MobileNetV3-Large, fine-tuned from ImageNet |
| Input | `image`: RGB, {config.IMAGE_SIZE} x {config.IMAGE_SIZE}. Vision scales the photo; use `.centerCrop` |
| Normalization | Inside the model. Pass plain 0–255 RGB, do no extra scaling |
| Outputs | `classLabel` (string) and `{PROBS}` (probability per class, adds up to 1) |
| Calibration | Temperature {parity['temperature']:.2f} is applied inside the model, so 60% confidence means roughly 60% right on test data |
| Classes | {len(labels)}, order in `labels.json` (identical to the app's) |

Check results: on {parity['images']:,} test images, PyTorch and Core ML agree on the top class
{100 * parity['top1_agreement']:.1f}% of the time, and probabilities differ by at most {parity['max_prob_diff']:.4f}.
Accuracy and calibration are in `reports/evaluation.md`.

**Limitation:** trained on lab photos (one leaf, plain background). Accuracy on field photos will be
lower, so keep the app's "Not sure" rule and disclaimer.
""")


def write_report(parity: dict, references) -> None:
    lines = [
        "# Core ML export", "", "Generated by `scripts/export_coreml.py`.", "",
        "| Check | Result |", "|---|---:|",
        f"| Test images compared (same pixels into both) | {parity['images']:,} |",
        f"| Same top class, PyTorch vs Core ML | {100 * parity['top1_agreement']:.2f}% |",
        f"| Largest probability difference | {parity['max_prob_diff']:.4f} |",
        f"| Average of the largest difference per image | {parity['mean_max_prob_diff']:.5f} |",
        f"| Package size | {parity['package_mb']:.1f} MB |",
        f"| Prediction time on this Mac (M2, CPU + GPU + Neural Engine) | {parity['latency_ms_mac']:.1f} ms |",
        "",
        "The iPhone time is checked by the app's reference test, which requires under 1 second.",
        "", "## Reference images", "", "| File | Class | Confidence |", "|---|---|---:|",
    ] + [f"| {name} | {label} | {100 * conf:.1f}% |" for name, label, _, conf in references] + [""]
    (config.REPORTS_DIR / "export.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
