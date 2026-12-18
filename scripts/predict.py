"""Classifies photos with the exported Core ML model (macOS only).

    .venv/bin/python scripts/predict.py handoff/SampleImages/reference_01.jpg
"""

import argparse
import sys
from pathlib import Path

import coremltools as ct
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plantdoctor_model import config  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("photos", nargs="+", type=Path)
    p.add_argument("--top", type=int, default=3, help="how many classes to show")
    args = p.parse_args()

    model = ct.models.MLModel(str(config.HANDOFF_DIR / f"{config.MODEL_NAME}.mlpackage"))
    for path in args.photos:
        with Image.open(path) as photo:
            # Apply the phone's rotation tag, then center crop like the app does.
            image = ImageOps.fit(ImageOps.exif_transpose(photo).convert("RGB"), (config.IMAGE_SIZE, config.IMAGE_SIZE))
        probs = model.predict({"image": image})["classLabel_probs"]
        ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
        note = "" if ranked[0][1] >= config.APP_CONFIDENCE_THRESHOLD else "  (the app would say: Not sure)"
        print(f"{path}{note}")
        for label, prob in ranked[:args.top]:
            print(f"  {prob:6.1%}  {label}")


if __name__ == "__main__":
    main()
