import json
import sys
import unittest

from PIL import Image as PILImage, ImageOps

from plantdoctor_model import config
from plantdoctor_model.labels import load_labels

PACKAGE = config.HANDOFF_DIR / f"{config.MODEL_NAME}.mlpackage"
SAMPLES = config.HANDOFF_DIR / "SampleImages"


class HandoffTests(unittest.TestCase):
    """Checks the files in handoff/, which the iOS app uses."""

    def test_core_ml_package_is_complete(self):
        # An ignore rule once left only the manifest in git, which made the model unusable.
        manifest = json.loads((PACKAGE / "Manifest.json").read_text())
        for item in manifest["itemInfoEntries"].values():
            self.assertTrue((PACKAGE / "Data" / item["path"]).exists(), item["path"])
        self.assertGreater((PACKAGE / "Data/com.apple.CoreML/weights/weight.bin").stat().st_size, 1_000_000)

    def test_labels_match_the_training_order(self):
        self.assertEqual(load_labels(config.HANDOFF_DIR / "labels.json"),
                         load_labels(config.SPLITS_DIR / "labels.json"))

    @unittest.skipUnless(sys.platform == "darwin", "Core ML predictions need macOS")
    def test_model_classifies_the_reference_photos(self):
        import coremltools as ct

        model = ct.models.MLModel(str(PACKAGE))
        expected = json.loads((SAMPLES / "expected.json").read_text())
        self.assertEqual(len(expected), 10)
        for name, label in expected.items():
            with PILImage.open(SAMPLES / name) as photo:
                image = ImageOps.fit(photo.convert("RGB"), (config.IMAGE_SIZE, config.IMAGE_SIZE))
            self.assertEqual(model.predict({"image": image})["classLabel"], label, name)


if __name__ == "__main__":
    unittest.main()
