import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage

from plantdoctor_model import config
from plantdoctor_model.data import eval_transform, train_transform
from plantdoctor_model.metrics import (
    confidence_rule, confusion_matrix, expected_calibration_error, fit_temperature, per_class_scores, softmax,
    top_k_accuracy,
)
from plantdoctor_model.model import ProbabilityModel, build_model

sys.path.insert(0, str(config.ROOT / "scripts"))


class TransformTests(unittest.TestCase):
    def test_eval_transform_matches_vision_center_crop(self):
        # Vision's .centerCrop scales the shorter side to 224 and keeps the middle square.
        wide = PILImage.new("RGB", (448, 256), "white")
        wide.paste((255, 0, 0), (0, 0, 32, 256))  # red strip on the far left falls outside the crop
        x = eval_transform()(wide)
        self.assertEqual(tuple(x.shape), (3, 224, 224))
        self.assertAlmostEqual(float(x[1].min()), 1.0, msg="no red pixels survive the center crop")
        self.assertLessEqual(float(x.max()), 1.0)
        self.assertGreaterEqual(float(x.min()), 0.0)

    def test_train_transform_output_shape(self):
        x = train_transform()(PILImage.new("RGB", (256, 256), "green"))
        self.assertEqual(tuple(x.shape), (3, 224, 224))


class ModelTests(unittest.TestCase):
    def test_outputs_one_probability_per_class(self):
        model = ProbabilityModel(build_model(pretrained=False).eval(), temperature=1.5).eval()
        with torch.no_grad():
            probs = model(torch.rand(2, 3, 224, 224))
        self.assertEqual(tuple(probs.shape), (2, config.NUM_CLASSES))
        torch.testing.assert_close(probs.sum(1), torch.ones(2))

    def test_normalization_is_inside_the_model(self):
        normalize = build_model(pretrained=False)[0]
        gray = torch.full((1, 3, 1, 1), 0.5)
        expected = (0.5 - torch.tensor(config.MEAN)) / torch.tensor(config.STD)
        torch.testing.assert_close(normalize(gray).flatten(), expected)


class MetricTests(unittest.TestCase):
    def test_accuracy_confusion_and_per_class(self):
        targets = np.array([0, 0, 1, 1])
        probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]])
        self.assertEqual(top_k_accuracy(probs, targets, 1), 0.75)
        self.assertEqual(top_k_accuracy(probs, targets, 2), 1.0)
        cm = confusion_matrix(targets, probs.argmax(1), 2)
        self.assertEqual(cm.tolist(), [[1, 1], [0, 2]])
        scores = per_class_scores(cm)
        self.assertAlmostEqual(scores[0]["recall"], 0.5)
        self.assertAlmostEqual(scores[1]["precision"], 2 / 3)

    def test_temperature_scaling_fixes_overconfidence(self):
        rng = np.random.default_rng(0)
        targets = rng.integers(0, 5, 4000)
        logits = rng.normal(0, 1, (4000, 5))
        logits[np.arange(4000), targets] += 1.5  # informative but noisy
        overconfident = logits * 4
        t = fit_temperature(overconfident, targets)
        self.assertGreater(t, 2.5)
        self.assertLess(expected_calibration_error(softmax(overconfident, t), targets),
                        expected_calibration_error(softmax(overconfident), targets))

    def test_confidence_rule(self):
        probs = np.array([[0.95, 0.05], [0.55, 0.45], [0.3, 0.7], [0.58, 0.42]])
        rule = confidence_rule(probs, np.array([0, 1, 1, 0]), 0.6)
        self.assertEqual(rule["shown_share"], 0.5)
        self.assertEqual(rule["accuracy_when_shown"], 1.0)
        self.assertEqual(rule["mistakes_caught_share"], 1.0)


class ExportTests(unittest.TestCase):
    """Converts an untrained model, so conversion problems show up before a long training run."""

    def test_core_ml_file_is_an_image_classifier_the_app_can_read(self):
        import coremltools as ct
        from export_coreml import PROBS, convert

        labels = [f"Crop___class_{i}" for i in range(config.NUM_CLASSES)]
        mlmodel = convert(build_model(pretrained=False).eval(), labels, 1.3, {"epoch": 0, "val_acc": 0.0})
        spec = mlmodel.get_spec()
        self.assertEqual(spec.description.input[0].name, "image")
        image = spec.description.input[0].type.imageType
        self.assertEqual((image.width, image.height), (224, 224))
        self.assertEqual(spec.description.predictedFeatureName, "classLabel")
        self.assertEqual(spec.description.predictedProbabilitiesName, PROBS)
        self.assertEqual(list(spec.description.metadata.userDefined.keys()).count("temperature"), 1)
        self.assertEqual(spec.description.metadata.versionString, config.MODEL_VERSION)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.mlpackage"
            mlmodel.save(str(path))
            out = ct.models.MLModel(str(path)).predict({"image": PILImage.new("RGB", (224, 224), "green")})
        self.assertIn(out["classLabel"], labels)
        self.assertAlmostEqual(sum(out[PROBS].values()), 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
