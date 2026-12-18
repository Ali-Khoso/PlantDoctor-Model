import csv
import json
import unittest
from pathlib import Path

from plantdoctor_model import config
from plantdoctor_model.labels import load_labels
from plantdoctor_model.splits import COPY_SUFFIX, Image, leaf_groups, make_splits, photo_id

APP_LABELS = config.ROOT.parent / "PlantDoctor" / "PlantDoctor" / "Resources" / "labels.json"


def img(label: str, pid: str) -> Image:
    return Image(f"raw/color/{label}/uuid___{pid}.JPG", label)


class GroupingTests(unittest.TestCase):
    def test_photo_id_and_copy_suffixes(self):
        self.assertEqual(photo_id("raw/color/A/0a5e___Mary_HL 6318 copy.JPG"), "Mary_HL 6318 copy")
        for pid, base in [("X 12 copy", "X 12"), ("X 12 copy 2", "X 12"), ("X 12 1", "X 12"), ("X 12.1", "X 12")]:
            self.assertEqual(COPY_SUFFIX.match(pid).group(1), base, pid)
        self.assertIsNone(COPY_SUFFIX.match("Mary_HL 6318"), "a plain ID number is not a copy suffix")

    def test_groups_join_leaf_map_copies_and_duplicates(self):
        images = [img("A", "X 1"), img("A", "X 2"), img("A", "X 3"), img("A", "X 3 copy"),
                  img("A", "X 4"), img("B", "X 1"), img("A", "X 5")]
        leaf_map = {"x 1": ["A:::7.0", "B:::9.0"], "x 2": ["A:::7.0"]}
        hashes = {i.path: i.path for i in images}
        hashes[images[6].path] = hashes[images[4].path]  # X 5 is a byte copy of X 4
        g = leaf_groups(images, leaf_map, hashes)
        self.assertEqual(g[images[0].path], g[images[1].path], "same leaf ID")
        self.assertEqual(g[images[2].path], g[images[3].path], "copy suffix")
        self.assertEqual(g[images[4].path], g[images[6].path], "identical bytes")
        self.assertNotEqual(g[images[0].path], g[images[5].path], "leaf IDs only join within a class")
        self.assertNotEqual(g[images[0].path], g[images[2].path])

    def test_make_splits_removes_test_images_that_share_a_leaf_with_training(self):
        images = [img("A", f"X {n}") for n in range(20)]
        groups = {i.path: i.path for i in images}
        groups[images[19].path] = groups[images[0].path]  # test image 19 is the same leaf as train image 0
        train = {i.path for i in images[:15]}
        test = {i.path for i in images[15:]}
        s = make_splits(images, groups, train, test, val_fraction=0.2, seed=1)
        self.assertEqual([i.path for i in s.removed_from_test], [images[19].path])
        self.assertEqual(len(s.test), 4)
        self.assertEqual(len(s.train) + len(s.val), 15)
        self.assertEqual(len(s.val), 3)

    def test_make_splits_rejects_lists_that_do_not_match_the_images(self):
        images = [img("A", "X 1")]
        with self.assertRaises(ValueError):
            make_splits(images, {images[0].path: "g"}, {"other"}, set(), 0.1, 1)


class CommittedSplitTests(unittest.TestCase):
    """Checks the files in splits/, which training reads."""

    def rows(self, name):
        with (config.SPLITS_DIR / f"{name}.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    def test_splits_do_not_overlap_and_cover_every_class(self):
        labels = set(load_labels(config.SPLITS_DIR / "labels.json"))
        paths = {}
        for name in ("train", "val", "test"):
            rows = self.rows(name)
            self.assertEqual({r["label"] for r in rows}, labels, name)
            for r in rows:
                self.assertNotIn(r["path"], paths, f"{r['path']} in {paths.get(r['path'])} and {name}")
                paths[r["path"]] = name
                self.assertEqual(r["path"].split("/")[2], r["label"])
        self.assertEqual(len(paths), 54305 - 289)

    def test_labels_are_the_38_plantvillage_classes_in_sorted_order(self):
        labels = load_labels(config.SPLITS_DIR / "labels.json")
        self.assertEqual(len(labels), config.NUM_CLASSES)
        self.assertEqual(labels, sorted(labels))

    @unittest.skipUnless(APP_LABELS.exists(), "the iOS app repo is not next to this one")
    def test_labels_match_the_app(self):
        self.assertEqual(load_labels(config.SPLITS_DIR / "labels.json"), json.loads(APP_LABELS.read_text()))


if __name__ == "__main__":
    unittest.main()
