"""Leak-free train, validation and test splits.

PlantVillage often has several photos of the same leaf. If one lands in training and another in
test, the test score is inflated. Images are joined into one group when any of these hold:

1. The dataset's leaf map gives them the same leaf ID (within the same class).
2. One file name is the other's plus a copy suffix (" copy", " copy 2", " 1", ".1"). Many of
   these are the same leaf photographed again.
3. The files are byte-for-byte identical.

The official test split is kept, minus any image whose group also appears in the official
training split. Validation is carved from training by whole groups, stratified by class.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

COPY_SUFFIX = re.compile(r"^(.*\d)( copy( \d+)?| \d+|\.\d+)$")


@dataclass(frozen=True)
class Image:
    path: str  # relative to the dataset folder, e.g. "raw/color/Apple___healthy/x.JPG"
    label: str


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:  # path compression
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def list_images(dataset_dir: Path, images_subdir: str) -> list[Image]:
    root = dataset_dir / images_subdir
    return [
        Image(f"{images_subdir}/{label}/{name}", label)
        for label in sorted(os.listdir(root))
        if (root / label).is_dir()
        for name in sorted(os.listdir(root / label))
        if not name.startswith(".")
    ]


def photo_id(path: str) -> str:
    """'raw/color/C/uuid___Mary_HL 6318 copy.JPG' -> 'Mary_HL 6318 copy'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.split("___", 1)[-1]


def leaf_groups(images: list[Image], leaf_map: dict[str, list[str]], hashes: dict[str, str]) -> dict[str, str]:
    """Returns a group key for every image path."""
    uf = UnionFind()
    by_class_id: dict[tuple[str, str], str] = {}
    for image in images:
        uf.find(image.path)
        by_class_id[(image.label, photo_id(image.path))] = image.path

    for image in images:
        pid = photo_id(image.path)
        for entry in leaf_map.get(pid.lower(), []):
            label, _, leaf = entry.partition(":::")
            if label == image.label:
                uf.union(image.path, f"leaf:{label}:{leaf}")
        match = COPY_SUFFIX.match(pid)
        if match and (image.label, match.group(1)) in by_class_id:
            uf.union(image.path, by_class_id[(image.label, match.group(1))])

    first_with_hash: dict[str, str] = {}
    for image in images:
        digest = hashes[image.path]
        if digest in first_with_hash:
            uf.union(image.path, first_with_hash[digest])
        else:
            first_with_hash[digest] = image.path

    return {image.path: uf.find(image.path) for image in images}


def file_hashes(dataset_dir: Path, images: list[Image]) -> dict[str, str]:
    return {i.path: hashlib.md5((dataset_dir / i.path).read_bytes()).hexdigest() for i in images}


@dataclass
class Splits:
    train: list[Image]
    val: list[Image]
    test: list[Image]
    removed_from_test: list[Image]


def make_splits(
    images: list[Image],
    groups: dict[str, str],
    official_train: set[str],
    official_test: set[str],
    val_fraction: float,
    seed: int,
) -> Splits:
    known = {i.path for i in images}
    missing = (official_train | official_test) - known
    if missing or len(official_train | official_test) != len(known):
        raise ValueError(f"Official splits do not match the images on disk ({len(missing)} missing).")

    train_groups = {groups[i.path] for i in images if i.path in official_train}
    test, removed = [], []
    for image in images:
        if image.path in official_test:
            (removed if groups[image.path] in train_groups else test).append(image)

    # Validation: whole groups, about val_fraction of each class.
    rng = random.Random(seed)
    group_members: dict[str, list[Image]] = defaultdict(list)
    for image in images:
        if image.path in official_train:
            group_members[groups[image.path]].append(image)
    class_groups: dict[str, list[str]] = defaultdict(list)
    for key, members in sorted(group_members.items()):
        class_groups[members[0].label].append(key)

    val_keys: set[str] = set()
    for label in sorted(class_groups):
        keys = class_groups[label]
        rng.shuffle(keys)
        target = val_fraction * sum(len(group_members[k]) for k in keys)
        taken = 0
        for key in keys:
            if taken >= target:
                break
            val_keys.add(key)
            taken += len(group_members[key])

    train = [i for i in images if i.path in official_train and groups[i.path] not in val_keys]
    val = [i for i in images if i.path in official_train and groups[i.path] in val_keys]
    return Splits(train, val, test, removed)


def write_split(path: Path, images: list[Image]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows((i.path, i.label) for i in images)


def read_split(path: Path) -> list[Image]:
    with path.open(newline="") as f:
        return [Image(row["path"], row["label"]) for row in csv.DictReader(f)]


def load_leaf_map(dataset_dir: Path) -> dict[str, list[str]]:
    return json.loads((dataset_dir / "leaf-map.json").read_text())
