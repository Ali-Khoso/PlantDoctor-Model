#!/usr/bin/env bash
# Downloads the PlantVillage color images (about 920 MB) and the official train/test lists.
# Only raw/color is fetched, not the grayscale and segmented copies. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=https://github.com/spMohanty/PlantVillage-Dataset
COMMIT=7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
SPLITS=https://huggingface.co/datasets/mohanty/PlantVillage/resolve/9e97599868962bd0079b8db4b7f1efa9185fa1e7/splits
DEST=data/plantvillage

mkdir -p data
if [ ! -d "$DEST/.git" ]; then
  git clone --filter=blob:none --no-checkout "$REPO" "$DEST"
fi
git -C "$DEST" sparse-checkout set --no-cone 'raw/color/' 'leaf-map.json'
git -C "$DEST" checkout --quiet "$COMMIT"

for split in train test; do
  curl -fsSL -o "data/color_$split.txt" "$SPLITS/color_$split.txt"
done

echo "Images: $(find "$DEST/raw/color" -type f | wc -l | tr -d ' ') (expected 54305)"
