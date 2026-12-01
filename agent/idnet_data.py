"""
Shared data helpers for the team's IDNet dataset in idnet_sample/ (full-size color PNGs, 3 document types).

  augmented_real/<type>/X.png  genuine documents after the generator's capture simulation   -> class "real"
  fake/<type>/X.png            the same documents with a small localized tamper (about 0.1-1.2% of pixels) -> class "fake"
  real/<type>/                 the raw genuine originals (different file names, no capture noise)           -> class "real"

The raw originals are included so the models learn "tampered" and not "differs from the capture-noise look"
(trained without them, LightGBM called 89% of raw genuine documents fake). Each raw original is matched to its
augmented twin by image similarity (agent/raw_to_augmented.json), so a document, its augmented copy and its tampered
copy always share a group and never land on opposite sides of the split. 1,200 real + 600 fake in total.

This module must not import torch (LightGBM and PyTorch cannot share a process on macOS).
"""

import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "idnet_sample"
CLASS_DIRS = {"augmented_real": 0, "real": 0, "fake": 1}
RAW_MAP = ROOT / "agent" / "raw_to_augmented.json"  # raw original path -> file stem of its augmented twin
DOC_TYPES = ["passport", "drivers_license", "national_id"]
CNN_HW = (384, 544)  # (height, width) the CNN sees; the tampered patches are tiny, so keep resolution high
SEED = 42
TEST_FOLDS = 5  # hold out 1 of 5 grouped folds (20%) for testing


def load_samples(data_dir=DATA_DIR):
    """Return (paths, fake_labels, doc_type_ids, groups) as parallel lists/arrays (the order is deterministic)."""
    raw_map = json.loads(RAW_MAP.read_text())
    paths, fake, dtype, groups = [], [], [], []
    for folder, label in CLASS_DIRS.items():
        for ti, t in enumerate(DOC_TYPES):
            for p in sorted((Path(data_dir) / folder / t).glob("*.png")):
                stem = raw_map[str(p.relative_to(ROOT))] if folder == "real" else p.stem
                paths.append(str(p))
                fake.append(label)
                dtype.append(ti)
                groups.append(f"{t}/{stem}")
    if not paths:
        raise FileNotFoundError(f"no images found under {data_dir}")
    return paths, np.array(fake), np.array(dtype), np.array(groups)


def split_indices(fake, dtype, groups):
    """(train_idx, test_idx): one grouped, stratified (label x document type) hold-out fold."""
    strata = dtype * 2 + fake
    skf = StratifiedGroupKFold(TEST_FOLDS, shuffle=True, random_state=SEED)
    tr, te = next(iter(skf.split(np.zeros(len(fake)), strata, groups)))
    return tr, te


def load_cnn_rgb(path):
    """Full-size image -> RGB array at the CNN's input size (area-averaged, so tiny edits are not aliased away)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("unreadable image")
    img = cv2.resize(img, (CNN_HW[1], CNN_HW[0]), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
