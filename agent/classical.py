"""
LightGBM fraud classifier (the one classical model we keep next to the ResNet50 CNN).

train(): extracts the team's 295 forensic features (extract-features-2B.py) from the FULL-SIZE color images in
idnet_sample/ (augmented_real vs fake, 600 + 600), trains LightGBM on the same grouped 80% split the
CNN uses, scores the other 20%, and saves the model plus metrics to agent/models/classical/.
score_images(paths): features straight from the uploaded image at its own resolution (no resizing, since
the features are built for full-resolution color) -> LightGBM. Images smaller than 256 px are rejected.

PyTorch and LightGBM each ship their own OpenMP runtime and crash if loaded into one process on macOS, so
train() and score_images() run in a separate Python process (this module's __main__) and the caller never
imports lightgbm.
"""

import importlib.util
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "agent" / "models" / "classical"
META_PATH = MODEL_DIR / "metadata.json"
MODEL_FILE = MODEL_DIR / "lightgbm.joblib"
FEATURES_CACHE = MODEL_DIR / "idnet_features_fullres.csv"
NAME = "LightGBM"
MIN_SIDE = 500  # the training documents are 1013x638 and larger

_mods = {}


def _load(script, name):
    """Import one of the team's hyphen-named scripts straight from the repo root."""
    if name not in _mods:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        spec = importlib.util.spec_from_file_location(name, ROOT / script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _mods[name] = mod
    return _mods[name]


def is_trained():
    return META_PATH.exists() and MODEL_FILE.exists()


def metadata():
    return json.loads(META_PATH.read_text()) if is_trained() else None


def _features_for(path):
    """The team's 295 features from the full-resolution color image, as extract-features-2B.py is designed to run."""
    color = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError("unreadable image")
    return _load("extract-features-2B.py", "team_features").extract_team_features(color)


def _train_impl():
    from lightgbm import LGBMClassifier
    from agent import idnet_data as D
    paths, fake, dtype, groups = D.load_samples()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if FEATURES_CACHE.exists() and len(pd.read_csv(FEATURES_CACHE, usecols=[0])) == len(paths):
        X = pd.read_csv(FEATURES_CACHE)
    else:
        with Pool(4) as pool:
            X = pd.DataFrame(pool.map(_features_for, paths, chunksize=10))
        X.to_csv(FEATURES_CACHE, index=False)
    tr, te = D.split_indices(fake, dtype, groups)
    t0 = time.time()
    model = LGBMClassifier(n_estimators=300, random_state=D.SEED, verbosity=-1)
    model.fit(X.iloc[tr], fake[tr])
    prob = model.predict_proba(X.iloc[te])[:, 1]
    pred = (prob >= 0.5).astype(int)
    y, td = fake[te], dtype[te]
    info = {
        "model": NAME, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_train": int(len(tr)), "n_test": int(len(te)), "feature_columns": list(X.columns),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred)), 4), "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(y, pred).tolist(),
        "accuracy_by_document_type": {t: round(float((pred[td == i] == y[td == i]).mean()), 4)
                                      for i, t in enumerate(D.DOC_TYPES)},
        "fit_seconds": round(time.time() - t0, 1),
    }
    joblib.dump(model, MODEL_FILE)
    META_PATH.write_text(json.dumps(info, indent=1))
    return {k: v for k, v in info.items() if k != "feature_columns"}


def _score_impl(path):
    info = metadata()
    if info is None:
        return {"error": "LightGBM is not trained yet (Models tab -> Train LightGBM)"}
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is not None and min(img.shape[:2]) < MIN_SIDE:
        return {"error": f"image is {img.shape[1]}x{img.shape[0]}; LightGBM needs a full-size scan "
                         f"(shorter side of at least {MIN_SIDE} px), its features break on downscaled images"}
    try:
        row = pd.DataFrame([_features_for(path)])[info["feature_columns"]]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    prob = float(joblib.load(MODEL_FILE).predict_proba(row)[0, 1])
    return {NAME: {"label": "fake" if prob >= 0.5 else "genuine", "fake_probability": round(prob, 3)}}


# ---- public API: run the work in a clean subprocess -------------------------------------------

_MARK = "@@JSON@@"


def _worker(*args, timeout=1800):
    proc = subprocess.run([sys.executable, "-m", "agent.classical", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=timeout)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_MARK):
            return json.loads(line[len(_MARK):])
    raise RuntimeError(f"LightGBM worker failed (exit {proc.returncode}): {proc.stderr.strip()[-600:]}")


def train():
    return _worker("train")


def score_images(paths):
    """{path: {'LightGBM': {label, fake_probability}} or {'error': ...}} for many images in one subprocess call."""
    return _worker("score", *paths) if paths else {}


def score_image(path):
    return score_images([str(path)])[str(path)]


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    result = _train_impl() if cmd == "train" else {p: _score_impl(p) for p in rest}
    print(_MARK + json.dumps(result))
