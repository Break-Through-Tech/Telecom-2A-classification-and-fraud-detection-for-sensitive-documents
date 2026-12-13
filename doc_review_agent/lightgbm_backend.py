"""Local classifier inference, bounded Ollama tool calls, and a review queue."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
from urllib import request, error, parse
import uuid

DECISIONS = ('genuine', 'fake', 'human_review')
REASONS = ('below_review_band', 'above_review_band', 'inside_review_band', 'additional_review')
FINAL_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {'decision': {'type': 'string', 'enum': list(DECISIONS)},
                   'reason': {'type': 'string', 'enum': list(REASONS)}},
    'required': ['decision', 'reason'],
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_project_module(path, name):
    """Load the user's local Python script, without running its __main__ block."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f'Missing project script: {path}')
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def decision_for_score(score, lower, upper):
    if not all(math.isfinite(float(v)) for v in (score, lower, upper)):
        raise ValueError('Score and review thresholds must be finite')
    if not (0 <= score <= 1 and 0 <= lower < upper <= 1):
        raise ValueError('Use 0 <= lower < upper <= 1 and a score in [0,1]')
    if score < lower:
        return 'genuine', 'below_review_band'
    if score > upper:
        return 'fake', 'above_review_band'
    return 'human_review', 'inside_review_band'


def load_bundle(bundle_path, repo):
    # joblib can execute Python when loading. Only load a bundle exported locally
    # by this project; the UI never accepts uploaded model files.
    import joblib
    import sklearn
    bundle = joblib.load(bundle_path)
    required = {'format_version', 'model', 'feature_names', 'extractor_file',
                'extractor_sha256', 'config_sha256', 'model_version', 'sklearn_version'}
    if not isinstance(bundle, dict) or not required.issubset(bundle) or bundle['format_version'] != 1:
        raise ValueError('Invalid model bundle. Run export_model.py first.')
    if bundle['sklearn_version'] != sklearn.__version__:
        raise ValueError('scikit-learn version changed since export; export the model again in this environment.')
    repo = Path(repo).resolve()
    extractor_path = repo / bundle['extractor_file']
    if not extractor_path.is_file():
        # A filename-only rename is allowed only when the content hash still matches.
        renamed = repo / 'extract-features-2B.py'
        if renamed.is_file():
            extractor_path = renamed
    if sha256_file(extractor_path) != bundle['extractor_sha256']:
        raise ValueError('Feature extractor changed since model export. Re-export after verifying the feature CSV.')
    if sha256_file(repo / 'config.py') != bundle['config_sha256']:
        raise ValueError('config.py changed since export. Re-export the model.')
    extractor = load_project_module(extractor_path, '_id_review_feature_extractor')
    if not hasattr(extractor, 'extract_team_features'):
        raise ValueError('The extractor must provide extract_team_features(color).')
    return bundle, extractor


def validate_upload(image_bytes):
    from PIL import Image
    if not image_bytes or len(image_bytes) > 10 * 1024 * 1024:
        raise ValueError('Upload a JPG or PNG no larger than 10 MB.')
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            width, height = image.size
            if image.format not in ('JPEG', 'PNG'):
                raise ValueError('Only JPG and PNG images are supported.')
            if min(width, height) < 256:
                raise ValueError('Use an original image with both dimensions at least 256 pixels.')
            if width * height > 25_000_000:
                raise ValueError('Image exceeds 25 megapixels.')
            image.verify()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('The uploaded bytes are not a valid JPG or PNG.') from exc
    return width, height


def classify_image(image_bytes, bundle, extractor):
    import cv2
    import numpy as np
    import pandas as pd
    validate_upload(image_bytes)
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('The uploaded bytes are not a readable image.')
    h, w = image.shape[:2]
    if min(h, w) < 256:
        raise ValueError('Use the original document image with both dimensions at least 256 pixels.')
    if h * w > 25_000_000:
        raise ValueError('Image exceeds 25 megapixels; use a smaller original scan/photo.')
    # Identical 295-feature calculation used by the batch extractor. Do not
    # generate new noise, JPEG edits, fake images, or training data at inference.
    features = extractor.extract_team_features(image)
    names = bundle['feature_names']
    if set(features) != set(names):
        raise ValueError('Upload feature names do not match the trained bundle. Recheck extractor and CSV.')
    frame = pd.DataFrame([[features[name] for name in names]], columns=names)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Image produced invalid features; review manually.')
    model = bundle['model']
    classes = list(model.classes_)
    if classes.count(1) != 1 or set(classes) != {0, 1}:
        raise ValueError('Bundle class mapping must be 0=real, 1=fake.')
    score = float(model.predict_proba(frame)[0, classes.index(1)])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Classifier returned an invalid fake-class score.')
    return {'fake_score': score, 'model_name': bundle['model_name'],
            'model_version': bundle['model_version'], 'feature_count': len(names),
            'score_calibrated': False, 'image_width': w, 'image_height': h}

