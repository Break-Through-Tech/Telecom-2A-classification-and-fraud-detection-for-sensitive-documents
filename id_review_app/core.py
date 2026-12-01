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


def ollama_json(base_url, endpoint, payload=None, timeout=180):
    url = parse.urlsplit(base_url)
    # This deliverable is a local Ollama app. Restrict endpoints to loopback.
    if url.scheme not in ('http', 'https') or url.hostname not in ('localhost', '127.0.0.1', '::1') or url.username or url.password or url.query or url.fragment or url.path not in ('', '/'):
        raise ValueError('Use a local Ollama URL, for example http://127.0.0.1:11434')
    data = json.dumps(payload).encode() if payload is not None else None
    req = request.Request(base_url.rstrip('/') + endpoint, data=data,
                          headers={'Content-Type': 'application/json'},
                          method='POST' if payload is not None else 'GET')
    try:
        # A local endpoint should never go through a configured external proxy.
        opener = request.build_opener(request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)
    except error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:600]
        raise RuntimeError(f'Ollama HTTP {exc.code}: {detail}') from exc
    except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError('Cannot get a valid Ollama response. Check that Ollama is running and the model is installed.') from exc


def run_agent(classifier, lower, upper, model='qwen3:1.7b', base_url='http://127.0.0.1:11434', chat=None):
    """The LLM calls the local tool, then selects a structured route.

    A route outside the score policy is downgraded to human review. No fake
    score is fabricated if the LLM or classifier fails. Images never go to LLM.
    """
    decision_for_score(0.5, lower, upper)
    upload_id = str(uuid.uuid4())
    result = None
    events = []
    send = chat or (lambda payload: ollama_json(base_url, '/api/chat', payload))
    schema = {
        'type': 'function', 'function': {
            'name': 'classify_document',
            'description': 'Run the frozen local document-tampering classifier on the current upload. Returns the actual fake-class score.',
            'parameters': {'type': 'object', 'additionalProperties': False,
                           'properties': {'upload_id': {'type': 'string', 'enum': [upload_id]}},
                           'required': ['upload_id']},
        },
    }
    system = (
        'You route a synthetic-benchmark document tampering detector. First call classify_document exactly once for the supplied upload_id. '
        'You cannot inspect the image. Use only its tool result. Fake scores are uncalibrated, not verified fraud probabilities. '
        f'Policy: score < {lower} => genuine; score > {upper} => fake; scores in [{lower}, {upper}] => human_review. '
        'You may request additional human review, but never override the middle band. '
        'After receiving the tool result, return only JSON with decision and reason. '
        'Reasons: below_review_band, above_review_band, inside_review_band, additional_review. '
        'Never infer a tamper type, edited location, identity, or proof of authenticity.'
    )
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': f'Analyze upload_id={upload_id} using classify_document, then route it.'}]
    try:
        for attempt in range(2):
            response = send({'model': model, 'messages': messages, 'tools': [schema],
                             'stream': False, 'options': {'temperature': 0}})
            message = response.get('message', {})
            calls = message.get('tool_calls') or []
            if not calls:
                messages.append({'role': 'assistant', 'content': str(message.get('content', ''))})
                messages.append({'role': 'user', 'content': 'No classifier result exists yet. Call classify_document now.'})
                continue
            if len(calls) != 1:
                raise ValueError('Expected exactly one classifier tool call.')
            function = calls[0].get('function', {})
            arguments = function.get('arguments', {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if function.get('name') != 'classify_document' or arguments != {'upload_id': upload_id}:
                raise ValueError('Ollama requested an invalid tool or upload ID.')
            result = classifier()
            score = result['fake_score']
            expected, reason = decision_for_score(score, lower, upper)
            tool_result = dict(result, review_lower=lower, review_upper=upper,
                               policy_decision=expected, policy_reason=reason)
            events.append({'tool': 'classify_document', 'result': tool_result})
            messages.append(message)
            messages.append({'role': 'tool', 'tool_name': 'classify_document',
                             'content': json.dumps(tool_result)})
            break
        if result is None:
            raise ValueError('Ollama did not call the classifier. Choose a model supporting tool calling.')
        messages.append({'role': 'user', 'content': 'Return your final routing JSON using this schema: ' + json.dumps(FINAL_SCHEMA)})
        response = send({'model': model, 'messages': messages, 'stream': False,
                         'format': FINAL_SCHEMA, 'options': {'temperature': 0}})
        final = json.loads(response.get('message', {}).get('content', ''))
        decision, reason = final.get('decision'), final.get('reason')
        expected, expected_reason = decision_for_score(result['fake_score'], lower, upper)
        valid = (decision == expected and reason == expected_reason) or (decision == 'human_review' and reason == 'additional_review')
        if not valid:
            raise ValueError('Ollama response conflicted with the validated score policy.')
        return {'decision': decision, 'reason': reason, 'classifier': result,
                'agent_model': model, 'events': events, 'error': None,
                'review_lower': lower, 'review_upper': upper}
    except Exception as exc:
        return {'decision': 'human_review', 'reason': 'system_error', 'classifier': result,
                'agent_model': model, 'events': events, 'error': str(exc),
                'review_lower': lower, 'review_upper': upper}


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_review_case(queue_dir, image_bytes, outcome):
    queue = Path(queue_dir).resolve()
    queue.mkdir(parents=True, exist_ok=True)
    case_id = str(uuid.uuid4())
    # Preserve original uploaded bytes as an opaque local file. No filename or
    # filesystem path is accepted from the LLM.
    image = queue / (case_id + '.image')
    image.write_bytes(image_bytes)
    payload = {'case_id': case_id, 'created_at': datetime.now(timezone.utc).isoformat(),
               'status': 'pending', 'image_file': image.name,
               'image_sha256': hashlib.sha256(image_bytes).hexdigest(), 'analysis': outcome}
    try:
        atomic_json(queue / (case_id + '.json'), payload)
    except Exception:
        image.unlink(missing_ok=True)
        raise
    return payload


def list_review_cases(queue_dir):
    queue = Path(queue_dir)
    result = []
    for path in sorted(queue.glob('*.json'), reverse=True):
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('case_id') != path.stem:
                continue
            result.append(payload)
        except (OSError, ValueError):
            continue
    return sorted(result, key=lambda row: row.get('created_at', ''), reverse=True)


def resolve_case(queue_dir, case_id, verdict, notes):
    # UUID parsing prevents directory traversal through IDs.
    case_id = str(uuid.UUID(case_id))
    if verdict not in ('genuine', 'fake', 'inconclusive'):
        raise ValueError('Invalid reviewer verdict')
    path = Path(queue_dir) / (case_id + '.json')
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload.update(status='reviewed', reviewer_verdict=verdict,
                   reviewer_notes=str(notes), reviewed_at=datetime.now(timezone.utc).isoformat())
    atomic_json(path, payload)
    return payload
