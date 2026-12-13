"""
Tools the fraud agent can call. Everything here is deterministic: the LightGBM classifier makes the
fraud decision, the LLM (Ollama) only decides which tool to run and explains the result.
"""

import importlib.util
import json
import os
import time
import math
from pathlib import Path

from PIL import Image
from doc_review_agent.lightgbm_backend import load_bundle, classify_image
from doc_review_agent.policy import load_policy, decide as policy_decide
from doc_review_agent.document_type import categorize

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "id_review_app" / "models"
DEFAULT_WEIGHTS = Path(os.environ.get("LIGHTGBM_BUNDLE", MODEL_DIR / "idnet_bundle.joblib"))
UPLOAD_DIR = ROOT / "doc_review_agent" / "uploads"
LOG_PATH = ROOT / "doc_review_agent" / "runs" / "scan_log.jsonl"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")

# decision policy: auto-decide only when the model is confident, send the middle to a human
APPROVE_BELOW = None
REJECT_ABOVE = None

# the LLM may only read files under these folders
ALLOWED_ROOTS = [ROOT.resolve(), UPLOAD_DIR.resolve()]

_clf = {}


def _load_classifier(weights):
    path = Path(weights).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Exported LightGBM bundle not found: {path}. Restore your existing "
            "id_review_app/models/idnet_bundle.joblib, or set LIGHTGBM_BUNDLE to its path. "
            "No CNN weights are required.")
    key = str(path)
    if key not in _clf:
        bundle, extractor = load_bundle(path, ROOT)
        if bundle.get("model_name", "").lower() != "lightgbm":
            raise ValueError("Expected the exported LightGBM bundle.")
        if len(bundle["feature_names"]) != 295:
            raise ValueError("Expected the final 295-feature team model.")
        _clf[key] = bundle, extractor
    return _clf[key]


def safe_path(path):
    p = Path(path).expanduser().resolve()
    if not any(p == r or r in p.parents for r in ALLOWED_ROOTS):
        raise PermissionError(f"{path} is outside the allowed folders")
    return p


def decide(fake_probability, policy=None):
    if policy is None:
        return "manual_review"
    return policy_decide(fake_probability,policy)


def classify_document(path, weights=DEFAULT_WEIGHTS):
    """Extract the training features and score with the frozen LightGBM bundle."""
    t0 = time.time()
    result = {"file": str(path), "warnings": []}
    try:
        p = safe_path(path)
        if p.suffix.lower() not in IMAGE_EXT:
            raise ValueError(f"unsupported file type {p.suffix}")
        bundle, extractor = _load_classifier(weights)
        pred = classify_image(p.read_bytes(), bundle, extractor)
        score = pred["fake_score"]
        result.update(fake_probability=score,
                      model_label="fake" if score >= 0.5 else "genuine",
                      decision="manual_review",
                      model_name=pred["model_name"], model_version=pred["model_version"],
                      feature_count=pred["feature_count"], score_calibrated=False,
                      size=[pred["image_width"], pred["image_height"]])
        try:
            policy=load_policy(bundle)
            result.update(decision=decide(score,policy), review_lower=policy["lower"],
                          review_upper=policy["upper"], policy_file=policy["policy_file"])
        except Exception as exc:
            result["warnings"].append(f"Review policy unavailable: {exc}. Routed to human review.")
        type_result=categorize(p)
        result["document_category"]=type_result
        result["document_type"]=type_result.get("document_type","unknown")
        if type_result.get("status")!="ok" or result["document_type"]=="unknown":
            result["decision"]="manual_review"
            result["warnings"].append("Document category unavailable or uncertain. Human review required. " + type_result.get("error",""))
        result["warnings"].append(
            "Uncalibrated model score, not a verified probability of real-world fraud. "
            "Evaluated on synthetic IDNet documents and simulated edits; other inputs may be out of scope.")
    except Exception as e:
        result.update(error=f"{type(e).__name__}: {e}", decision="error")
    result["seconds"] = round(time.time() - t0, 2)
    return result








def scan_folder(folder, weights=DEFAULT_WEIGHTS, limit=200):
    """Classify every image in a folder (non-recursive) and log each result."""
    f = safe_path(folder)
    files = sorted(x for x in f.iterdir() if x.suffix.lower() in IMAGE_EXT)[:limit]
    results = [classify_document(x, weights) for x in files]
    log_results(results)
    return results


def log_results(results):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(LOG_PATH, "a") as fh:
        for r in results:
            fh.write(json.dumps({"time": stamp, **r}) + "\n")


def scan_summary():
    """Counts of every decision ever logged, for ad-hoc analytics questions."""
    if not LOG_PATH.exists():
        return {"total": 0}
    rows = [json.loads(x) for x in LOG_PATH.read_text().splitlines() if x.strip()]
    counts = {}
    for r in rows:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    flagged = sorted((r for r in rows if r.get("fake_probability") is not None),
                     key=lambda r: -r["fake_probability"])[:5]
    return {"total": len(rows), "by_decision": counts,
            "most_suspicious": [{"file": r["file"], "fake_probability": r["fake_probability"]} for r in flagged]}


def model_report():
    """Report bundle provenance; do not fabricate evaluation metrics."""
    bundle, _ = _load_classifier(DEFAULT_WEIGHTS)
    return {"model_name": bundle["model_name"], "model_version": bundle["model_version"],
            "feature_count": len(bundle["feature_names"]),
            "training_rows": bundle.get("training_rows"), "feature_profile": bundle.get("feature_profile"),
            "note": "This is the exported primary model. Evaluation metrics are not inferred from the bundle."}














TOOL_FUNCS = {"classify_document": classify_document, "scan_folder": scan_folder,
              "scan_summary": scan_summary, "model_report": model_report}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "classify_document",
        "description": "Extract 295 training-matched features and score a document with frozen LightGBM. Returns an uncalibrated fake-class score and policy decision.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "scan_folder", "description": "Score images directly inside one repository folder using LightGBM.",
        "parameters": {"type": "object", "properties": {"folder": {"type": "string"}}, "required": ["folder"]}}},
    {"type": "function", "function": {
        "name": "scan_summary", "description": "Counts and scores from this LightGBM app's separate scan history.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "model_report", "description": "Read the frozen LightGBM bundle provenance and feature count. Does not invent evaluation metrics.",
        "parameters": {"type": "object", "properties": {}}}},
]
