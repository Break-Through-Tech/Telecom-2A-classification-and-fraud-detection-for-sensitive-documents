"""
Tools the fraud agent can call. Everything here is deterministic: the CNN classifier makes the
fraud decision, the LLM (Ollama) only decides which tool to run and explains the result.
"""

import importlib.util
import json
import os
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "deep learning algorithms"
DEFAULT_WEIGHTS = Path(os.environ.get("FRAUD_MODEL", MODEL_DIR / "idnet_r50.pt"))
UPLOAD_DIR = ROOT / "agent" / "uploads"
LOG_PATH = ROOT / "agent" / "runs" / "scan_log.jsonl"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")

# the CNN also names the document type; below this confidence the document is probably out of scope
LOW_TYPE_CONFIDENCE = 0.7
# decision policy: auto-decide only when the model is confident, send the middle to a human
APPROVE_BELOW = 0.2
REJECT_ABOVE = 0.6

# the LLM may only read files under these folders
ALLOWED_ROOTS = [ROOT.resolve(), UPLOAD_DIR.resolve()]

_clf = {}


def _load_classifier(weights):
    weights = str(weights)
    if weights not in _clf:
        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"model weights not found at {weights}. Train them with: cd 'deep learning algorithms' && "
                "python train_idnet.py")
        spec = importlib.util.spec_from_file_location("predict_idnet", MODEL_DIR / "predict_idnet.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _clf[weights] = mod.IdnetClassifier(weights)
    return _clf[weights]


def safe_path(path):
    p = Path(path).expanduser().resolve()
    if not any(p == r or r in p.parents for r in ALLOWED_ROOTS):
        raise PermissionError(f"{path} is outside the allowed folders")
    return p


def decide(fake_probability):
    if fake_probability < APPROVE_BELOW:
        return "approve"
    if fake_probability > REJECT_ABOVE:
        return "reject"
    return "manual_review"


def classify_document(path, weights=DEFAULT_WEIGHTS):
    """Validate an image, score it with the CNN, and return a verdict dict."""
    t0 = time.time()
    result = {"file": str(path), "warnings": []}
    try:
        p = safe_path(path)
        if p.suffix.lower() not in IMAGE_EXT:
            raise ValueError(f"unsupported file type {p.suffix}")
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            result["size"] = list(im.size)
        pred = _load_classifier(weights).predict(p)
        result.update(fake_probability=pred["fake_probability"], model_label=pred["label"],
                      document_type=pred["document_type"], document_type_confidence=pred["document_type_confidence"],
                      decision=decide(pred["fake_probability"]))
        if pred["document_type_confidence"] < LOW_TYPE_CONFIDENCE:
            result["warnings"].append(
                f"document type is uncertain ({pred['document_type']} at {pred['document_type_confidence']:.0%}); "
                "it may not be a passport, driver's license or national ID, so treat the score with caution")
    except Exception as e:  # report instead of crashing a batch
        result.update(error=f"{type(e).__name__}: {e}", decision="error")
    result["seconds"] = round(time.time() - t0, 2)
    return result


def classify_all_models(path, weights=DEFAULT_WEIGHTS):
    """Score one document with the ResNet50 CNN and with LightGBM."""
    from agent import classical
    cnn = classify_document(path, weights)
    out = {"file": cnn["file"], "cnn": {k: cnn.get(k) for k in ("decision", "fake_probability", "document_type", "error")}}
    if cnn.get("error"):
        return out
    out["lightgbm"] = classical.score_image(safe_path(path))
    return out


def train_lightgbm():
    """Extract features from the full-size images in idnet_sample and train + save the LightGBM model (about 3 minutes)."""
    from agent import classical
    info = classical.train()
    return {k: info[k] for k in ("n_train", "n_test", "accuracy", "f1", "roc_auc")}


def compare_models():
    """Held-out test metrics of the two models, ResNet50 and LightGBM, on the same split of idnet_sample."""
    from agent import classical
    keys = ("accuracy", "precision", "recall", "f1", "roc_auc")
    cnn = model_report().get("ResNet50")
    lgbm = classical.metadata()
    return {"ResNet50": cnn,
            "LightGBM": None if lgbm is None else {k: lgbm[k] for k in (*keys, "accuracy_by_document_type")},
            "note": "Both models were tested on the same held-out 20% of idnet_sample (360 images)."}


def scan_folder(folder, weights=DEFAULT_WEIGHTS, limit=200):
    """Classify every image in a folder (non-recursive) and log each result."""
    f = safe_path(folder)
    files = sorted(x for x in f.iterdir() if x.suffix.lower() in IMAGE_EXT)[:limit]
    results = [classify_document(x, weights) for x in files]
    log_results(results)
    return results


def scan_folder_compact(folder, limit=20):
    """Chat-friendly folder scan: scans up to `limit` images and returns counts plus a short list, not a raw dump."""
    results = scan_folder(folder, limit=min(int(limit), 50))
    counts, types = {}, {}
    for r in results:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
        if r.get("document_type"):
            types[r["document_type"]] = types.get(r["document_type"], 0) + 1
    flagged = [{"file": Path(r["file"]).name, "decision": r["decision"], "fake_probability": r.get("fake_probability")}
               for r in results if r["decision"] != "approve"][:10]
    return {"scanned": len(results), "by_decision": counts, "by_document_type": types, "needs_action": flagged}


def classify_for_chat(path):
    """classify_document for the chat agent; a small LLM sometimes passes a folder, so scan it instead of failing."""
    try:
        if safe_path(path).is_dir():
            return scan_folder_compact(path)
    except Exception:
        pass
    return classify_document(path)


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
    """Held-out test results of the ResNet50 CNN (from idnet_r50.json), including document-type accuracy."""
    fp = MODEL_DIR / "idnet_r50.json"
    if not fp.exists():
        return {}
    r = json.loads(fp.read_text())
    out = {k: round(r[k], 3) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "document_type_accuracy")}
    out["accuracy_by_document_type"] = {k: round(v, 3) for k, v in r["accuracy_by_document_type"].items()}
    return {"ResNet50": out}


def start_pipeline_run(source_folder, document_type="passport"):
    """Create an isolated workspace for the data/model pipeline from a folder of genuine images."""
    from agent import pipeline
    return pipeline.start_run(safe_path(Path(ROOT) / source_folder), document_type)


def run_pipeline_stage(run_id, stage, feature_set=None):
    """Run one pipeline stage (generate, preprocess, features, train) in a workspace."""
    from agent import pipeline
    return pipeline.run_stage(run_id, stage, feature_set=feature_set)


def run_full_pipeline(run_id, feature_set=None):
    """Run all four stages in order, stopping at the first failure."""
    from agent import pipeline
    return pipeline.run_all(run_id, feature_set=feature_set)


def run_data_pipeline(source_folder="data/sample/GRC/positive", document_type="passport", feature_set=None):
    """One call: create a workspace from genuine images and run every stage. Returns the run_id and each stage's result."""
    run = start_pipeline_run(source_folder, document_type)
    from agent import pipeline
    steps = pipeline.run_all(run["run_id"], feature_set=feature_set)
    ok = all(x["status"] == "ok" for x in steps) and len(steps) == len(pipeline.STAGES)
    return {"run_id": run["run_id"], "n_genuine_images": run["n_genuine_images"],
            "succeeded": ok, "stages": steps}


def pipeline_status(run_id):
    from agent import pipeline
    return pipeline.pipeline_status(run_id)


def list_pipeline_runs():
    from agent import pipeline
    return pipeline.list_runs()


TOOL_FUNCS = {"classify_document": classify_for_chat, "scan_folder": scan_folder_compact,
              "scan_summary": scan_summary, "model_report": model_report,
              "start_pipeline_run": start_pipeline_run, "run_pipeline_stage": run_pipeline_stage,
              "run_full_pipeline": run_full_pipeline, "run_data_pipeline": run_data_pipeline,
              "classify_all_models": classify_all_models, "train_lightgbm": train_lightgbm,
              "compare_models": compare_models, "pipeline_status": pipeline_status,
              "list_pipeline_runs": list_pipeline_runs}

# schemas in the format Ollama's /api/chat expects
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "classify_document",
        "description": "Check one identity document image and return fake_probability, a decision (approve, manual_review, reject) and the detected document_type (passport, drivers_license, national_id).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path to the image"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "scan_folder",
        "description": "Check up to 20 images in a folder (default) and return counts per decision and document type plus the files that need action.",
        "parameters": {"type": "object", "properties": {"folder": {"type": "string"}, "limit": {"type": "integer", "description": "max images, default 20, at most 50"}}, "required": ["folder"]}}},
    {"type": "function", "function": {
        "name": "scan_summary",
        "description": "Counts of approve/manual_review/reject/error decisions from all past scans, plus the most suspicious files.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "model_report",
        "description": "Held-out metrics of the ResNet50 CNN only. For which model is best or how accurate the models are, use compare_models instead.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "run_data_pipeline",
        "description": "Run the whole data and model pipeline in one call (generate fakes, preprocess, extract features, train) on a folder of genuine IDNet images, in an isolated workspace. Returns run_id, whether it succeeded, and each stage's status.",
        "parameters": {"type": "object", "properties": {
            "source_folder": {"type": "string", "description": "folder of genuine images, default data/sample/GRC/positive"},
            "document_type": {"type": "string", "description": "passport, drivers_license or national_id"}}}}},
    {"type": "function", "function": {
        "name": "classify_all_models",
        "description": "Check one document with both models (ResNet50 CNN and LightGBM) and show what each says.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "train_lightgbm",
        "description": "Train and save the LightGBM model on the full-size images in idnet_sample (takes a few minutes the first time).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "compare_models",
        "description": "Accuracy, precision, recall, F1 and ROC-AUC of ResNet50 and LightGBM on the same held-out test set. Use this for questions like which model is best or how accurate the models are.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "pipeline_status",
        "description": "Stage statuses and output files for a pipeline run.",
        "parameters": {"type": "object", "properties": {"run_id": {"type": "string"}}, "required": ["run_id"]}}},
    {"type": "function", "function": {
        "name": "list_pipeline_runs",
        "description": "List existing pipeline run ids.",
        "parameters": {"type": "object", "properties": {}}}},
]
