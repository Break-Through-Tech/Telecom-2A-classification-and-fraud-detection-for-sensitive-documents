# Verizon ML: Streamlit + Ollama document review

A local prototype for the current **295-feature team classifier**. Upload one
JPG/PNG; Ollama requests `classify_document`; Python runs the saved classifier;
Ollama selects genuine, fake, or human review using the configured score band.
The app validates the route and retains uncertain cases in a local review queue.

## Place the folder

Copy the entire `id_review_app` folder into your existing project root, beside:

- `config.py`
- `train-classifier.py`
- `extract-features.py` (latest team-consistent extractor)
- `idnet_features.csv` (the current 295-feature CSV)

Do not replace your generation, preprocessing, extraction, or training scripts.
Keep the generated/processed manifests and matching image folders available
for the export parity checks. No generation or extraction rerun is required.

## 1. Use your training environment and install the UI

In PowerShell, from your project root, with your existing `.venv` active:

```powershell
python -m pip install -r id_review_app/requirements-ui.txt
```

Use the same environment that already runs your project. The app also relies on
your existing numpy, pandas, scikit-learn, joblib, LightGBM, XGBoost, OpenCV,
scikit-image and Pillow installations. Retain those versions. This package
adds Streamlit; it does not deliberately upgrade the model dependencies.

## 2. Export the classifier ONCE

```powershell
python id_review_app/export_model.py --model "LightGBM"
```

This command:

- Loads the current training script's `build_models()["LightGBM"]` definition.
- Validates the feature CSV using the existing source/fold checks.
- Recomputes one DEVELOPMENT example per document type to check that the
  extractor matches the CSV's 295 columns and their numerical values.
- Fits the classifier once on DEVELOPMENT rows only (normally 960).
- Does not score, fit, or tune against the held-out test set.
- Saves `id_review_app/models/idnet_bundle.joblib` and a metadata JSON.

This is a final fit with the current default settings, not another CV benchmark.
It does not repeat threshold tuning or claim a new test accuracy result.
Your previous CLI training run did not save its fitted model, so this one-time
fit is necessary. Upload inference never refits the model.

For a separate feature CSV:

```powershell
python id_review_app/export_model.py --features-file idnet_features_team.csv --model "LightGBM"
```

To export a new version, choose another `--output` path or move the old bundle
aside. Then select that bundle path in the Streamlit sidebar. Only load bundles
that you created/trust: joblib is a Python serialization format, not a safe
upload format. The interface accepts images, never uploaded model files.

If export reports feature differences, use the extractor and generated images
that actually produced the CSV. A column count of 295 alone does not establish
that an older adapted team extractor and the reference extractor are identical.

## 3. Install/run Ollama and a tool-capable local model

Install Ollama if needed: <https://ollama.com/download>

```powershell
ollama pull qwen3:8b
```

If Ollama is not already running, start it in a separate terminal:

```powershell
ollama serve
```

Keep it running while using the app. If the address is already in use, your
existing Ollama service may already be running; use that existing service.
The app defaults to `http://127.0.0.1:11434` and `qwen3:8b`. You can enter another
installed model supporting tool calling and structured JSON in the sidebar.
Model download is a one-time external download; the app uses local inference.

## 4. Start Streamlit

From the project root:

```powershell
python -m streamlit run id_review_app/app.py --server.address 127.0.0.1 --server.maxUploadSize 10
```

Open the localhost URL Streamlit prints. Upload an original JPG/PNG ID image,
then choose **Analyze with Ollama**. Do not add synthetic noise/edits to uploads.
Both dimensions must be at least 256 pixels; limit 10 MB and 25 megapixels.

## How routing works

The initial demo policy is:

| Fake-class score | Route |
| --- | --- |
| Below 0.35 | Genuine candidate |
| 0.35 through 0.65, inclusive | Human review |
| Above 0.65 | Possible tampering |

You can adjust the band in the sidebar. These numbers are **demonstration
settings**, not thresholds validated against your development data. Choose final
bounds using development predictions, error costs, and review capacity. Do not
use the held-out test set to tune them.

The classifier's `predict_proba` output is shown as a **fake-class model score**.
It has NOT been calibrated to represent a real-world chance of fraud. A score
of 0.72 does not establish a 72% chance that an actual ID upload is fraudulent.

Ollama receives no uploaded image and no identity information: only an opaque
upload ID, the returned score, classifier version, and routing policy. It must
call the classifier before making a recommendation. Its final answer is
restricted to decision/reason enums; the UI displays fixed explanatory text.
The app enforces the review band. Missing tool calls, invalid tool arguments,
classifier errors, invalid JSON, or a conflicting LLM route go to human review.
An LLM can request additional human review, but cannot accept a middle-band ID.
No fabricated score is substituted for a failed classifier result.

This is an agent-controlled tool workflow with a validated policy boundary,
not an unconstrained LLM guessing from an image or inventing its own confidence.

## Human review

Human-review cases are automatically saved in `id_review_app/review_queue/`,
including the uploaded image bytes, model result, band settings, and reason.
Use the **Human review queue** tab to inspect cases and save a genuine/fake/
inconclusive verdict with notes. Reviewer labels do not automatically retrain
the classifier. Cases persist after restarting the app.

Other images stay in memory and are not explicitly written to disk by this app.
No uploads are sent to Ollama or another external service. This is a local,
single-computer prototype, not an authenticated multi-reviewer production app.
The app folder's `.gitignore` excludes model bundles and retained review cases.
Keep the application bound to localhost as in the launch command above.

A "genuine candidate" means no tampering flagged by this classifier. It does
not authenticate the document or person. Training/evaluation used synthetic
edits; performance on real-world uploads is unverified.

## Tests and limits

```powershell
python -m unittest discover -s id_review_app -p "test_*.py" -v
```

13 checks passed in the build environment: score boundaries, LLM tool-call
validation, no fabricated score, middle-band enforcement, review persistence,
image validation, feature ordering/class mapping, and development-only export.
The export check uses a real sklearn logistic-regression fit with synthetic
features; image inference and LLM responses are mocked in unit tests.

Syntax was checked for all Python files. The live Streamlit UI, actual LightGBM
bundle export, actual OpenCV/scikit-image inference and a live Ollama model
were NOT run here, because those dependencies/services were unavailable.

If Ollama fails, check `ollama list`, confirm the selected model is installed,
and test `ollama run qwen3:8b` locally. First inference can take longer while the
LLM loads. If extractor/config code changes after export, re-export the bundle;
the app rejects code hashes that no longer match the saved version.

## API references used

- <https://docs.ollama.com/capabilities/tool-calling>
- <https://docs.ollama.com/capabilities/structured-outputs>
- <https://docs.ollama.com/api/chat>
