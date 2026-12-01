"""
Streamlit UI for the fraud-detection agent.   Run from the repo root:  streamlit run agent/app.py
"""

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import agent, classical, tools  # noqa: E402

ICON = {"approve": "✅ approve", "manual_review": "⚠️ manual review", "reject": "❌ reject", "error": "🚫 error"}

st.set_page_config(page_title="ID fraud detection agent", layout="wide")
st.title("Identity document fraud detection")

with st.sidebar:
    st.header("Ollama (local LLM)")
    model = st.text_input("model", agent.OLLAMA_MODEL)
    running, installed, msg = agent.ollama_status(model=model)
    (st.success if running and installed else st.warning)(msg)
    st.caption("The CNN makes the fraud decision. Ollama only explains results and answers questions, "
               "and runs locally so document images never leave this machine.")
    st.header("Classifier")
    st.write(f"weights: `{Path(tools.DEFAULT_WEIGHTS).name}`" +
             ("" if Path(tools.DEFAULT_WEIGHTS).exists() else "  — **missing**"))
    st.write(f"approve below {tools.APPROVE_BELOW}, reject above {tools.REJECT_ABOVE}, otherwise manual review")
    st.caption("ResNet50 trained on 1,440 passport, driver's license and national ID images (idnet_sample). "
               "It also names the document type.")


def show_results(results):
    df = pd.DataFrame([{
        "file": Path(r["file"]).name,
        "document type": r.get("document_type", ""),
        "decision": ICON[r["decision"]],
        "fake probability": r.get("fake_probability"),
        "notes": "; ".join(r["warnings"] + ([r["error"]] if r.get("error") else [])),
    } for r in results])
    st.dataframe(df, use_container_width=True, hide_index=True)


tab_check, tab_scan, tab_pipe, tab_models, tab_ask, tab_log = st.tabs(
    ["Check documents", "Scan a folder", "Run data pipeline", "Models", "Ask the agent", "History"])

with tab_check:
    files = st.file_uploader("Upload one or more document images", type=["png", "jpg", "jpeg", "webp"],
                             accept_multiple_files=True)
    use_all = st.checkbox("Also score with LightGBM", value=classical.is_trained(),
                          disabled=not classical.is_trained(),
                          help="Train it first in the Models tab." if not classical.is_trained() else None)
    if files and st.button("Run pipeline", key="run_upload"):
        tools.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in files:
            p = tools.UPLOAD_DIR / f"{int(time.time())}_{Path(f.name).name}"
            p.write_bytes(f.getbuffer())
            paths.append(str(p))
        with st.spinner("classifying..."):
            results, summary, llm_used = agent.pipeline(paths, model=model)
        st.subheader("Summary" + (" (written by Ollama)" if llm_used else " (offline summary, Ollama not used)"))
        st.write(summary)
        show_results(results)
        cols = st.columns(min(len(paths), 4))
        for col, p, r in zip(cols, paths, results):
            col.image(p, caption=f"{r.get('document_type', '')}  {ICON[r['decision']]}  {r.get('fake_probability', '')}")
        if use_all:
            st.subheader("ResNet50 vs LightGBM")
            rows = {}
            scored = classical.score_images(paths)
            for p, r in zip(paths, results):
                name = Path(p).name.split("_", 1)[-1][:34]
                cell = {"ResNet50": f"{r['decision']} ({r.get('fake_probability')})" if r["decision"] != "error" else "error"}
                for model, v in scored[p].items():
                    cell["LightGBM" if model != "error" else "error"] = (
                        v if model == "error" else v["label"] + f" ({v['fake_probability']})")
                rows[name] = cell
            st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
            st.caption("Two different approaches (deep CNN on the image resized to 448x640, gradient boosting on forensic features of the full-size image), so they can disagree.")

with tab_scan:
    folder = st.text_input("Folder inside the repo", "idnet_sample/fake/passport")
    n = st.number_input("max images", 1, 200, 10)
    if st.button("Scan folder", key="run_scan"):
        try:
            d = tools.safe_path(Path(tools.ROOT) / folder)
            paths = sorted(str(x) for x in d.iterdir() if x.suffix.lower() in tools.IMAGE_EXT)[: int(n)]
            with st.spinner(f"classifying {len(paths)} images..."):
                results, summary, llm_used = agent.pipeline(paths, model=model)
            st.write(summary)
            show_results(results)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")

with tab_pipe:
    st.caption("Runs the team's pipeline (generate fakes → preprocess → extract features → train) in an isolated "
               "workspace under agent/workspaces/, so shared data folders are never overwritten.")
    src = st.text_input("Folder of genuine IDNet images (must be a 'positive' folder)", "data/sample/GRC/positive")
    if st.button("Run full pipeline", key="run_pipe"):
        try:
            run = tools.start_pipeline_run(src)
            st.write(f"workspace `{run['run_id']}` with {run['n_genuine_images']} genuine images")
            for stage in ("generate", "preprocess", "features", "train"):
                with st.spinner(f"running {stage}..."):
                    r = tools.run_pipeline_stage(run["run_id"], stage)
                (st.success if r["status"] == "ok" else st.error)(f"{stage}: {r['status']} in {r.get('seconds')}s")
                with st.expander(f"{stage} log"):
                    st.code(r.get("log_tail", r.get("detail", "")))
                if r["status"] != "ok":
                    break
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
    st.write("existing runs:", tools.list_pipeline_runs() or "none")

with tab_models:
    st.caption("ResNet50 (also identifies the document type) and LightGBM, both trained on the same 80% of "
               "the 1,800 images of idnet_sample (1,200 genuine, 600 fake) and tested on the same held-out 20% (360 images). "
               "Retrain the CNN with: cd 'deep learning algorithms' && python train_idnet.py")
    if st.button("Train / retrain LightGBM", key="train_models"):
        with st.spinner("extracting features and training LightGBM (about 3 minutes the first time)..."):
            try:
                info = tools.train_lightgbm()
                st.success(f"trained LightGBM: accuracy {info['accuracy']}")
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")
    cmp_ = tools.compare_models()
    rows = {k: {m: v[m] for m in ("accuracy", "precision", "recall", "f1", "roc_auc")}
            for k, v in cmp_.items() if isinstance(v, dict)}
    if rows:
        st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
    if not cmp_["LightGBM"]:
        st.info("LightGBM is not trained yet.")
    if cmp_["ResNet50"]:
        st.write(f"ResNet50 document-type accuracy: {cmp_['ResNet50']['document_type_accuracy']}")
        by_type = {k: v["accuracy_by_document_type"] for k, v in cmp_.items() if isinstance(v, dict)}
        st.write("fraud accuracy by document type")
        st.dataframe(pd.DataFrame(by_type), use_container_width=True)

with tab_ask:
    st.caption("Ask things like: 'how many documents were rejected so far?' or 'how accurate is the model?'")
    q = st.text_input("question")
    if q and st.button("Ask", key="ask"):
        if not (running and installed):
            st.error(msg)
        else:
            with st.spinner("agent is working..."):
                try:
                    answer, trace = agent.chat(q, model=model)
                    st.write(answer)
                    st.caption("tools called: " + (", ".join(t["tool"] for t in trace) or "none"))
                except Exception as e:
                    st.error(f"{type(e).__name__}: {e}")

with tab_log:
    st.json(tools.scan_summary())
