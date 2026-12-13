"""Run from the repository root: python -m streamlit run doc_review_agent/app.py"""
import sys
import uuid
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from doc_review_agent import agent, tools
from doc_review_agent.policy import load_policy
from doc_review_agent.document_type import TYPE_MODEL

ICON = {"approve": "Approve", "manual_review": "Manual review", "reject": "Reject", "error": "Error"}
st.set_page_config(page_title="LightGBM document review", layout="wide")
st.title("Document review — LightGBM + ResNet50 categorizer")
st.caption("Independent app: doc_review_agent · existing agent folder is not used")
with st.sidebar:
    st.header("Fraud scoring: LightGBM")
    bundle = None
    st.code(str(tools.DEFAULT_WEIGHTS))
    try:
        bundle, _ = tools._load_classifier(tools.DEFAULT_WEIGHTS)
        st.success(f"LightGBM ready: {bundle['model_version']}")
        st.write(f"{len(bundle['feature_names'])} team features")
    except Exception as e:
        st.error(str(e))
    try:
        if bundle is None:
            raise ValueError("Load the LightGBM bundle first.")
        policy=load_policy(bundle)
        st.success(f"Review policy loaded: approve < {policy['lower']:.2f}; reject > {policy['upper']:.2f}")
        st.caption("Development-selected thresholds; uncalibrated fraud scores. Category uncertainty can escalate to review.")
        with st.expander("Policy evaluation"):
            st.json(policy.get("nested_development_policy_evaluation",{}))
    except Exception as exc:
        st.warning(f"No active review policy: {exc}. Results go to human review.")
    st.header("Document category: ResNet50")
    st.write(str(TYPE_MODEL))
    if not TYPE_MODEL.is_file():
        st.info("Train document categories: python -m doc_review_agent.train_document_type")
    st.caption("Passport / driver's license / national ID. This is a separate model, not the old fraud CNN.")
    st.header("Ollama")
    llm_model = st.text_input("Explanation model", agent.OLLAMA_MODEL)
    running, installed, message = agent.ollama_status(model=llm_model)
    (st.success if running and installed else st.info)(message)
    st.caption("Ollama explains results. LightGBM and the score policy determine decisions.")
st.caption("Evaluated on synthetic IDNet documents and simulated edits. Scores are uncalibrated; real-world document authenticity is not verified.")


def show_results(results):
    st.dataframe(pd.DataFrame([{
        "file": Path(r["file"]).name, "decision": ICON[r["decision"]],
        "fake-class score": r.get("fake_probability"),
        "document type": r.get("document_type", "unknown"),
        "type score": r.get("document_category",{}).get("document_type_score"),
        "model version": r.get("model_version"),
        "notes": "; ".join(r.get("warnings", []) + ([r["error"]] if r.get("error") else []))
    } for r in results]), hide_index=True, use_container_width=True)


def run_and_show(paths):
    with st.spinner("Scoring tampering with LightGBM and categorizing with ResNet50..."):
        results, summary, used = agent.pipeline(paths, model=llm_model)
    st.write(summary)
    st.caption("Ollama summary" if used else "Offline summary")
    show_results(results)
    st.session_state["last_results"] = results


check, scan, model_tab, ask, history = st.tabs(["Check documents", "Scan a folder", "Model", "Ask the agent", "History"])
with check:
    files = st.file_uploader("Original color document images (JPG or PNG, up to 10 MB each)",
                             type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if files and st.button("Check documents"):
        tools.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in files:
            if f.size > 10 * 1024 * 1024:
                st.error(f"{f.name}: exceeds 10 MB")
                continue
            path = tools.UPLOAD_DIR / f"{uuid.uuid4().hex}_{Path(f.name).name}"
            path.write_bytes(f.getbuffer())
            paths.append(str(path))
        if paths:
            run_and_show(paths)
            for start in range(0, len(paths), 4):
                for col, path in zip(st.columns(min(4, len(paths) - start)), paths[start:start + 4]):
                    col.image(path, caption=Path(path).name.split("_", 1)[-1])
with scan:
    folder = st.text_input("Folder inside the repository", "idnet_sample/fake/passport")
    limit = st.number_input("Maximum images", 1, 200, 10)
    if st.button("Scan folder"):
        try:
            directory = tools.safe_path(tools.ROOT / folder)
            paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))[:int(limit)]
            if not paths:
                st.info("No JPG or PNG images directly in this folder. Choose a category subfolder.")
            else:
                run_and_show(paths)
        except Exception as e:
            st.error(str(e))
with model_tab:
    try:
        st.json(tools.model_report())
    except Exception as e:
        st.error(str(e))
    st.write("LightGBM scores tampering; a separate ResNet50 encoder with a trained category head predicts document type. Scanning does not train either model.")
    st.caption("Uploads are decoded in color, grayscale maps are calculated at native resolution, and selected features use a resized image inside the matching extractor. No dataset-wide scripts run on uploads.")
with ask:
    question = st.text_input("Question", placeholder="How many documents were sent to manual review?")
    if question and st.button("Ask"):
        if not (running and installed):
            st.error(message)
        else:
            try:
                with st.spinner("Checking tools..."):
                    answer, trace = agent.chat(question, model=llm_model)
                st.write(answer)
                st.caption("Tools: " + (", ".join(t["tool"] for t in trace) or "none"))
            except Exception as e:
                st.error(str(e))
with history:
    st.json(tools.scan_summary())
    if "last_results" in st.session_state:
        show_results(st.session_state["last_results"])
    st.caption("History is stored separately in doc_review_agent/runs/scan_log.jsonl.")
