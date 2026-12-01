"""Run from the repository: python -m streamlit run id_review_app/app.py"""
import hashlib
import json
from pathlib import Path
import sys

import streamlit as st

APP = Path(__file__).resolve().parent
REPO = APP.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
from id_review_app.core import (classify_image, load_bundle, run_agent, save_review_case,
                  list_review_cases, resolve_case, validate_upload)

st.set_page_config(page_title='Document Review | Verizon ML', page_icon='🔎', layout='wide')
st.markdown('''<style>
.block-container{max-width:1200px;padding-top:2rem}h1{letter-spacing:-1px}
[data-testid="stMetric"]{background:#f2f5f9;border-radius:12px;padding:16px}
</style>''', unsafe_allow_html=True)
st.title('Document tampering review')
st.caption('Upload an ID image · Run the classifier through Ollama · Review uncertain cases')
st.info('Research prototype trained on synthetic edits. “Genuine” means no tampering flagged by this model; it does not verify identity or document authenticity.')

with st.sidebar:
    st.header('Local setup')
    bundle_text = st.text_input('Model bundle', str(APP/'models/idnet_bundle.joblib'))
    ollama_model = st.text_input('Ollama model with tool support', 'qwen3:1.7b')
    ollama_url = st.text_input('Local Ollama address', 'http://127.0.0.1:11434')
    st.divider()
    st.subheader('Review policy')
    lower, upper = st.slider('Send scores inside this range to review', 0.0, 1.0, (0.35, 0.65), 0.01)
    st.caption('Demo bounds, not validated operating thresholds. Select final bounds using development data and the costs of errors.')
    st.caption(f'Below {lower:.2f}: genuine candidate\n\nAbove {upper:.2f}: fake candidate\n\nBetween, including boundaries: human review')
    st.divider()
    st.caption('Images are processed locally. Review cases retain their image on this computer; other uploads are not written to disk. Ollama receives scores, not images.')

@st.cache_resource(show_spinner=False)
def resources(bundle_path, bundle_stamp, extractor_stamp, config_stamp):
    return load_bundle(bundle_path, REPO)

bundle = extractor = None
try:
    path = Path(bundle_text).expanduser().resolve()
    if not path.is_file():
        st.warning('Export the model first: python id_review_app/export_model.py --model "LightGBM"')
    else:
        bundle, extractor = resources(str(path), path.stat().st_mtime_ns,
                                      (REPO/'extract-features-2B.py').stat().st_mtime_ns,
                                      (REPO/'config.py').stat().st_mtime_ns)
except Exception as exc:
    st.error(str(exc))

upload_tab, review_tab = st.tabs(['Analyze an image', 'Human review queue'])
queue = APP/'review_queue'

with upload_tab:
    left, right = st.columns([1, 1], gap='large')
    with left:
        st.subheader('Upload a document')
        upload = st.file_uploader('JPG or PNG · original document image · up to 10 MB', type=['jpg', 'jpeg', 'png'])
        image_bytes = upload.getvalue() if upload else None
        if image_bytes:
            try:
                validate_upload(image_bytes)
            except Exception as exc:
                st.error(str(exc))
                image_bytes = None
        if image_bytes:
            try:
                st.image(image_bytes, caption='Current upload', use_container_width=True)
            except Exception:
                st.error('Cannot preview this image.')
        submitted = st.button('Analyze with Ollama', type='primary', disabled=not image_bytes or bundle is None or lower >= upper)
        st.caption('No image generation or retraining happens here.')
    current_key = hashlib.sha256(image_bytes).hexdigest() if image_bytes else None
    policy_key = (current_key, bundle.get('model_version') if bundle else None, lower, upper, ollama_model, ollama_url)
    if submitted:
        with st.spinner('Ollama is calling the classifier and selecting a route…'):
            outcome = run_agent(lambda: classify_image(image_bytes, bundle, extractor),
                                lower, upper, model=ollama_model, base_url=ollama_url)
            case_id = None
            queue_error = None
            if outcome['decision'] == 'human_review':
                try:
                    case_id = save_review_case(queue, image_bytes, outcome)['case_id']
                except Exception as exc:
                    queue_error = str(exc)
            st.session_state['analysis'] = {'key': policy_key, 'outcome': outcome,
                                            'case_id': case_id, 'queue_error': queue_error}
    with right:
        st.subheader('Review result')
        saved = st.session_state.get('analysis')
        if saved and saved['key'] == policy_key:
            outcome = saved['outcome']
            label = {'genuine': 'Genuine candidate', 'fake': 'Possible tampering', 'human_review': 'Human review required'}[outcome['decision']]
            display = {'genuine': st.success, 'fake': st.error, 'human_review': st.warning}[outcome['decision']]
            display(label)
            result = outcome['classifier']
            if result is not None:
                score = result['fake_score']
                st.metric('Fake-class model score', f'{score:.3f}', help='predict_proba output for the fake class. This score has not been calibrated as a real-world probability.')
                st.progress(min(1.0, max(0.0, score)))
                st.caption(f'{score*100:.1f} / 100 · uncalibrated score, not a verified chance of fraud')
                st.caption(f"{result['model_name']} · {result['feature_count']} features · {result['model_version']}")
            else:
                st.caption('No classifier score is available. No score was invented.')
            reasons = {
                'below_review_band': 'The classifier score is below the lower review boundary. Ollama selected the genuine-candidate route.',
                'above_review_band': 'The classifier score exceeds the upper review boundary. Ollama selected the possible-tampering route.',
                'inside_review_band': 'The score is inside the configured review band. A person should inspect the document.',
                'additional_review': 'Ollama requested additional human review.',
                'system_error': 'The tool call, classifier, or routing validation failed. A person should inspect the document.',
            }
            st.write(reasons[outcome['reason']])
            if outcome['error']:
                st.error(outcome['error'])
            if saved['case_id']:
                st.success('Added to the local human review queue. Case: ' + saved['case_id'])
            if saved['queue_error']:
                st.error('Could not save review case: ' + saved['queue_error'])
            with st.expander('Tool call and routing details'):
                st.json(outcome)
            st.download_button('Download result JSON', json.dumps(outcome, indent=2),
                               file_name='document_review_result.json', mime='application/json')
        else:
            st.write('Upload an image and choose Analyze with Ollama.')

with review_tab:
    st.subheader('Local human review queue')
    st.caption('Single-computer prototype. Reviewer labels are stored locally and do not retrain the classifier.')
    show_reviewed = st.checkbox('Include completed reviews')
    cases = [case for case in list_review_cases(queue) if show_reviewed or case.get('status') == 'pending']
    if not cases:
        st.write('No cases to review.')
    else:
        chosen = st.selectbox('Case', cases, format_func=lambda c: c['created_at']+' · '+c['case_id'][:8]+' · '+c['status'])
        image_name = chosen.get('image_file', '')
        case_image = queue/Path(image_name).name
        col1, col2 = st.columns(2)
        with col1:
            if case_image.is_file():
                try:
                    st.image(case_image.read_bytes(), use_container_width=True)
                except Exception:
                    st.warning('The retained upload cannot be previewed as an image.')
            else:
                st.warning('The retained image is unavailable.')
        with col2:
            st.json(chosen['analysis'])
            with st.form('review-'+chosen['case_id']):
                verdict = st.selectbox('Reviewer verdict', ['inconclusive', 'genuine', 'fake'])
                notes = st.text_area('Review notes', value=chosen.get('reviewer_notes', ''))
                done = st.form_submit_button('Save human review')
            if done:
                try:
                    resolve_case(queue, chosen['case_id'], verdict, notes)
                    st.success('Review saved.')
                    st.rerun()
                except Exception as exc:
                    st.error('Could not save review: '+str(exc))
