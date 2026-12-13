# cv for fraud detection at verizon

classification and fraud detection for sensitive identity documents (telecom-2a), break through tech ai studio, fall 2026, in partnership with verizon.

## team members

| name | github handle | contribution |
|------|---------------|--------------|
| margaret cartee | @margaret-ca | feature extraction, synthetic fraud generation, model testing |
| abdullah suleman | @abdullahsulem | data collection, exploratory data analysis, dataset documentation |
| aarav rajeev gupta | @A-Arav0307 | data preprocessing, feature engineering, agent pipeline |

## project overview

verizon onboards wireless and wireline customers with identity documents such as passports, driver's licenses, and national id cards. some of those documents are forged. the goal of this project is to build a binary classifier that looks at an image of an identity document and labels it genuine or fake, so that suspicious uploads can be prioritized for human review during onboarding.

project milestones:

1. binary classification of genuine vs fake documents
2. an ai agent that calls the classifier, logs results, and explains them to an analyst
3. classification of document type (passport, driver's license, national id)

current focus: the app in `doc_review_agent/` uses lightgbm to score possible tampering, resnet50 to identify document type, and a local ollama model to explain results and answer questions. the llm does not override scores or the review policy. earlier cnn experiments remain in `deep learning algorithms/` and `agent/`.

this is a research prototype using synthetic documents, not a production identity-verification system. detecting image edits does not establish who owns a document or whether it is legally valid.

## project highlights

- reached 94.6% held-out test accuracy, 95.0% fake recall, and 0.993 roc-auc with lightgbm on our reported 1,200-image experiment.
- compared 12 classifiers using five source-separated development folds and selected lightgbm by development f1.
- extracted 295 features describing local texture, noise, compression differences, color, and repeated regions.
- built a streamlit review app with document categorization, scan history, and local llm explanations, with an offline summary when ollama is unavailable.

## data

source: the [idnet identity document analysis dataset on kaggle](https://www.kaggle.com/datasets/chitreshkr/idnet-identity-document-analysis), a synthetic identity-document benchmark. “genuine” or “real” means untampered within this synthetic dataset, not a real customer's document. the full archive is not stored in git.

the reported 94.6% experiment starts with 600 verified untampered sources: 200 each from the configured `national_id` (rus), `drivers_license` (wv), and `passport` (grc) categories. each source creates one noisy genuine copy and one fake copy, producing 1,200 examples: 600 genuine and 600 fake.

local samples and outputs:

- `idnet_sample/` : full-size images organized by document type, with `real/` (original sources), `augmented_real/` (noisy genuine copies), and `fake/` (edited noisy copies). 600 originals plus 1,200 generated copies can mean 1,800 files on disk, even though the reported experiment uses only 1,200 rows. original jpg/png formats are followed for generated copies.
- `idnet_processed/` : grayscale png copies recreated by `preprocess.py`. these retain their existing resolution; the current pipeline does not shrink all images to 256x256. the team feature extractor also loads the matching generated color images.
- `data/sample/` : a separate sample used in earlier passport experiments, including verified genuine images from the grc `positive` folder. some sample images are already tracked in git.
- generated manifests and feature csvs record source ids, checksums, labels, split assignments, and tampering methods. local archives, working csvs, weights, and generated outputs should be kept out of new commits. ignore rules do not remove files that are already tracked.

### fake generation and preprocessing

both genuine and fake copies receive the same noise rule before editing: gaussian noise with sigma 2–6, or poisson noise with scale 60–120. genuine copies do not receive localized blur or an extra shared brightness change.

fakes receive one of five equally represented edits: local rotation, partial blur, copy-move, splice, or text replacement. full-image blur is excluded. copy-move and splice use softly blended patches, jpeg quality 60–90, and small patch brightness changes. text tampering covers a strip and writes a replacement date.

sources are assigned to development/test partitions before edits are created. an original and its fake twin stay together; splice donors come from the same document category and partition. positive-folder filtering, checksums, and output guards help avoid contaminated sources, stale outputs, and related-image leakage.

`preprocess.py` decodes both classes consistently and saves grayscale pngs. `extract-features-2B.py` checks that the generated color and processed grayscale images match. the current team profile measures forensic maps at full resolution and uses a separate 512x320 view for selected texture and color features.

### data exploration

![class and document counts in the reported experiment](docs/images/dataset_balance.png)

each category has 200 genuine and 200 fake examples, so class/category counts are balanced. however, each category comes from one configured country/state source, which limits what we can conclude about unfamiliar templates.

![tampering counts in development and held-out test data](docs/images/tamper_distribution.png)

each method has 96 development fakes and 24 test fakes. this makes differences in recall easier to compare, but one missed test image changes a method's recall by about 4.2 percentage points. these plots use reported experiment counts, not a new audit of the current dataset.

## what has been done so far

- sampled verified genuine images by document type (`image-slice.py`, `config.py`).
- built a streaming sampler that reads images from kaggle without downloading the entire archive (`scripts/sample_idnet.py`).
- generated five fake-only tampering styles while applying the same noise rule to both classes (`generate-fake-2B.py`).
- prepared grayscale pngs and manifests while preserving matching color images for the feature extractor (`preprocess.py`).
- extracted 295 forensic features (`extract-features-2B.py`, profile `team`).
- compared 12 classifiers and evaluated the selected lightgbm model on reserved test sources (`train-classifier.py`).
- added resnet50 document categorization and a local review app (`doc_review_agent/`).
- explored the data in `exploration.ipynb` and prototyped earlier preparation steps in `preprocessing_pipeline.ipynb`.

## features and model selection

the 295 features consist of 12 global/noise-profile measurements, 160 lbp texture values, 48 lab color values, 36 coarse anomaly summaries, 36 fine anomaly summaries, one jpeg-grid mismatch value, and two copy-move matching values. anomaly summaries describe extrema, spread, and unusual regions relative to the rest of the document. hog contributes edge-direction anomaly summaries rather than a full raw hog vector.

tree ensembles can learn interactions among these measurements. logistic regression provides a simpler linear comparison, while svm, nearest neighbors, and an mlp test other decision boundaries. we selected lightgbm by mean development f1, not by choosing whichever model looked best on the test set.

the most influential reported gain features describe fine-grid jpeg error at quality 90: range, top-three robust anomaly mean, minimum, and standard deviation. together they account for about 57.1% of training gain importance. that shows dependence on compression-related patterns, not proof that the features identify fraud outside this dataset. gain is training-objective improvement, not a percentage of predictions explained.

## model results (600 genuine + 600 synthetic fakes)

960 images are used for development and 240 for the held-out test. development uses five saved source folds: each round trains on 768 images and validates on 192. real/fake twins never cross the split. the test has 120 genuine and 120 fake images.

development results below are five-fold means. precision and recall refer to the fake class. accuracy measures overall correctness; precision measures how often a fake prediction is correct; recall measures how many fakes are caught; f1 balances precision and recall; roc-auc measures ranking across thresholds.

| model | accuracy | precision | recall | f1 | roc-auc |
|---|---:|---:|---:|---:|---:|
| **lightgbm (selected)** | **0.934** | **0.980** | **0.887** | **0.931** | **0.981** |
| xgboost | 0.930 | 0.968 | 0.890 | 0.927 | 0.981 |
| extra trees | 0.926 | 0.975 | 0.875 | 0.922 | 0.982 |
| adaboost | 0.919 | 0.955 | 0.879 | 0.915 | 0.972 |
| logistic regression | 0.919 | 0.947 | 0.887 | 0.916 | 0.971 |
| random forest | 0.911 | 0.957 | 0.863 | 0.907 | 0.974 |
| neural network (mlp) | 0.910 | 0.937 | 0.881 | 0.907 | 0.971 |
| svm (linear) | 0.907 | 0.928 | 0.883 | 0.905 | 0.965 |
| decision tree | 0.883 | 0.903 | 0.860 | 0.880 | 0.883 |
| svm (rbf) | 0.857 | 0.984 | 0.727 | 0.835 | 0.960 |
| k-nearest neighbors | 0.765 | 0.978 | 0.542 | 0.696 | 0.892 |
| gaussian naive bayes | 0.664 | 0.855 | 0.396 | 0.538 | 0.773 |

held-out lightgbm results, using the default 0.50 binary cutoff:

| accuracy | precision | recall | f1 | roc-auc |
|---:|---:|---:|---:|---:|
| 0.946 | 0.942 | 0.950 | 0.946 | 0.993 |

![held-out lightgbm confusion matrix](docs/images/lightgbm_confusion_matrix.png)

227 of 240 predictions were correct: 113 genuine and 114 fake images. seven genuine images were flagged, and six fakes were missed.

| tampering method | detected / test fakes | recall |
|---|---:|---:|
| copy-move | 23 / 24 | 0.958 |
| partial blur | 24 / 24 | 1.000 |
| rotation | 23 / 24 | 0.958 |
| splice | 21 / 24 | 0.875 |
| text | 23 / 24 | 0.958 |

splice had the most test misses; copy-move and rotation were harder in development. these small samples do not establish a reliable ranking of difficulty. repeated changes based on this test would make it part of development, so future changes need fresh evaluation data.

these are classifier results, not an evaluation of the full agent or its approve/review/reject policy. the older experiments below use different data and protocols and should be interpreted separately.

## earlier model results (grc passports, 75 genuine + 75 idnet forgeries)

this separate experiment used idnet-provided forgeries. it is not the 1,200-image experiment above.

5-fold cross-validation grouped by photo id (a document and its forged copy never straddle the split). full table in `deep learning algorithms/results_table.md`, plots in `roc_curves.png` and `confusion_best.png`.

| model | accuracy | f1 | roc-auc | face-replacement recall |
|---|---|---|---|---|
| resnet50 (best cnn) | 0.953 | 0.952 | 0.980 | 0.76 |
| resnet50, jpeg-reencoded | 0.933 | 0.932 | 0.982 | 0.72 |
| resnet18 | 0.907 | 0.901 | 0.969 | 0.56 |
| efficientnet-b0 | 0.860 | 0.851 | 0.939 | 0.40 |
| hog+lbp random forest | 1.000 | 1.000 | 1.000 | 1.00 |
| hog+lbp svm / logreg | 0.98 / 0.99 | 0.98 / 0.99 | 0.995 / 1.000 | 1.00 / 0.96 |

caveats: only 150 images from one document template, so these numbers are optimistic and noisy. the near-perfect hog/lbp score on a fixed-layout template should not be read as proof the classifier generalizes; it needs more data and other countries before it is trusted. genuine images are png and one forgery type is jpg, so every model was also run with all images re-encoded as jpeg; results barely changed.

## earlier cnn scripts (`deep learning algorithms/`)

- `train_cnn.py` : cross-validated training (`--arch resnet18|resnet50|effnet_b0`, `--reencode 90`), or `--final` to train on all data and save `<name>.pt`
- `baseline_hog_lbp.py` : hog/lbp features with svm, random forest, logistic regression, same split and metrics
- `predict.py` : `ForgeryClassifier("final_r50.pt").predict(path)` returns label and fake probability (entry point for the earlier cnn agent)
- `noise_experiment.py` / `plot_noise.py` : noise comparison above and its heatmap
- `make_report.py` : builds `results_table.md`, `roc_curves.png`, `confusion_best.png`
- the trained weights (`final_r50.pt`, about 90 mb) are not committed; recreate with `python train_cnn.py --arch resnet50 --final --name final_r50`

## earlier noise comparison (300 genuine passports)

this historical experiment used 300 genuine passports and 300 fakes made by the earlier `generate-fake.py` (blur, noise, compression, dropout), rather than the current five-edit generator. `deep learning algorithms/noise_experiment.py` builds extra fakes by adding gaussian, poisson, or salt-and-pepper noise to the same genuine passports, each at a mild and a moderate level. a resnet18 (402x568 input, 8 epochs) is trained on one fake type and tested on all of them, with 5-fold cross-validation split by passport. rows = training fakes, columns = test fakes. heatmap: `deep learning algorithms/noise_heatmap.png`.

accuracy:

| train \ test | gauss mild | gauss mod | poisson mild | poisson mod | s&p mild | s&p mod | generate_fake |
|---|---|---|---|---|---|---|---|
| gaussian (mod) | 0.500 | 1.000 | 0.500 | 1.000 | 0.500 | 1.000 | 0.500 |
| poisson (mod) | 0.500 | 1.000 | 0.500 | 1.000 | 0.500 | 1.000 | 0.500 |
| salt & pepper (mod) | 0.500 | 0.500 | 0.500 | 0.542 | 0.500 | 1.000 | 0.500 |
| generate_fake | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.945 |

roc-auc:

| train \ test | gauss mild | gauss mod | poisson mild | poisson mod | s&p mild | s&p mod | generate_fake |
|---|---|---|---|---|---|---|---|
| gaussian (mod) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.617 |
| poisson (mod) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.604 |
| salt & pepper (mod) | 0.943 | 1.000 | 0.985 | 1.000 | 1.000 | 1.000 | 0.555 |
| generate_fake | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 |

takeaways:

- a model trained on one moderate noise type detects the other moderate noise types perfectly, so gaussian, poisson, and salt-and-pepper are easy for the cnn to tell apart from a clean passport.
- accuracy of 0.500 with roc-auc near 1.0 on the mild columns means the model ranks noisy images above clean ones but its scores fall under the 0.5 cutoff. the threshold would need recalibrating for mild noise.
- none of the noise-trained models transfer to the `generate_fake` fakes (auc 0.55-0.62), which are blur and compression based.
- training on `generate_fake` generalizes to every noise type (accuracy 1.0) and reaches 0.945 accuracy / 0.994 auc on its own fakes, within that experiment. this does not establish robustness to other datasets.
- caveat: these are all synthetic degradations of a clean image, which is much easier than the idnet-provided forgeries above. high scores here do not mean forged documents will be caught.

## fraud detection agent (`doc_review_agent/`)

an automatic pipeline: upload or point at document images, lightgbm scores each one, resnet50 predicts its document type, a policy turns the score into approve / manual review / reject, the result is logged, and a local ollama model writes an explanation. the llm can also answer questions using recorded results. it never overrides the classifier score or decision rule.

- `doc_review_agent/lightgbm_backend.py` : loads the exported bundle, checks extractor/config compatibility, and extracts the same 295 features used in training.
- `doc_review_agent/document_type.py`, `type_worker.py` : use resnet50 embeddings and a trained logistic head to predict `passport`, `drivers_license`, or `national_id`. an uncertain or unavailable category sends the image to review. this new categorizer is separate from the earlier multi-task cnn.
- `doc_review_agent/tools.py` : tools to classify one document, scan a folder, summarize scan history, and retrieve the model report. paths are restricted to allowed local locations.
- `doc_review_agent/policy.py` : current manual rule: approve below 0.20, reject above 0.80, otherwise manual review. exact boundaries go to review. scores are not calibrated probabilities.
- `doc_review_agent/agent.py` : two langgraph workflows, shown below. uploads are classified directly; the chat llm chooses tools when answering analyst questions.
- `doc_review_agent/app.py` : streamlit interface for uploads, scans, questions, and results.
- `doc_review_agent/train_document_type.py` : trains the document-type head on development genuine images.
- `doc_review_agent/calibrate_thresholds.py` : development-only nested threshold diagnostics. the current manual policy loader bypasses saved threshold reports, so running this does not switch the app's active thresholds.

agent graphs (print them with `python -m doc_review_agent.agent graph`):

```mermaid
flowchart TD
    A[uploaded images] --> B[classify, categorize, apply policy, log]
    B --> C{ollama available?}
    C -->|yes| D[llm summary]
    C -->|no| E[offline summary]
```

```mermaid
flowchart TD
    A[analyst question] --> B[llm]
    B -->|tool call| C[python tool]
    C -->|result| B
    B -->|final answer| D[reply]
```

the first graph works without ollama. the second is a bounded tool loop. scan history persists locally, but each chat question starts a new conversation; the agent does not learn from uploads or retrain itself.

why ollama: it runs locally and receives structured classifier results rather than uploaded image bytes. the current default is `qwen3:1.7b`, a smaller alternative to the earlier `llama3.1:8b`. local storage still needs appropriate access controls and retention rules for sensitive documents.

the manual 0.20/0.80 policy is a prototype choice, not a validated safety guarantee: development diagnostics found it approved 48 of 480 fakes. stricter threshold selection targeting at most 1% automatic errors in each class selected no automatic approvals and sent 65.5% of images to review in nested evaluation. this is the tradeoff between review workload and automatic errors. document-type escalation can add more reviews.

## other experiments and the earlier agent

`agent/` and `deep learning algorithms/` preserve a separate teammate workflow, including cnn inference, isolated data-pipeline runs, and a larger grouped experiment using raw originals as extra genuine examples. that experiment used 1,200 genuine + 600 fake images, with a 1,440/360 train/test split; it is not the balanced 960/240 experiment reported above.

its previously reported results were:

| model | accuracy | precision | recall | f1 | roc-auc |
|---|---:|---:|---:|---:|---:|
| lightgbm (295 forensic features, full-size images) | 0.969 | 0.991 | 0.917 | 0.952 | 0.994 |
| resnet50 (multi-task, 384x544) | 0.667 | 0.500 | 0.633 | 0.559 | 0.749 |

these are historical results from a different setup, not a direct comparison with the current app. later larger-data and original-image tests also showed poor lightgbm transfer. template, augmentation, and preprocessing differences can change the scores substantially. the current app uses lightgbm for fraud scoring and resnet50 for document type; it does not require the earlier fraud cnn's `final_r50.pt` weights.

## repository layout

- `config.py` : shared paths, sampling settings, and output guards
- `image-slice.py`, `generate-fake-2B.py`, `preprocess.py`, `extract-features-2B.py` : current data pipeline, run in that order
- `train-classifier.py` : source-separated model comparison and optional held-out evaluation
- `id_review_app/export_model.py` : verifies feature parity and exports the selected model
- `doc_review_agent/` : current review app, classifier tools, categorization, and policy
- `agent/`, `deep learning algorithms/` : earlier and parallel teammate workflows
- `scripts/sample_idnet.py` : streaming sampler for the kaggle archive
- `exploration.ipynb`, `preprocessing_pipeline.ipynb` : notebooks
- `docs/` : annotated figures and the script that recreates them
- `requirements.txt` : python dependencies

## setup

run commands from the repo root. these examples use windows powershell.

```powershell
git clone https://github.com/Break-Through-Tech/Telecom-2A-classification-and-fraud-detection-for-sensitive-documents.git
cd Telecom-2A-classification-and-fraud-detection-for-sensitive-documents
```

if the current app has not yet merged into `main`, switch to `chore/repo-cleanup` before installing dependencies:

```powershell
git switch chore/repo-cleanup
```

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

on macos/linux, activate with `source .venv/bin/activate`. use a compatible training environment when loading an existing model; dependencies are not yet fully version-locked.

### run the app

restore these trusted model artifacts from the team, or create them using the reproduction steps below:

- `id_review_app/models/idnet_bundle.joblib` : the lightgbm bundle
- `doc_review_agent/models/doc_type_resnet50.pt` : the resnet50 document-type model

the weights are not committed, and no public download is currently configured. a fresh clone alone is not enough to run inference. the bundle must match the feature extractor/config; restore compatible files or rebuild rather than bypassing the hash checks.

install [ollama](https://ollama.com/download) separately from python, open a new terminal, and run:

```powershell
ollama pull qwen3:1.7b
ollama serve
```

if the desktop app already runs the server, a second `ollama serve` is unnecessary. ollama is optional for classification; without it, the app produces an offline summary. chat needs a running tool-capable model.

```powershell
python -m streamlit run doc_review_agent/app.py
```

cli alternatives:

```powershell
python -m doc_review_agent.agent scan "idnet_sample/fake/passport"
python -m doc_review_agent.agent ask "how many documents were rejected?"
python -m doc_review_agent.agent graph
```

scanning classifies supported images directly inside a folder; it does not train models or scan subfolders recursively. uploads and logs remain on disk. optional environment overrides include `LIGHTGBM_BUNDLE`, `DOC_TYPE_MODEL`, `OLLAMA_MODEL`, and `OLLAMA_URL`.

### reproduce the reported classical pipeline

use a separate experiment workspace with empty output locations. these stages refuse to overwrite existing outputs; preserve working data and models in a backup outside that workspace. a fresh clone may already contain tracked sample images, which also need to be preserved before rerunning sampling.

provide the matching idnet archive at `data/files-archive`, or use the sampler's kaggle streaming fallback with dataset access available. confirm `config.py` uses 200 sources per category, seed 42, five folds, and `USE_COMPRESSED_INPUT = False`.

```powershell
python image-slice.py
python generate-fake-2B.py
python preprocess.py
python extract-features-2B.py --profile team
python train-classifier.py --features-file idnet_features.csv --metric f1
```

expect 1,200 rows with 295 feature columns plus metadata, split into 960 development and 240 test rows. preserve the exact manifests, feature csv, environment, and source version. different source inventories or versions may not reproduce identical scores.

after freezing model settings, evaluate the reserved test split and export:

```powershell
python train-classifier.py --features-file idnet_features.csv --model "LightGBM" --metric f1 --evaluate-test
python -m id_review_app.export_model --model "LightGBM"
python -m doc_review_agent.train_document_type
```

the exporter fits development rows only and verifies feature parity. the separate document-type head uses development genuine images. exports refuse to overwrite existing model files.

optional diagnostics and documentation figures:

```powershell
python -m doc_review_agent.calibrate_thresholds --features-file idnet_features.csv
python docs/generate_readme_figures.py
```

threshold selection uses development folds, not test sources; it does not calibrate probability scores or replace the saved inference model. the current manual policy bypasses its saved reports. the figure script uses reported aggregate results, not new training or evaluation.

## what worked and what we learned

- matching training and inference preprocessing matters. a small change in compression, noise, or resolution can shift forensic features even when images look the same.
- source grouping helps prevent a real image and its fake twin from leaking across evaluation splits, but it does not test transfer to new templates or real customer photos.
- compression and local anomaly features worked well for our generated edits. their strong contribution also raises the risk of learning generation artifacts instead of broader signs of fraud.
- high accuracy alone is not enough: missed fakes, wrongly flagged genuine images, and review workload all matter. the binary classifier's test score does not measure the full agent.
- the new document categorizer has not been given a held-out accuracy in this readme. the earlier multi-task cnn's document-type results should not be reused as its score.

## next steps

- improve data quality and coverage: idnet is synthetic, so test on authorized real-world captures, additional templates, camera conditions, and unseen edits.
- evaluate generalization by holding out whole templates/countries, not only source images.
- investigate missed splices and other local edits using fresh evaluation data.
- evaluate the complete app: categorization, fake scores, review routing, and human-review volume together.
- choose thresholds based on the cost of missed fraud and false alarms, then freeze the policy and test it independently. investigate probability calibration.
- pin dependencies, document artifact access, and align the stale sidebar/test expectations with the current manual policy.
- define upload/log retention and access controls before using sensitive customer documents.

## acknowledgments

thank you to our verizon challenge advisor, dhananjaya (dj) ramachandra; our coaches, srihari kamath and hrushikesh shetty; and break through tech ai studio for their guidance and support. we also acknowledge the idnet dataset creators and the open-source tools used in this project.

## license

no project license has been specified in a `LICENSE` file. the team should choose and add an approved license if the project is intended to be open source. dataset, pretrained-weight, and dependency terms apply separately; this readme does not grant permission to reuse them.