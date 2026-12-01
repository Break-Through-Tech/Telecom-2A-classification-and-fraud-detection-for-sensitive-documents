# cv for fraud detection at verizon

classification and fraud detection for sensitive identity documents (telecom-2a), break through tech ai studio, fall 2026, in partnership with verizon.

## team members

| name | github handle | contribution |
|------|---------------|--------------|
| margaret cartee | @margaret-ca | hog/lbp feature extraction, synthetic fraud generation |
| abdullah suleman | @abdullahsulem | data collection, exploratory data analysis, dataset documentation |
| aarav rajeev gupta | @A-Arav0307 | data preprocessing, feature engineering, data validation |

## project overview

verizon onboards wireless and wireline customers with identity documents such as passports, driver's licenses, and national id cards. some of those documents are forged. the goal of this project is to build a binary classifier that looks at an image of an identity document and labels it genuine or fake, so that identity theft can be caught during onboarding.

planned milestones:

1. binary classification of genuine vs fake documents (current)
2. an ai agent that calls the classifier to flag fraud on submitted documents
3. multi-class classification of document type (passport, driver's license, national id)

current focus: a cnn that distinguishes genuine from fake passports (see `deep learning algorithms/`). a classical hog/lbp baseline is included for comparison.

## data

source: the idnet identity document analysis dataset on kaggle (chitreshkr/idnet-identity-document-analysis), a synthetic dataset of about 597,900 identity document images (about 400 gb) covering passports, driver's licenses from 10 u.s. states, and national id cards from 10 european countries. the full archive is not stored in this repository.

local samples in this repository:

- `idnet_sample/` : the team's dataset, full-size color png, split by document type (`passport`, `drivers_license`, `national_id`, 200 each): `real/` (raw genuine originals), `augmented_real/` (the same documents after the generator's capture simulation) and `fake/` (the augmented copies with a small localized tamper, about 0.1-1.2% of pixels). `augmented_real/` and `fake/` share file names, so each fake has a real twin. both models train on this folder.
- the grayscale `idnet_processed/` copy (identical to the gray version of `idnet_sample/`), the webp `idnet_sample_compressed/` copy and the old `idnet_processed_manifest.csv` were removed as unused; `preprocess.py` recreates the grayscale version in a pipeline workspace. old scripts live in `archived-files/`.
- `data/sample/` : a separate local pull made with `scripts/sample_idnet.py` (not committed). it contains genuine passport images from the `positive` folder of the grc archive.

## what has been done so far

- sampled a small subset of the dataset by document type (`image-slice.py`, `config.py`).
- built a streaming sampler that reads images straight from the kaggle download without fetching the whole archive. it can filter by folder (for example `--include /positive/`) and logs the folders it reaches (`scripts/sample_idnet.py`).
- generated synthetic fake documents from the sampled real ones, with two approaches: whole-image degradation using blur, noise, and compression (`generate-fake.py`), and localized tampering using copy-move and splice patches (`generate-fake-localized.py`).
- compressed the samples to webp (`compress.py`).
- preprocessed images to grayscale and 256x256, and wrote a manifest (`preprocess.py`).
- extracted hog and lbp features (`extract-features.py`).
- explored the data (`exploration.ipynb`) and prototyped the sampling and preprocessing steps in colab (`preprocessing_pipeline.ipynb`, with its model-training cells removed).

## model results (grc passports, 75 genuine + 75 real idnet forgeries)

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

## cnn scripts (`deep learning algorithms/`)

- `train_cnn.py` : cross-validated training (`--arch resnet18|resnet50|effnet_b0`, `--reencode 90`), or `--final` to train on all data and save `<name>.pt`
- `baseline_hog_lbp.py` : hog/lbp features with svm, random forest, logistic regression, same split and metrics
- `predict.py` : `ForgeryClassifier("final_r50.pt").predict(path)` returns label and fake probability (entry point for the agent milestone)
- `noise_experiment.py` / `plot_noise.py` : noise comparison above and its heatmap
- `make_report.py` : builds `results_table.md`, `roc_curves.png`, `confusion_best.png`
- the trained weights (`final_r50.pt`, about 90 mb) are not committed; recreate with `python train_cnn.py --arch resnet50 --final --name final_r50`

## noise comparison (300 genuine passports)

`idnet_sample/` now holds 300 genuine passports and 300 fakes made by `generate-fake.py` (blur, noise, compression, dropout). `deep learning algorithms/noise_experiment.py` builds extra fakes by adding gaussian, poisson, or salt-and-pepper noise to the same genuine passports, each at a mild and a moderate level. A resnet18 (402x568 input, 8 epochs) is trained on one fake type and tested on all of them, with 5-fold cross-validation split by passport. rows = training fakes, columns = test fakes. heatmap: `deep learning algorithms/noise_heatmap.png`.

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
- training on `generate_fake` generalizes to every noise type (accuracy 1.0) and reaches 0.945 accuracy / 0.994 auc on its own fakes, so it is the most robust training set.
- caveat: these are all synthetic degradations of a clean image, which is much easier than the real idnet forgeries above. high scores here do not mean forged documents will be caught.

## fraud detection agent (`agent/`)

an automatic pipeline: upload or point at document images, the cnn (`deep learning algorithms/idnet_r50.pt`) scores each one and names its document type (passport, drivers license or national id), a policy turns the score into approve / manual review / reject, every result is logged, and a local ollama model writes a short explanation and answers questions about past scans. the cnn makes the decision; the llm never overrides it.

- `agent/tools.py` : tools (classify one document, scan a folder, scan history summary, model report). paths are restricted to the repo and `agent/uploads/`. policy: approve below 0.2 fake probability, reject above 0.6, otherwise manual review.
- `agent/pipeline.py` : runs the team's data/model pipeline (`generate-fake-2B.py` → `preprocess.py` → `extract-features-2B.py` → `train-classifier.py`) in an isolated workspace under `agent/workspaces/`, so the shared `idnet_*` folders and csvs are never overwritten. genuine images must come from a `positive` folder (the generator refuses sources it cannot verify as genuine). the agent calls it with one tool, `run_data_pipeline`; a 75-image run takes about 40 seconds.
- `agent/classical.py` : trains lightgbm on the 295 `extract-features-2B.py` features, computed from the full-size color images in `idnet_sample/` (that script is built for full-resolution color: shrinking images to 256x256 grayscale dropped accuracy from 0.91 to 0.59 on the same images). same split as the cnn. saves the model to `agent/models/classical/` (not committed) and scores uploads at their own resolution; images under 500 px are refused. it runs in a subprocess because pytorch and lightgbm crash if loaded into one process on macos.
- `agent/idnet_data.py` : shared dataset loader and grouped 80/20 split for both models (1,200 genuine + 600 fake from `idnet_sample/`). `raw_to_augmented.json` links each raw genuine original to its augmented twin so a document and its copies never straddle the split.
- `deep learning algorithms/train_idnet.py`, `predict_idnet.py` : multi-task resnet50 (fake vs genuine + document type) at 384x544, with checkpointing so a crash resumes.
- `agent/agent.py` : the agent, built with langgraph and langchain-ollama (`ChatOllama`). two graphs, shown below. the cnn always makes the decision; ollama only explains and answers questions.
- `agent/app.py` : streamlit ui with tabs for uploading documents (scored by the cnn and, optionally, lightgbm), scanning a folder, running the data pipeline, training and comparing models, asking the agent, and history.
- `agent/test_agent.py` : smoke tests (decisions, bad input, path restriction, tool-calling loop against a fake ollama server, ui render).

agent graphs (print them with `python -m agent.agent graph`):

```mermaid
graph TD;
    START --> classify;
    classify -->|CNN scores + decision rule, results logged| check_llm;
    check_llm -.->|Ollama up| summarize_llm;
    check_llm -.->|Ollama down| summarize_offline;
    summarize_llm --> END;
    summarize_offline --> END;
```

```mermaid
graph TD;
    START --> agent;
    agent -.->|tool calls| tools;
    tools --> agent;
    agent -.->|final answer| END;
```

the first graph is the document pipeline (a conditional edge picks the ollama or the offline summary, so it works without ollama). the second is the chat agent: the llm chooses tools from `agent/tools.py`, they run as plain python, and the loop stops after 5 rounds.

why ollama: it runs the llm locally, so identity document data never goes to an outside service. it is only used to explain results and answer questions, not to detect fraud.

run it:

```
brew install ollama libomp && ollama serve  # separate terminal (libomp is needed by xgboost on macos)
ollama pull llama3.1:8b                     # or set OLLAMA_MODEL to another tool-calling model
pip install -r requirements.txt
python train_idnet.py   # from "deep learning algorithms/", trains the resnet50 (about 30 min on a laptop; needs ~16 gb ram)
streamlit run agent/app.py                  # from the repo root
python agent/test_agent.py                  # smoke tests
```

## models trained on idnet_sample (1,200 genuine + 600 fake, 3 document types)

genuine = `real/` (raw originals) + `augmented_real/` (with the generator's capture noise); fake = `fake/` (augmented copies with a small tamper covering 0.1-1.2% of pixels). a fake, its augmented twin and the matching raw original share a group, so the split never separates them: 1,440 images train, 360 are held out (240 genuine, 120 fake). same split for both models. because 2 of 3 held-out images are genuine, always answering "genuine" scores 0.667 accuracy; compare f1 and auc.

| model | accuracy | precision | recall | f1 | roc auc |
|---|---|---|---|---|---|
| lightgbm (295 forensic features, full-size images) | 0.969 | 0.991 | 0.917 | 0.952 | 0.994 |
| resnet50 (multi-task, 384x544) | 0.667 | 0.500 | 0.633 | 0.559 | 0.749 |

- lightgbm detects the tampering well; resnet50 does not. the tampered patch is tiny, and resizing the whole document to 384x544 blurs it, so the cnn is close to chance at fraud detection (about the same accuracy as always answering genuine). training on full-resolution crops of the document is the next thing to try.
- resnet50 does identify the document type: 100% on the held-out images (passport, drivers license, national id).
- findings that shaped this setup: lightgbm needs full-size images (on 256x256 grayscale copies it scored 0.71 and called every full-size genuine image fake); and the raw genuine originals must be in the training set, otherwise lightgbm learns "looks like the capture-noise augmentation = genuine" and called 89% of raw originals fake.
- caveats: one 20% split, not cross-validation; each document type comes from one template (grc, wv, rus), so this does not show generalization to other countries. the agent's approve / reject policy still uses the resnet50 score, which is now weak for fraud; switching the decision to lightgbm is the obvious follow-up.

limits: a small local model (llama3.1:8b) was unreliable at multi-step tool use, so the pipeline is exposed as a single one-call tool. the models only know the three document templates above, so other documents or countries are out of scope; the agent warns when the document-type confidence is below 70%. the smoke tests use a fake ollama server, so they check the plumbing, not the quality of a real llm.

## repository layout

- `config.py` : shared paths and constants
- `image-slice.py`, `generate-fake.py`, `generate-fake-localized.py`, `compress.py`, `preprocess.py`, `extract-features.py` : data pipeline, run in that order
- `scripts/sample_idnet.py` : streaming sampler for the kaggle archive
- `exploration.ipynb`, `preprocessing_pipeline.ipynb` : notebooks
- `requirements.txt` : python dependencies

## setup

```
git clone https://github.com/Break-Through-Tech/Telecom-2A-classification-and-fraud-detection-for-sensitive-documents.git
cd Telecom-2A-classification-and-fraud-detection-for-sensitive-documents
pip install -r requirements.txt
```

to pull a sample straight from kaggle, put your kaggle access token at `~/.kaggle/access_token`, install `stream-unzip`, then run for example:

```
python scripts/sample_idnet.py --include /positive/ --max-images 75 --per-folder 75 --max-download-mb 8000
```

the genuine images in the grc archive start about 5 gb into the download.

## next steps

- get more forged passports and other countries/document types, then re-check the cnn and baseline.
- improve face-replacement detection (the weakest forgery type).
- let lightgbm (or both models) drive the approve / manual review / reject decision, and retrain the cnn on full-resolution crops.
- later milestones: the ai agent, then multi-class document type classification.
