# Software Requirements Specification

**Project:** AI Document Classification & Routing System  
**Team:** Ahmed Mahmoud Mostafa Abdelkarim, Abdelrahman Mohamed Ezz  
**Repository:** https://github.com/nhahub/NHA-5-168  
**Version:** 1.4  
**Based on:** Business Requirements Document v1.3

---

## 1. Introduction

### 1.1 Purpose

The Business Requirements Document (BRD) explains why the system is built and what counts as success. This document specifies what the system must do (functional requirements) and how well it must do it (non-functional requirements), in a form that can be built and tested.

**Audience:** the project team and the course supervisor.

### 1.2 Conventions

- **FR-n:** functional requirement. **NFR-n:** non-functional requirement. **AT-n:** acceptance test.
- **BR-n, BO-n, C-n:** items from the BRD.
- "Shall" means mandatory. Each requirement traces back to at least one BRD item (Section 6).
- All requirements in this document are mandatory. BR-7 (human review of low-confidence results) is treated as Must; the BRD will be updated to match.

### 1.3 Decisions taken for this version

| ID | Decision | Reason |
|---|---|---|
| DEC-1 | Document type and department are predicted by **two separate models**, not one model with two outputs. The baselines follow the same rule: two classifiers on shared TF-IDF features. | Simpler to train, evaluate, and compare. Cost: the service loads two models. |
| DEC-2 | The advanced models are a **Transformer encoder built from scratch** (DEC-15) and **DistilBERT**. LSTM is not built. | Changed in v1.2 (was: DistilBERT only). A from-scratch Transformer and a pretrained one isolate the effect of pre-training (DEC-15). |
| DEC-3 | The cloud API is protected by an **API key**. | Without it, anyone with the address could use the service and spend the cloud credits. An API key is basic protection, not full user authentication; this is a stated limitation. |
| DEC-4 | The warm response-time target is **3 seconds** on the cloud. | Starting value; reviewed after the first deployment measurement. |
| DEC-5 | The starting confidence threshold is **0.5**, stored in `config.yaml`. The final value comes from the threshold analysis (FR-11). **Result (v1.4):** see DEC-21. | The threshold is a business decision (BRD 7.4) and needs data before it is fixed. With about ten departments, the top confidence is often below 0.5 even when correct, and model confidence may not be calibrated; the analysis will check both. |
| DEC-6 | Experiments are tracked in a **local MLflow** during development. At the end, all runs and registered models are exported to **MLflow on SageMaker** with the mlflow-export-import tool. **Status (v1.4):** every run is in the local MLflow (DistilBERT runs in `mlflow_colab.db`, trained on Colab); the export to SageMaker was not done (Future Work). | Keeps development free of cloud cost while ending with one complete record on AWS. |
| DEC-7 | A missing subject is stored as an empty string. Experiments compare plain concatenation with two segments plus subject dropout (p = 0, 0.15, 0.3); slice analysis includes body length × subject present/missing. | 16% of English tickets have no subject; the model must work without it. |
| DEC-8 | Document type: train without class weights and with `class_weight="balanced"`; compare validation macro F1 and calibration. No oversampling. **Result:** balanced weights for both targets (best macro F1 for the type, and the small departments are found more often). | Imbalance ratio 3.9 (EDA section 4). |
| DEC-9 | Department: the same experiment as DEC-8. Oversampling of small departments (train only) is tried only if they come out very weak. **Result:** tried once (train 11,448 → 33,140 rows); General Inquiry F1 0.068 → 0.038 and Human Resources 0.194 → 0.176, so it is **not used**; the run stays in MLflow. | Imbalance ratio 20.1 (EDA section 5). |
| DEC-10 | Split 70% / 15% / 15% (train / validation / test). | With 10% test, the smallest departments would have about 24–35 test tickets (EDA section 5). |
| DEC-11 | `min_text_chars` stays 10 as a guard; the number of removed rows is logged. | It removes 0 tickets today; the shortest text has 18 characters (EDA section 7). |
| DEC-12 | `max_length` stays 256 tokens, the same for training and inference. | The longest ticket has 234 DistilBERT tokens: 0% truncated (EDA section 7). |
| DEC-13 | De-duplication compares normalized text (lowercase, no punctuation). The split is a **group split** by paraphrase family: families are built with TF-IDF cosine similarity ≥ 0.5 to the nearest neighbours (DEC-14) and Union-Find; each family goes whole to one split. | The data contains paraphrase families; a random split would leave a train sister for 59% of validation/test tickets, against 1.5% with the group split (EDA section 8, `preprocess.py`). |
| DEC-14 | Each ticket is linked to its **3** nearest neighbours when building families. | With 1 neighbour, 4.95% of validation/test tickets kept a train sister (max similarity 0.94); with 3, 1.45% (max 0.61). |
| DEC-15 | Three-level model comparison: **classical** (TF-IDF + Logistic Regression / Linear SVM) → **Transformer encoder built from scratch** (own BPE tokenizer, embeddings, sinusoidal positional encoding, hand-written multi-head self-attention, mean pooling; no pretrained weights) → **pretrained Transformer** (DistilBERT). | The from-scratch and pretrained models share the same architecture family, so the comparison measures what pre-training adds on a small dataset. The project description names "LSTM or pretrained Transformers"; a from-scratch Transformer covers the deep-learning-from-scratch side. |
| DEC-16 | Selected baselines: type = TF-IDF + Logistic Regression, balanced, C = 10; department = TF-IDF + Logistic Regression, balanced, **C = 1** (not C = 10, which has a 0.01 higher validation macro F1). Stored in `config.yaml` (`baseline.selected`). Official test: type macro F1 0.804, ECE 0.059; department macro F1 0.305, top-3 0.690, ECE 0.062. These are the floor for BR-5. | At confidence ≥ 0.5, C = 10 routes 36% of validation tickets automatically with 53% accuracy (ECE 0.110); C = 1 routes 8% with 91% accuracy (ECE 0.056). The needs_review rule (BR-7) needs honest confidence (`reports/Baseline_Report.md`). |
| DEC-17 | The raw file and the splits are stored in the private S3 bucket `nha-5-168-document-routing` (region eu-north-1): `data/raw/` and `data/processed/v1/`. A stored version is never overwritten; a new split goes to a new prefix (`v2`). Files carry their SHA-256 and are checked on download (`src/s3_data.py`). AWS keys are kept only in `.env`. | Every model is compared on the same test set (BR-5); the team gets identical data without re-running the pipeline; the data licence (CC BY-NC 4.0) forbids public sharing (NFR-5). |
| DEC-18 | Serving container `sagemaker-scikit-learn:1.9-0-cpu-py3`, with `code/requirements.txt` pinning scikit-learn 1.9.1. The serving code is installed into `/tmp` (`PIP_TARGET=/tmp`, `PIP_NO_DEPS=1`, `PYTHONPATH=/tmp`); one worker, no pip build isolation, 3,072 MB (model revision r3). | A model saved with scikit-learn 1.9.1 failed to load under 1.7.2. The serverless container runs as a non-root user that cannot write to `/opt/venv` (CloudWatch). The cold start fell from 34.9 s to 22.7 s through the whole chain, below the 29 s of API Gateway. |
| DEC-19 | Lambda reads the endpoint with a 24 s timeout and no retries; on a timeout it answers **503** with `Retry-After: 10`. Usage plan: 5 requests/s, burst 10, 1,000 per day. | A clear "retry in 10 s" instead of an API Gateway 504 during a cold start; the endpoint keeps waking up in the background. The usage plan protects the free-plan credit (NFR-4). |
| DEC-20 | The two Transformers are calibrated with **temperature scaling**: one number T fitted on validation by minimizing the loss, saved with the model and used at inference. | Early stopping on macro F1 picked over-confident epochs (scratch department ECE 0.347). T changes no prediction (F1 unchanged) and brought ECE to 0.011–0.044 on validation. |
| DEC-21 | Threshold (closes OP-2): the report shows the full trade-off (review share against auto-routing accuracy) for the three models, and **t = 0.5 is kept** as the working value. Models are compared at equal review share, not at equal t. | There is no real review capacity or accuracy target to optimize for. The same t means different things for models with different confidence distributions (`reports/threshold_analysis_*.csv`). |
| DEC-22 | **The baseline stays deployed**; DistilBERT is reported as the best-quality model but not deployed. | Test macro F1 is tied within noise (0.804 / 0.305 vs 0.809 / 0.292). DistilBERT gains +5.7 points of department top-3 and halves the ECE, but needs 255 MB per target, a PyTorch container and a cold start likely above 29 s (`reports/Final_Report.md` §8). |
| DEC-23 | The test set is scored **once** per model, after every choice was made on validation; `--evaluate-test` writes `TEST_DONE.json` and refuses a second run. The DistilBERT Colab notebook refuses to run if `test.parquet` is present. | The test result must not be tuned on the test set (the baseline's test history is disclosed in the Baseline Report §11). |
| DEC-24 | Demo client (closes OP-5): a **Streamlit** page (`app/streamlit_app.py`) that calls `predict()` locally or the public API, and compares the three models locally. A **Docker** image (`docker compose up`) runs FastAPI and Streamlit with the baseline; the model files are mounted, not copied, and only `API_URL` and `API_KEY` are passed in. | A visual demo for the evaluators; the page holds no model logic, so it shows exactly what was evaluated and deployed. Docker shows the same answer as the laptop and AWS (NFR-7). |

## 2. System Context

### 2.1 Context diagram

```
                     +--------------------------------------------+
  Hugging Face  ---> |                                            | <--- Client application
  (dataset)          |   AI Document Classification & Routing     | ---> type, top-3 departments,
                     |   System                                   |      review flag
  Project team  ---> |                                            |
  (train, deploy)    |   S3 | SageMaker | Lambda | API Gateway    | ---> CloudWatch (logs)
                     +--------------------------------------------+
```

### 2.2 Components

| Component | Role | Where it runs |
|---|---|---|
| Configuration (`config.yaml`) | Holds all paths, model settings, random seed, and threshold. | Repository |
| Data source | Public support-ticket dataset (external system). | Hugging Face |
| Storage | Holds the raw data, the data splits (`data/processed/v1`, never overwritten) and the trained models used by the cloud (DEC-17). | Amazon S3, private bucket, eu-north-1 |
| Data pipeline | Loads, filters, cleans, de-duplicates, and splits the data. | Laptop |
| Baseline training | TF-IDF with Logistic Regression and Linear SVM. | Laptop |
| From-scratch Transformer training | Own BPE tokenizer, token embeddings, sinusoidal positional encoding, hand-written multi-head self-attention, encoder blocks, mean pooling and a classification head, in PyTorch (DEC-15). | Laptop (CPU) |
| Transformer training | DistilBERT fine-tuning (`src/train_transformer.py`, `notebooks/03_distilbert_colab.ipynb`). | Free Colab T4 GPU; the selected models are kept on Google Drive and on the laptop (not deployed, DEC-22). |
| Experiment tracker | Records every run (DEC-6). | MLflow, local, then exported to SageMaker |
| Model versions | The selected models, versioned by folder and by S3 prefix (`models/baseline-v2/`) with a SHA-256 manifest; a published version is never overwritten. | Laptop and Amazon S3 (MLflow Model Registry: Future Work) |
| Inference function | `predict()`: text in, type and departments out. | Laptop and inside the SageMaker endpoint container |
| Local API | FastAPI service for testing at no cloud cost. | Laptop, or Docker (`docker compose up`) |
| Demo interface | Streamlit page: one ticket through the local `predict()` or the public API, and a three-model comparison (DEC-24). | Laptop, or Docker |
| Cloud API | API Gateway receives the request and checks the API key; Lambda validates the input and forwards it to the endpoint. Lambda does not run the model. | AWS |
| Model endpoint | Runs `predict()` with the deployed models. | SageMaker Serverless |
| Monitoring | Request logs and metrics. | CloudWatch (cloud), log file (local) |

### 2.3 Actors

| Actor | Interaction |
|---|---|
| Client application | Sends a document and receives the recommendation through the API. In the demo, this role is played by the demo client (OP-5). |
| Intake employee | Reads the recommendation and confirms or corrects it. Main beneficiary of the review flag, but works outside this system. |
| Supervisor / evaluator | Tests the service during the demo, using an API key given by the team. |
| ML developer (project team) | Prepares data, trains, evaluates, and registers models. |
| Deployment engineer (project team) | Deploys and monitors the service on AWS. |

## 3. Functional Requirements

### 3.1 Data

| ID | Requirement | Traces to |
|---|---|---|
| FR-1 | The system shall load the dataset from a path defined in `config.yaml`, which may be a local path or an S3 path. | BR-6, C-4 |
| FR-2 | The system shall keep English records only, join `subject` and `body` into one `text` field, and drop the `answer` field. | BR-1, BR-2 |
| FR-3 | The system shall clean the text, remove duplicate texts (compared after normalization) before splitting, and split the data 70% / 15% / 15% (train / validation / test) with a group split by paraphrase family, keeping the department shares in every split, with a fixed random seed (DEC-10, DEC-13). | BR-5, BR-6 |
| FR-4 | The system shall save the three splits and record their row counts and a checksum, so that every model is trained and tested on identical data. | BR-5, BR-6 |

### 3.2 Training

| ID | Requirement | Traces to |
|---|---|---|
| FR-5 | The system shall train TF-IDF + Logistic Regression and TF-IDF + Linear SVM for each target (document type and department). | BR-5 |
| FR-6A | The system shall train a Transformer encoder built from scratch (own BPE tokenizer trained on the training split only, no pretrained weights) for each target (DEC-15). | BR-5 |
| FR-6 | The system shall fine-tune DistilBERT for each target. | BR-5 |
| FR-7 | All settings (model names, hyperparameters, paths, random seed, threshold) shall be read from `config.yaml` and not written in the code. | BR-6 |

### 3.3 Evaluation and Tracking

| ID | Requirement | Traces to |
|---|---|---|
| FR-8 | The system shall compute, on the test set, accuracy, macro F1, top-3 accuracy, per-class precision, recall and F1, and a confusion matrix, and shall compare them with the majority-class, most-frequent top-3 and stratified random baselines. | BR-5 |
| FR-9 | Every training run shall be logged to MLflow with its parameters, metrics, data checksum, and trained model. | BR-6 |
| FR-10 | The selected model for each target shall be registered in the MLflow Model Registry with a version number. | BR-5, BR-6 |
| FR-11 | The system shall report, on the validation set, the accuracy of auto-routed documents and the share of documents auto-routed, for a range of thresholds. | BR-7 |

### 3.4 Inference

| ID | Requirement | Traces to |
|---|---|---|
| FR-12 | A function `predict(subject, body)` shall return the document type with its confidence, the three most likely departments with their confidences in descending order, a review flag, and the model version. | BR-1, BR-2, BR-7 |
| FR-13 | The review flag shall be true when the confidence of the first department is below the threshold set in `config.yaml`. | BR-7 |
| FR-14 | Empty or non-text input shall return a clear error message. Text longer than the model's input limit shall be truncated, not rejected. | BR-1 |

### 3.5 Service

| ID | Requirement | Traces to |
|---|---|---|
| FR-15 | A local FastAPI service shall expose `POST /predict` and `GET /health`, and shall call the same `predict()` function. | BR-4 |
| FR-16 | The cloud service shall expose `POST /predict` through API Gateway, Lambda, and a SageMaker Serverless endpoint, using the same request and response format as the local service. | BR-4, C-4 |
| FR-17 | Every request shall be logged with its time, latency, predicted department, confidence, and review flag: to CloudWatch in the cloud and to a log file locally. The document text shall not be logged. | BR-3, BR-7 |
| FR-18 | The cloud service shall reject requests without a valid API key. | BR-4 |

## 4. Interface Specification

### 4.1 Request

`POST /predict`, content type `application/json`.

```json
{
  "subject": "Charged twice for my subscription",
  "body": "Hello, I noticed two payments on my card this month..."
}
```

| Field | Type | Required | Rule |
|---|---|---|---|
| subject | string | No | May be empty. |
| body | string | Yes | Must contain at least one non-space character. |

### 4.2 Response

```json
{
  "type": { "label": "Problem", "confidence": 0.81 },
  "departments": [
    { "name": "Billing and Payments", "confidence": 0.72 },
    { "name": "Customer Service", "confidence": 0.15 },
    { "name": "General Inquiry", "confidence": 0.06 }
  ],
  "needs_review": false,
  "model_version": "3"
}
```

Values above are illustrative.

### 4.3 Status codes

| Code | Meaning |
|---|---|
| 200 | Prediction returned. |
| 400 | Invalid input, for example an empty body. |
| 403 | Missing or invalid API key (cloud only). |
| 429 | Too many requests: above the usage plan (cloud only, DEC-19). |
| 500 | Internal error while running the model. |
| 503 | The endpoint is waking up (cold start); the response carries `Retry-After` (cloud only, DEC-19). |

## 5. Non-functional Requirements

| ID | Category | Requirement | Measure |
|---|---|---|---|
| NFR-1 | Performance | Warm requests shall be answered quickly. Cold-start time shall be measured and reported separately. | p95 of warm requests ≤ 3 s on the cloud and ≤ 1 s locally. |
| NFR-2 | Model quality | Models shall beat the reference baselines. | Macro F1 above the majority-class baseline; top-3 accuracy above the most-frequent top-3 baseline. |
| NFR-3 | Reproducibility | Rerunning training from the repository shall reproduce the recorded results. | Identical metrics for the baselines; difference ≤ 1 percentage point for DistilBERT and the from-scratch Transformer. |
| NFR-4 | Cost | The solution shall stay inside the free cloud credits. | Budget alert at USD 10; endpoint deleted after the demo. |
| NFR-5 | Security | No secrets in the repository; least-privilege IAM roles; HTTPS only; request throttling on API Gateway. | Repository check and AWS settings review. |
| NFR-6 | Privacy | Document text shall not be stored in logs. | Inspection of CloudWatch logs. |
| NFR-7 | Portability | The same `predict()` shall run locally, in FastAPI, and on SageMaker. Switching between local and S3 storage shall need only a configuration change. | The same request gives the same response in both environments. |
| NFR-8 | Resources | Baselines shall train on the development laptop (16 GB RAM, CPU only). The from-scratch Transformer shall train on the laptop CPU. DistilBERT shall train within one free Colab session. | Training time recorded in MLflow. |
| NFR-9 | Maintainability | Code shall be organized in `src/` modules, follow PEP 8, and be runnable from the README instructions by either team member. | Code review on every pull request. |
| NFR-10 | Testability | Unit tests shall cover preprocessing, `predict()`, and input validation. | All tests pass before every merge to `main`. |
| NFR-11 | Availability | The service shall be available during the demonstration. No uptime guarantee is given beyond it. | Successful live demo. |
| NFR-12 | Compliance | The dataset shall be credited (CC BY-NC 4.0), not redistributed, and used for education only. | Dataset section in the README. |

## 6. Traceability Matrix

| BRD item | Covered by |
|---|---|
| BR-1 Return document type | FR-2, FR-12, FR-14 |
| BR-2 Top-3 departments with confidence | FR-2, FR-12 |
| BR-3 Fast response | FR-17, NFR-1 |
| BR-4 Available through a web address | FR-15, FR-16, FR-18 |
| BR-5 Compare classical, from-scratch and pretrained models | FR-3 – FR-6A, FR-8, FR-10, NFR-2 |
| BR-6 Experiments recorded and reproducible | FR-1, FR-3, FR-4, FR-7, FR-9, FR-10, NFR-3 |
| BR-7 Flag low confidence for review | FR-11, FR-12, FR-13, FR-17 |
| C-1 Dataset license | NFR-12 |
| C-2 Laptop without GPU | NFR-8 |
| C-3 Cloud budget | NFR-4 |
| C-4 AWS part of the solution | FR-1, FR-16 |

## 7. Acceptance Tests

| ID | Covers | Steps | Pass when |
|---|---|---|---|
| AT-1 | FR-12 | Send a clear billing email. | Billing and Payments is among the three departments. |
| AT-2 | FR-13 | Send a vague text such as "hello, I need help". | `needs_review` is true. |
| AT-3 | FR-14 | Send an empty body. | Status 400 with an error message. |
| AT-4 | FR-14 | Send a body longer than the model limit. | Status 200; the text is truncated. |
| AT-5 | FR-16, NFR-7 | Send the same request locally and to the cloud. | Both responses are identical. |
| AT-6 | FR-17, NFR-6 | Send requests and read the logs. | Logs show department, confidence and latency, and contain no document text. |
| AT-7 | FR-18 | Call the cloud API without a key. | Status 403. |
| AT-8 | FR-3 | Compare train and test texts. | No text appears in both. |
| AT-9 | FR-8, NFR-2 | Run the evaluation. | Report shows all metrics and both reference baselines. |
| AT-10 | NFR-3 | Rerun baseline training from a fresh clone. | Metrics match the recorded MLflow run. |

## 8. Open Points

| ID | Point | When it is closed |
|---|---|---|
| OP-1 | Final department list, and whether overlapping departments are merged. | **Closed (v1.3):** keep the 10 departments as the product; the merged "group of five" (Technical, Product, Customer Service, IT, Returns: 68% of department test errors) is reported as an extra variant (test accuracy 0.794, macro F1 0.416). |
| OP-2 | Final confidence threshold. | **Closed (v1.4):** DEC-21. |
| OP-3 | Final response-time target. | **Partly closed (v1.4):** cold start through the whole chain 22.7 s (< 29 s); warm calls answered in about 1–2 s in the smoke tests; a formal p95 over many warm requests is not yet measured. |
| OP-4 | SageMaker Serverless memory and size limits for two DistilBERT models. | **Closed (v1.4):** DistilBERT is not deployed (DEC-22). |
| OP-5 | Demo client: a command-line call (curl or Postman) or a simple web page. | **Closed (v1.4):** Streamlit page and Docker (DEC-24). |

## 9. Future Work

- Masked-language-model pre-training of the from-scratch Transformer on the tickets, to measure pre-training on in-domain data only (DEC-15).
- Single model with two outputs for type and department (DEC-1).
- Urgency prediction from the `priority` field.
- Arabic support.
- Automatic retraining and data-drift monitoring.
- Deploy DistilBERT after compression (ONNX export, int8 quantization), then measure its cold start (DEC-22).
- Class weights for the DistilBERT department model, to recover the smallest departments.
- A second seed for every neural run (`--seed-check`) to measure seed noise.
- MLflow Model Registry and the export to MLflow on SageMaker (DEC-6).

## 10. Approval and Change Log

| Role | Name | Date | Signature |
|---|---|---|---|
| Team member | Ahmed Mahmoud Mostafa Abdelkarim | | |
| Team member | Abdelrahman Mohamed Ezz | | |
| Supervisor | | | |

| Version | Change |
|---|---|
| 1.0 | First draft, based on BRD v1.2 and decisions DEC-1 to DEC-5. |
| 1.1 | Review of Sections 1 and 2: audience added; all requirements mandatory (BR-7 as Must); DEC-1, DEC-3, DEC-5 clarified; DEC-6 (MLflow) added; context diagram added; components completed (configuration, data source, S3, model registry, endpoint); SageMaker training made optional; `predict()` location corrected; actors expanded; local logging added to FR-17; OP-5 added. |
| 1.2 | DEC-2 changed and DEC-15 added: a Transformer built from scratch is added between the baseline and DistilBERT (component, FR-6A, NFR-3, NFR-8, traceability). EDA decisions DEC-7 to DEC-13 added; FR-3 updated to the 70/15/15 group split; FR-8 adds the stratified random baseline; OP-1 updated; LSTM removed from future work. |
| 1.3 | Baseline phase closed: DEC-8 and DEC-9 results added (balanced weights; oversampling not used); DEC-16 selected baselines and official test results; DEC-17 data storage on S3; Storage component updated; OP-1 closed. |
| 1.4 | All three models trained and scored once on test; cloud service deployed. DEC-5 and DEC-6 updated; DEC-18 to DEC-24 added (serving container and cold start, Lambda 503 and usage plan, temperature scaling, threshold, deployment choice, test-once rule, Streamlit and Docker); components updated (DistilBERT on Colab, model versions, demo interface); status codes 429 and 503; OP-2, OP-4, OP-5 closed, OP-3 partly; future work extended. |
