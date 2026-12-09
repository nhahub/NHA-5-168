# AI Document Classification & Routing System

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![AWS](https://img.shields.io/badge/AWS-SageMaker%20Serverless-orange.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformer%20from%20scratch-red.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-DistilBERT-yellow.svg)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED.svg)

## 1. Project Overview

Organizations receive many customer-support tickets every day: incidents, requests, problems and change requests. Sorting them by hand takes time, and a ticket sent to the wrong team waits longer.

This system reads a ticket (`subject` + `body`) and returns:

- the **document type** (Incident, Request, Problem, Change) with its confidence;
- the **three most likely departments** (out of 10) with their confidences;
- a **`needs_review` flag** when the first department's confidence is below 0.5, so that a person checks the ticket;
- the **model version** that answered.

Three model families are compared on the same data and with the same metrics: a **TF-IDF baseline**, a **Transformer encoder built from scratch** (own BPE tokenizer, hand-written attention) and a fine-tuned **DistilBERT**. The baseline is deployed on AWS behind an API key.

## 2. System Architecture

```mermaid
flowchart TB
    subgraph ML["1. Machine learning pipeline"]
        A["Customer-support tickets<br/>16,337 English"]
        B["Preprocessing<br/>cleaning, de-duplication,<br/>paraphrase families, group split"]
        D["Baseline<br/>TF-IDF + Logistic Regression"]
        E["Transformer from scratch<br/>BPE + hand-written attention"]
        F["DistilBERT<br/>fine-tuned on Colab"]
        G["Evaluation<br/>macro F1, top-3, ECE,<br/>calibration, threshold"]
        H["MLflow"]
        A --> B --> D & E & F --> G --> H
    end

    subgraph AWS["2. AWS (eu-north-1)"]
        I["Amazon S3<br/>data + model versions"]
        J["SageMaker Serverless<br/>endpoint (baseline)"]
        I --> J
    end

    subgraph INF["3. Inference"]
        K["Client / Streamlit"]
        L["API Gateway<br/>API key, usage plan"]
        M["Lambda<br/>input checks, 400 / 503"]
        K --> L --> M --> J
    end

    G -->|baseline selected| I
    T["CloudWatch logs<br/>no ticket text"]
    M -.-> T
    J -.-> T
```

## 3. Main Features

- **Document type and top-3 departments** with calibrated confidences.
- **Human review flag** (`needs_review`) for low-confidence tickets.
- **Same `predict()` everywhere:** laptop, FastAPI, Docker and the SageMaker endpoint give identical answers.
- **Public API on AWS:** API Gateway with API key and throttling → Lambda → SageMaker Serverless; cold start 22.7 s, clear 503 + `Retry-After` while the endpoint wakes up.
- **Demo interface** (Streamlit): local or AWS prediction, and the three models side by side.
- **Honest evaluation:** group split against paraphrase leakage, test set scored once per model, calibration and threshold analysis.

## 4. Technology Stack

| Component | Technologies |
|---|---|
| Data processing | pandas, NumPy, PyArrow |
| Baseline | scikit-learn: TF-IDF, Logistic Regression, Linear SVM |
| Transformer from scratch | PyTorch (own BPE tokenizer, multi-head self-attention, Pre-LN encoder) |
| Pretrained Transformer | Hugging Face Transformers, DistilBERT (Google Colab T4) |
| Experiment tracking | MLflow |
| Local API and demo | FastAPI, Streamlit, Docker Compose |
| Cloud | Amazon S3, SageMaker Serverless, Lambda, API Gateway, IAM, CloudWatch (boto3) |
| Tests | pytest (116 tests) |

## 5. Repository Structure

```text
NHA-5-168/
├── config.yaml                 every setting (paths, hyperparameters, threshold, AWS names)
├── requirements.txt            development (requirements-docker.txt: Docker image only)
├── Dockerfile, docker-compose.yml
├── app/streamlit_app.py        demo interface
├── src/
│   ├── preprocess.py           cleaning, paraphrase families (Union-Find), group split
│   ├── evaluate.py             metrics shared by every model (macro F1, top-3, ECE, ...)
│   ├── train_baseline.py       TF-IDF baselines
│   ├── bpe_tokenizer.py        BPE tokenizer from scratch
│   ├── scratch_transformer.py  Transformer encoder from scratch
│   ├── train_scratch.py        training, calibration, test (from-scratch model)
│   ├── train_transformer.py    DistilBERT fine-tuning
│   ├── threshold_analysis.py   needs_review trade-off
│   ├── predict.py              predict() + the three predictors
│   ├── validation.py           input rules (shared with Lambda)
│   ├── api.py                  local FastAPI service
│   └── s3_data.py              data upload/download with SHA-256 checks
├── aws/                        packaging, endpoint, Lambda + API Gateway, IAM policies, logs
├── notebooks/                  01 EDA · 02 baseline · 03 DistilBERT on Colab
├── reports/                    EDA, Baseline and Final reports (+ figures)
├── docs/                       BRD, SRS, pipeline
└── tests/
```

Data, models, MLflow files and `.env` are not in the repository (`.gitignore`).

## 6. Dataset

[Customer Support Tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) by Tobias Bück (synthetic), licence **CC BY-NC 4.0**: education only, not redistributed. We use the 16,337 English tickets after de-duplication. Download the file `aa_dataset-tickets-multi-lang-5-2-50-version.csv` into `data/raw/`.

The tickets come in **paraphrase families** (the same ticket written two or three times). A random split would leave a "sister" of 59.4% of the test tickets in training; the group split by family brings this to **1.47%**.

## 7. Results (test set, 2,436 tickets, each model scored once)

| Model | Type macro F1 | Dept. macro F1 | Dept. accuracy | Dept. top-3 | Dept. ECE |
|---|---|---|---|---|---|
| **Baseline** (deployed) | 0.804 | **0.305** | 0.358 | 0.690 | 0.062 |
| Transformer from scratch | 0.793 | 0.270 | 0.344 | 0.673 | 0.063 |
| DistilBERT | **0.809** | 0.292 | **0.408** | **0.747** | **0.033** |
| Random / 3 most frequent | 0.250 | 0.100 | 0.171 | 0.630 | |

On macro F1 the three models are tied within noise. DistilBERT is better on accuracy, top-3 and calibration. Department macro F1 stops near 0.30 for all three: five departments use almost the same words. Full analysis: [`reports/Final_Report.md`](reports/Final_Report.md).

## 8. Running the Project Locally

### 8.1 Install

```bash
git clone https://github.com/nhahub/NHA-5-168.git
cd NHA-5-168
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
pytest tests/ -q
```

### 8.2 Data and training

```bash
python src/preprocess.py                       # splits into data/processed/
python src/train_baseline.py                   # baselines (seconds)
python src/bpe_tokenizer.py                    # tokenizer for the scratch model
python src/train_scratch.py                    # 4 runs on CPU (~1–2 h)
python src/train_scratch.py --calibrate        # temperature scaling
python src/threshold_analysis.py               # needs_review trade-off (validation)
```

DistilBERT trains on Colab: open `notebooks/03_distilbert_colab.ipynb` (T4 GPU) and copy the selected models into `models/distilbert/`. Each `--evaluate-test` runs once only.

### 8.3 Local API and demo

```bash
python src/api.py                              # FastAPI: http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py             # demo:    http://localhost:8501
```

### 8.4 Docker

```bash
docker compose up --build
```

API on http://localhost:8000/docs and demo on http://localhost:8501. The image holds the baseline only (no PyTorch); the model files are mounted from `models/baseline`, and only `API_URL` and `API_KEY` are passed in from `.env`.

## 9. AWS Deployment

AWS keys go in `.env` only (never in git). Region `eu-north-1`; every resource is named `nha-5-168-*` and the IAM policies in `aws/iam/` allow only those.

```bash
python aws/package_model.py        # reproducible model.tar.gz → s3://…/models/<version>/
python aws/deploy_endpoint.py      # SageMaker Serverless endpoint + smoke test (= local predict())
python aws/deploy_api.py           # Lambda + API Gateway + API key + usage plan + smoke test
python aws/endpoint_logs.py        # read the endpoint's CloudWatch logs
```

The API URL and key are written to `.env` (`API_URL`, `API_KEY`). Smoke test on AWS: 403 without key, 400 for an empty body, 200 identical to `predict()` on the laptop. After the demo: `python aws/deploy_api.py --delete` and `python aws/deploy_endpoint.py --delete`.

## 10. Documentation

- [`docs/SRS.md`](docs/SRS.md): requirements and every decision (DEC-1 to DEC-24)
- [`reports/EDA_Report.md`](reports/EDA_Report.md) · [`reports/Baseline_Report.md`](reports/Baseline_Report.md) · [`reports/Final_Report.md`](reports/Final_Report.md)

## 11. Team Members

This project was developed as part of the **Digital Egypt Pioneers Initiative (DEPI)**, AWS Machine Learning track.

- **Ahmed Mahmoud Mostafa Abdelkarim**
- **Abdelrahman Mohamed Ezz**
