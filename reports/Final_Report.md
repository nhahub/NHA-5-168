# Final Report: Model Comparison, Confidence and Cloud Deployment

| | |
|---|---|
| **Project** | AI Document Classification & Routing System (DEPI, AWS Machine Learning track) |
| **Team** | Abdelrahman Mohamed Ezz, Ahmed Mahmoud Mostafa Abdelkarim |
| **Code** | `src/train_baseline.py`, `src/train_scratch.py` (+ `bpe_tokenizer.py`, `scratch_transformer.py`), `src/train_transformer.py` (DistilBERT, `notebooks/03_distilbert_colab.ipynb`), `src/threshold_analysis.py`, `src/evaluate.py`, `aws/` |
| **Data** | `data/processed/v1` (S3 and local, checked by SHA-256): train 11,448 · validation 2,453 · test 2,436 tickets |
| **Tracking** | MLflow (`mlflow.db` on the laptop; DistilBERT runs in `mlflow_colab.db`), every run with the split checksums |
| **Date** | 7 December 2026 |

---

## 1. Summary

- Three model families were trained for the two targets (document type, 4 classes; department, 10 classes), on the **same splits**, with the **same grid** (class weights none / balanced), the **same metrics** (`evaluate.py`) and the **same selection rule** (best validation macro F1, ties: lowest ECE):
  1. **Baseline**: TF-IDF + Logistic Regression (Baseline Report, 2 December).
  2. **Transformer built from scratch** (DEC-15): own BPE tokenizer (7,575 tokens), hand-written multi-head attention, 2 Pre-LN encoder blocks, 1.24 M parameters, trained on the laptop CPU.
  3. **DistilBERT**, fine-tuned on a free Colab T4 GPU (66 M parameters).
- **Official test results** (each model scored once):

| Model | Type macro F1 | Dept. macro F1 | Dept. accuracy | Dept. top-3 | Dept. ECE |
|---|---|---|---|---|---|
| Baseline | 0.804 | **0.305** | 0.358 | 0.690 | 0.062 |
| Scratch Transformer | 0.793 | 0.270 | 0.344 | 0.673 | 0.063 |
| **DistilBERT** | **0.809** | 0.292 | **0.408** | **0.747** | **0.033** |
| *Reference: random / 3 most frequent* | *0.250* | *0.100* | *0.171* | *0.630* | |

- **On macro F1 the three models are tied** within noise. The department ranking even flips between validation (DistilBERT first) and test (baseline first).
- **DistilBERT is clearly better where the business feels it**: +5 points accuracy, **+5.7 points top-3** (the list the agent sees), half the calibration error, and the most accurate automatic routing at any review budget (Section 6).
- **Department has a ceiling near 0.30–0.32 macro F1 for all three families.** Three very different models stop at the same level: the limit is in the text, not in the model.
- **Deployment decision: the baseline stays on AWS.** DistilBERT is the best-quality model but costs a 255 MB PyTorch image and a cold start that would likely pass API Gateway's 29 s limit, for +5.7 points of top-3 (Section 8).
- **The cloud service works end to end**: API Gateway (API key, throttling) → Lambda → SageMaker Serverless. The answer is identical to `predict()` on the laptop; a cold start through the whole chain takes **22.7 s** (Section 9).

---

## 2. Setup common to all models

| Item | Value |
|---|---|
| Input | `text` = subject + ". " + body (DEC-7), the same column for every model |
| Grid | class weights {none, balanced} × 2 targets = 4 runs per family (the baseline also tried C and the Linear SVM) |
| Selection | best validation macro F1, ties: lowest ECE (baseline: a recorded decision for department C = 1, DEC-16) |
| Calibration | **temperature scaling** for the two Transformers: one number T fitted on validation by minimizing the loss; it changes the confidence, never the predicted class (F1 unchanged) |
| Test set | scored **once** per model, after every choice was made; the scripts write `TEST_DONE.json` and refuse a second run |
| Seed | 42 everywhere; the scratch model reproduced identical epoch-1 numbers after a restart (NFR-3) |

---

## 3. Transformer built from scratch (FR-6A, DEC-15)

**Tokenizer** (`src/bpe_tokenizer.py`): byte-pair encoding learned on the training split only. Lowercase, a "▁" marker for spaces, and the four masking tokens (`<name>`, `<email>`, …) are never split. 7,575 tokens, 7,507 merges, trained in 5 s. Tickets are 67 tokens on average (p95 108, longest 202), so nothing is truncated at 256. Unknown-token rate: 0 on train, 2.4·10⁻⁵ on validation.

**Model** (`src/scratch_transformer.py`): token embedding × √d + sinusoidal positions → 2 Pre-LN encoder blocks (d = 128, 4 heads, feed-forward 256, GELU, dropout 0.1) → final LayerNorm → **mean pooling over real tokens** → linear layer. The attention is written by hand and is checked against `torch.nn.MultiheadAttention` with the same weights (identical output). The tests also check that padding never changes the output, that the first loss is ≈ ln(classes), and that one batch can be over-fitted.

**Training** (`src/train_scratch.py`): AdamW (lr 5·10⁻⁴, weight decay on weight matrices only), 1 epoch linear warm-up then linear decay, gradient clipping 1.0, batch 32, early stopping on validation macro F1 (patience 3, at most 30 epochs). About 100 s per epoch on the laptop CPU.

| Validation | Type: none | Type: balanced ✔ | Dept: none ✔ | Dept: balanced |
|---|---|---|---|---|
| Macro F1 | 0.807 | **0.815** | **0.290** | 0.284 |
| Best epoch / epochs run | 4 / 7 | 4 / 7 | 5 / 8 | 5 / 8 |
| ECE before → after temperature | | 0.068 → **0.011** (T = 1.66) | 0.347 → **0.044** (T = 2.71) | |

**What the curves show** (figure below). The validation loss is lowest at **epoch 2** in every run, but F1 keeps rising a little until epoch 4–5. After epoch 2 the model fixes a few more answers (F1 up) while it becomes over-confident in the mistakes it still makes (loss and ECE up). Early stopping on F1 therefore picks an over-confident epoch; for department the ECE reached 0.35. Temperature scaling repairs this without retraining, and without changing any prediction.

![Training curves](figures/transformer_training_curves.png)

**Class weights.** For type, "none" pushed uncertain Problem tickets to Incident (Problem recall 0.37); balanced weights fixed most of it (0.807 → 0.815). For department, balanced weights did not help (0.290 vs 0.284).

---

## 4. DistilBERT (FR-6)

`distilbert-base-uncased`, fine-tuned with the same loop design: AdamW lr 2·10⁻⁵, 10% warm-up then linear decay, batch 16, mixed precision, max 3 epochs, early stopping patience 1. It ran on **Google Colab's free T4 GPU** (61 s per epoch, 4 runs in about 13 minutes). The notebook only clones the repository and runs `src/train_transformer.py`; the test file was never uploaded to Colab.

| Validation | Type: none | Type: balanced ✔ | Dept: none ✔ | Dept: balanced |
|---|---|---|---|---|
| Macro F1 | 0.828 | **0.833** | **0.322** | 0.293 |
| Best epoch / epochs run | 3 / 3 | 2 / 3 | 3 / 3 | 1 / 2 |
| ECE before → after temperature | | 0.045 → **0.037** (T = 1.17) | 0.095 → **0.040** (T = 1.27) | |

- The pretrained model needs **much less calibration** (T ≈ 1.2) than the scratch model (T = 1.7–2.7): knowing the language beforehand makes it less over-confident.
- For department/none the best epoch is the last allowed one (F1 0.256 → 0.308 → 0.322), so a longer run might add a little. The validation loss was already rising after epoch 2, so the expected gain is small.

---

## 5. Validation comparison (where every choice was made)

| Validation | Baseline | Scratch | DistilBERT |
|---|---|---|---|
| Type macro F1 | 0.823 | 0.815 | **0.833** |
| Department macro F1 | 0.310 | 0.290 | **0.322** |
| Type ECE (calibrated) | 0.037 | **0.011** | 0.037 |
| Department ECE (calibrated) | 0.056 | 0.044 | **0.040** |

A bootstrap of the validation set (2,000 resamples) gives a standard error of about **0.007 for type macro F1**. The gaps between models (0.008–0.018) are therefore 1–2 standard errors: suggestive, not decisive.

---

## 6. needs_review threshold (FR-11, DEC-5, BR-7)

`needs_review` is true when the confidence of the first department is below t. Using the calibrated probabilities on validation (`reports/threshold_analysis_*.csv`):

| Department, t = 0.5 | Sent to a person | Accuracy of the automatic routes | Mistakes that pass unchecked |
|---|---|---|---|
| Baseline | 92% | 91% | 0.7% of all tickets |
| Scratch | 85% | 65% | 5.2% |
| DistilBERT | 74% | 63% | 9.6% |

**These rows must not be compared directly**: the same t means different things for models with different confidence distributions. The fair comparison is **at the same review budget**:

| If the team reviews about… | Baseline | Scratch | **DistilBERT** |
|---|---|---|---|
| 50% of the tickets | 45% | 46% | **52%** |
| 88% of the tickets | 74% | 77% | **82%** |

![Threshold trade-off, department](figures/threshold_department.png)

**Decision (7 December):** there is no real client to set a review capacity or an accuracy target, so the report shows the full trade-off and **t = 0.5 stays the working value**. For document type almost nothing goes to review (about 1%). For department, routing 80% of the automatic tickets correctly means reviewing about 88% of all tickets, even with the best model. The honest product is an **assistant that suggests the three most likely departments** (top-3 ≈ 0.75), not a replacement for the person who routes.

---

## 7. Test results

![Final comparison on the test set](figures/final_test_comparison.png)

### 7.1 Validation vs test

| Macro F1 | Baseline | Scratch | DistilBERT |
|---|---|---|---|
| Type: validation → test | 0.823 → 0.804 | 0.815 → 0.793 | 0.833 → 0.809 |
| Department: validation → test | 0.310 → **0.305** | 0.290 → 0.270 | 0.322 → **0.292** |

DistilBERT loses 0.03 on department and the baseline only 0.005. DistilBERT was chosen on validation twice (the best epoch, then the best run), and each choice on the same data adds optimism ("winner's curse"). The baseline's department model was chosen by a recorded calibration rule, not by its highest F1. All models remain far above the reference baselines (NFR-2).

### 7.2 Why DistilBERT has the best accuracy but not the best macro F1 (department, test)

| Department (support) | Baseline F1 | Scratch F1 | DistilBERT F1 |
|---|---|---|---|
| Technical Support (704) | 0.416 | 0.434 | **0.524** (recall 0.64) |
| Billing and Payments (237) | 0.717 | 0.674 | **0.720** |
| Service Outages (97) | 0.547 | 0.480 | **0.585** |
| Sales and Pre-Sales (73) | **0.122** | 0.155 | 0.095 |
| Human Resources (49) | **0.200** | 0.112 | 0.073 |
| General Inquiry (33) | 0.034 | **0.082** | 0.000 |

The selected DistilBERT department model uses **no class weights**. It wins on the large departments, which raises accuracy and top-3, and it gives up the smallest ones. Macro F1 weighs every department equally, so the small ones cancel the gain. The baseline uses balanced weights and spreads its errors more evenly.

### 7.3 Answers to the questions left by the Baseline Report

| Question (Baseline Report §12) | Answer |
|---|---|
| Can the new models separate the group of five? | Partly. DistilBERT raises Technical Support (0.42 → 0.52), but Product, Customer Service, IT and Returns stay between 0.10 and 0.33 for every model. |
| Can they lift top-3 well above 0.63 (frequency)? | DistilBERT: **0.747** (+11.7 points over frequency, +5.7 over the baseline). |
| Can they tell Incident from Problem? | No. Problem F1 is 0.49–0.53 for all three models. In ITIL a Problem is the cause behind Incidents, and the tickets use the same words. |
| Do they keep an honest confidence? | Yes, after temperature scaling. DistilBERT has the lowest test ECE for department (0.033). |

---

## 8. Deployment decision

| | Baseline (deployed) | DistilBERT (not deployed) |
|---|---|---|
| Quality | top-3 0.690, ECE 0.062 | top-3 **0.747**, ECE **0.033** |
| Model size | **8 MB**, scikit-learn container | 255 MB per target, needs a PyTorch container |
| Cold start | **22.7 s**, measured | not measured; very likely above 29 s |
| Work before delivery | none: deployed and tested | new packaging, new image, new tests (≈ 1 day) |

**Decision: keep the baseline in production.** The macro F1 difference is not real; the real gain (+5.7 points of top-3) does not justify the risk two days before delivery. This follows the project rule "what was evaluated is what gets deployed": the deployed model is the one with the measured cloud behaviour. **Next step after the course:** deploy DistilBERT after compression (ONNX export and int8 quantization, or a distilled smaller model), then measure its cold start.

---

## 9. Cloud service (FR-16, FR-18, NFR-1)

```
client --HTTPS + x-api-key--> API Gateway (REST, Regional)
                                403 no key / 429 above 5 req/s, burst 10, 1,000 per day
                                |
                                v
                              Lambda nha-5-168-predict (timeout 28 s)
                                400 invalid input / 503 + Retry-After while waking up
                                |
                                v
                              SageMaker Serverless endpoint nha-5-168-endpoint (3,072 MB)
                                model files: S3 bucket, models/baseline-v2/
```

Problems met and fixed (each found from the CloudWatch logs, `aws/endpoint_logs.py`):

| Problem | Cause | Fix |
|---|---|---|
| Endpoint failed at start | The serverless container runs as a non-root user and cannot write to `/opt/venv`, where it installs the serving code | `PIP_TARGET=/tmp`, `PIP_NO_DEPS=1`, `PYTHONPATH=/tmp` (revision r2) |
| Cold start 34.9 s > API Gateway's 29 s | 2 workers loading the models at the same time, pip downloading build tools, little CPU | 1 worker, no build isolation, 3,072 MB (r3): container ready in 18 s instead of 25 s |
| A cold start can still exceed 29 s | API Gateway would answer a vague 504 | Lambda read timeout 24 s → **503 + `Retry-After: 10`**; the next request finds the endpoint warm |

**Smoke test on AWS** (`python aws/deploy_api.py --smoke`): no key → **403**; empty body → **400** (refused by Lambda without waking the endpoint); valid ticket → **200**, identical to `predict()` on the laptop. Cold start through the whole chain: **22.7 s**. A warm call was answered in 1.4 s right after deployment; a formal p95 over many warm requests was not measured (open point).

Security and cost (NFR-4, NFR-5, NFR-6): least-privilege IAM (names `nha-5-168-*`, PassRole limited to two roles), keys only in `.env`, API key plus usage plan, logs without ticket text, serverless scales to zero when idle. After the demo: `python aws/deploy_api.py --delete` and `python aws/deploy_endpoint.py --delete`.

---

## 10. Limits and honest notes

- **One seed per run.** The neural models can move about ±0.01 between seeds; `--seed-check` exists but was not run before delivery.
- **Temperature and threshold were fitted on validation.** Validation ECE after calibration is slightly optimistic; the test ECE (0.033–0.063) is the honest number.
- **DistilBERT budget:** 3 epochs; department/none was still improving at the last epoch.
- **Department ceiling:** about 0.30–0.32 macro F1 for three different families. More capacity will not fix it; better labels or more context (for example the customer's product) might.
- **The test set was scored once** for the scratch model and DistilBERT. The baseline's test history is in the Baseline Report §11.

---

## 11. Record of test-set use

| Date | Model | Runs on test |
|---|---|---|
| 30 Nov – 2 Dec 2026 | Baseline | 3 (2 by mistake with C = 10, disclosed; official run 2 Dec 19:56) |
| 7 Dec 2026 16:25 | Scratch Transformer | 1 |
| 7 Dec 2026 16:28 | DistilBERT | 1 |

The scratch and DistilBERT choices (epochs, class weights, temperature, threshold) were all made on validation before these runs. The test scripts refuse a second run (`TEST_DONE.json`).
