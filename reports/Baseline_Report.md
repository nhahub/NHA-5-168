# Baseline Models Report

| | |
|---|---|
| **Project** | AI Document Classification & Routing System (DEPI, AWS track) |
| **Team** | Abdelrahman Mohamed Ezz, Ahmed Mahmoud Mostafa Abdelkarim |
| **Code** | `src/train_baseline.py`, `src/evaluate.py`; analysis in `notebooks/02_baseline.ipynb` |
| **Data** | `data/processed/` splits (also on S3: `data/processed/v1/`), train 11,448 · validation 2,453 · test 2,436 tickets |
| **Tracking** | Local MLflow (`mlflow.db`), every run logged with the split checksums |
| **Date** | 2 December 2026 |

---

## 1. Summary

- Two classical models were trained for each target: **TF-IDF + Logistic Regression** and **TF-IDF + Linear SVM**, each with and without class weights and with three regularization values (24 runs). All choices were made on the **validation** set; the **test** set was used at the end.
- **Selected models:** document type = Logistic Regression, balanced weights, C = 10. Department = Logistic Regression, balanced weights, **C = 1**, chosen over C = 10 for its more honest confidence (Section 5).
- **Official test results (the floor for BR-5):**

| Target | Macro F1 | Accuracy | Top-3 accuracy | ECE |
|---|---|---|---|---|
| Document type | **0.804** | 0.794 | 1.000 | 0.059 |
| Department | **0.305** | 0.358 | **0.690** | 0.062 |

- Both models clearly beat the reference baselines. The department model is about three times the random macro F1, but its **top-3 accuracy is only 6 points above** always suggesting the three largest departments. This is the weakest point and the first thing the Transformer models must improve.
- Test scores are close to validation scores (department 0.310 → 0.305, type 0.823 → 0.804): no sign of over-fitting to validation, and no sign of leakage.
- **Oversampling** of small departments was tried once and **not used**: it did not help the small departments (Section 6).
- The learning curves flatten. More data of the same kind would add little; the limit is the bag-of-words representation, which is what the next models address.

---

## 2. Setup

| Item | Value |
|---|---|
| Input | `text` = subject + ". " + body (empty subject kept as empty string, DEC-7) |
| Features | TF-IDF, lowercase, word unigrams and bigrams, `min_df` 2, at most 50,000 features, sublinear TF |
| Models | Logistic Regression (`max_iter` 1000); Linear SVM with sigmoid calibration (`CalibratedClassifierCV`, 3 folds grouped by paraphrase family) so that it also outputs probabilities |
| Grid | class weights {none, balanced} × C {0.1, 1, 10}, for each model and each target |
| Metrics | macro F1 (main), accuracy, top-3 accuracy, per-class precision/recall/F1, confusion matrix, ECE with 10 bins (`src/evaluate.py`, checked against scikit-learn) |
| Reference baselines | majority class, most-frequent top-3, stratified random (expected macro F1 = 1 / number of classes), all built from the train shares |
| Settings | all in `config.yaml` (`baseline`, `evaluation`) |

---

## 3. Reference baselines

A score has meaning only next to what a model that does not read the ticket would get.

| | Type (val) | Type (test) | Department (val) | Department (test) |
|---|---|---|---|---|
| Majority accuracy | 0.431 | 0.407 | 0.293 | 0.289 |
| Majority macro F1 | 0.151 | 0.145 | 0.045 | 0.045 |
| Most-frequent top-3 | 0.906 | 0.884 | 0.627 | 0.630 |
| Random macro F1 | 0.25 | 0.25 | 0.10 | 0.10 |

With only four types, guessing the three most common types is already right 88–91% of the time, so **top-3 accuracy is not informative for the type** and is not used to compare type models.

---

## 4. Validation grid

### 4.1 Document type

| Model | Weights | C | Macro F1 | Accuracy | ECE |
|---|---|---|---|---|---|
| Logistic Regression | none | 0.1 | 0.671 | 0.777 | 0.155 |
| Logistic Regression | none | 1 | 0.795 | 0.810 | 0.045 |
| Logistic Regression | none | 10 | 0.815 | 0.813 | 0.048 |
| Logistic Regression | balanced | 0.1 | 0.816 | 0.791 | 0.237 |
| Logistic Regression | balanced | 1 | 0.822 | 0.801 | 0.063 |
| **Logistic Regression** | **balanced** | **10** | **0.823** | 0.808 | **0.037** |
| Linear SVM | none | 0.1 | 0.803 | 0.815 | 0.035 |
| Linear SVM | none | 1 | 0.816 | 0.820 | 0.037 |
| Linear SVM | none | 10 | 0.812 | 0.816 | 0.044 |
| Linear SVM | balanced | 0.1 | 0.802 | 0.812 | 0.030 |
| Linear SVM | balanced | 1 | 0.818 | 0.820 | 0.035 |
| Linear SVM | balanced | 10 | 0.811 | 0.816 | 0.044 |

The best macro F1 also has one of the lowest ECE values, so the choice is clear. Note the run with balanced weights and C = 0.1: its macro F1 (0.816) is close to the best, but its ECE is 0.237. Its decisions are good, but the confidence it reports is far from its real accuracy. Choosing on macro F1 alone would have missed this.

### 4.2 Department

| Model | Weights | C | Macro F1 | Accuracy | Top-3 | ECE |
|---|---|---|---|---|---|---|
| Logistic Regression | none | 0.1 | 0.156 | 0.367 | 0.720 | 0.054 |
| Logistic Regression | none | 1 | 0.263 | 0.396 | 0.753 | 0.020 |
| Logistic Regression | none | 10 | 0.297 | 0.380 | 0.745 | 0.162 |
| Logistic Regression | balanced | 0.1 | 0.270 | 0.318 | 0.627 | 0.155 |
| **Logistic Regression** | **balanced** | **1** | **0.310** | 0.355 | 0.693 | **0.056** |
| Logistic Regression | balanced | 10 | 0.320 | 0.370 | 0.714 | 0.110 |
| Linear SVM | none | 0.1 | 0.289 | 0.404 | 0.763 | 0.035 |
| Linear SVM | none | 1 | 0.279 | 0.402 | 0.757 | 0.048 |
| Linear SVM | none | 10 | 0.253 | 0.395 | 0.748 | 0.052 |
| Linear SVM | balanced | 0.1 | 0.276 | 0.403 | 0.761 | 0.038 |
| Linear SVM | balanced | 1 | 0.273 | 0.402 | 0.756 | 0.048 |
| Linear SVM | balanced | 10 | 0.254 | 0.398 | 0.748 | 0.054 |

**Accuracy and macro F1 disagree.** The unweighted models have the highest accuracy (up to 0.404) but a lower macro F1. Without weights the model leans towards the large departments (Technical Support is 29% of tickets): it gains accuracy and loses the small departments. Balanced weights make an error on a small department cost more, so the model finds more of them, at the price of some errors on large ones. Because every department matters equally to the business, **macro F1 is the main metric** and balanced weights are kept (DEC-8, DEC-9).

---

## 5. Model selection: department C = 1 instead of C = 10

C = 10 has the highest validation macro F1 (0.320), but C = 1 (0.310) was selected. The reason is the **needs_review** rule (BR-7, DEC-5): a ticket is routed automatically only when the model's confidence is at least 0.5. That rule works only if the confidence is honest.

| Validation, confidence ≥ 0.5 | Share routed automatically | Accuracy of those tickets | ECE |
|---|---|---|---|
| C = 10 | 36% | 53% | 0.110 |
| **C = 1** | 8% | **91%** | **0.056** |

With C = 10, more than a third of the tickets would skip human review, and almost half of those would go to the wrong department without anyone noticing. With C = 1, fewer tickets are routed automatically, but they are routed correctly. A loss of 0.01 macro F1 buys confidence that can be trusted. The choice is written in `config.yaml` under `baseline.selected`, and `train_baseline.py` uses it (the selected runs are logged with the note `config baseline.selected`).

The test set confirms the choice (Section 7.3): the C = 1 model routes 8.6% of test tickets automatically with 88.6% accuracy.

---

## 6. Oversampling experiment (DEC-9)

One run repeated tickets of every department in train until each matched the largest (11,448 → 33,140 rows; validation and test untouched), with no class weights and C = 1.

| | Macro F1 | Accuracy | ECE |
|---|---|---|---|
| Balanced weights (selected) | 0.310 | 0.355 | 0.056 |
| Oversampling | 0.312 | 0.371 | 0.026 |

The overall numbers look slightly better, but the goal of oversampling is to help the **small** departments, and it did not: General Inquiry F1 went from 0.068 to 0.038 and Human Resources from 0.194 to 0.176. Repeating the same few tickets teaches the model those exact tickets, not the department. **Oversampling is not used**; the run stays in MLflow (stage `oversampling`) as the record of the decision.

---

## 7. Test results

The test set was scored once, after every choice above was fixed.

### 7.1 Validation vs test

| | Validation | Test | Difference |
|---|---|---|---|
| Type macro F1 | 0.823 | 0.804 | −0.019 |
| Type ECE | 0.037 | 0.059 | +0.022 |
| Department macro F1 | 0.310 | 0.305 | −0.005 |
| Department top-3 | 0.693 | 0.690 | −0.003 |
| Department ECE | 0.056 | 0.062 | +0.006 |

A small drop is expected, because the models were chosen on validation. A large drop would mean over-fitting to validation; a test score clearly above validation would point to leakage. Neither happened.

### 7.2 Per class (test)

**Document type**

| Type | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| Request | 667 | 0.98 | 0.99 | **0.98** |
| Change | 282 | 0.97 | 0.93 | **0.95** |
| Incident | 992 | 0.76 | 0.76 | 0.76 |
| Problem | 495 | 0.52 | 0.53 | **0.53** |

Request and Change are almost solved. Almost all type errors are **Incident ↔ Problem** (236 Incidents predicted as Problem, 232 Problems as Incident): the two describe the same kind of trouble and differ mainly in whether the cause is known.

![Type confusion matrix (test)](figures/baseline_type_test_confusion.png)

**Department**

| Department | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| Billing and Payments | 237 | 0.72 | 0.72 | **0.72** |
| Service Outages and Maintenance | 97 | 0.45 | 0.69 | 0.55 |
| Technical Support | 704 | 0.45 | 0.39 | 0.42 |
| Customer Service | 370 | 0.31 | 0.32 | 0.32 |
| Product Support | 461 | 0.30 | 0.26 | 0.28 |
| IT Support | 295 | 0.23 | 0.27 | 0.25 |
| Human Resources | 49 | 0.26 | 0.16 | 0.20 |
| Returns and Exchanges | 117 | 0.15 | 0.20 | 0.17 |
| Sales and Pre-Sales | 73 | 0.10 | 0.15 | 0.12 |
| General Inquiry | 33 | 0.04 | 0.03 | **0.03** |

The order matches the EDA prediction (EDA report, section 9): departments with their own vocabulary (Billing, Service Outages) are found; the others are not. **68% of all department errors fall inside the group of five** (Technical, Product, Customer Service, IT, Returns), which share almost the same vocabulary.

![Department confusion matrix (test)](figures/baseline_department_test_confusion.png)

### 7.3 Confidence (test)

| Target | Confidence ≥ 0.5: share routed | Accuracy of those tickets |
|---|---|---|
| Type | 98.0% | 79.7% |
| Department | 8.6% | 88.6% |

The department confidence is honest above 0.5 (the reliability bins from 0.6 up are right 88–98% of the time). The type model is slightly over-confident in the 0.5–0.6 bin (55% confidence, 49% accuracy); the final threshold analysis (OP-2, FR-11) will be done on the final model.

![Department reliability diagram (test)](figures/baseline_department_test_reliability.png)

---

## 8. Slices (validation, selected models)

| Slice | Tickets | Type macro F1 | Department macro F1 |
|---|---|---|---|
| Subject present | 2,112 | 0.826 | 0.317 |
| Subject missing | 341 | 0.800 | **0.256** |
| Body < 30 words | 542 | 0.789 | 0.318 |
| Body ≥ 30 words | 1,911 | 0.832 | 0.304 |
| Subject missing and body < 30 words | 36 | 0.857 | 0.233 |

A missing subject costs the department model about 6 points of macro F1, as expected from the EDA: the subject often names the topic. The slice with both a missing subject and a short body has only 36 tickets, so its scores are not reliable. DEC-7 (subject dropout) will be tested on the Transformer models.

---

## 9. Learning curves (validation)

Training on a share of the train families, scoring on the full validation set:

| Train share | Tickets | Type macro F1 | Department macro F1 |
|---|---|---|---|
| 25% | 2,863 | 0.795 | 0.269 |
| 50% | 5,724 | 0.802 | 0.283 |
| 75% | 8,586 | 0.814 | 0.304 |
| 100% | 11,448 | 0.823 | 0.310 |

The gains are small and the last quarter adds the least (department: +0.014, +0.021, then only +0.006; type: +0.007, +0.012, +0.009). Doubling the data would likely bring the department model to about 0.32–0.33, not further. The limit is the representation: TF-IDF sees separate words and word pairs, not meaning, and the departments of the group of five share their words. This is the reason for the next two models (DEC-15).

---

## 10. OP-1: merging the group of five

If Technical, Product, Customer Service, IT and Returns were one department, the test results would be:

| | 10 departments | 6 classes (group merged) |
|---|---|---|
| Accuracy | 0.358 | 0.794 |
| Macro F1 | 0.305 | 0.416 |

The merged group holds 80% of the tickets, so most of the accuracy gain comes from the problem becoming easier, not from a better model. **Decision:** keep the 10 departments as the product (the business routes to 10 teams) and report the merged variant as an extra result.

---

## 11. Record of test-set use

The test set should be scored once. For transparency, MLflow shows three test runs:

| Date | Department model | Department test macro F1 | Top-3 | ECE |
|---|---|---|---|---|
| 30 Nov 2026 | LR balanced **C = 10** | 0.306 | 0.719 | 0.096 |
| 2 Dec 2026 (18:16) | LR balanced **C = 10** | 0.306 | 0.719 | 0.096 |
| **2 Dec 2026 (19:56), official** | LR balanced **C = 1** | **0.305** | **0.690** | **0.062** |

The first two runs scored a C = 10 model by mistake: the version of `train_baseline.py` that reads `baseline.selected` had not reached the laptop, so the saved department model was still the best-macro-F1 one. The bug was found by checking which model produced the numbers, before the official run, and fixed in the next commit. The C = 1 decision was made on validation (Section 5) and was already recorded on 30 November; it was not changed after seeing any test number. The type model was the same in all three runs (0.804).

These runs also show what Section 5 argued, now on unseen data: C = 10 has a higher top-3 accuracy (0.719 vs 0.690) and the same macro F1, but its confidence is much less honest (ECE 0.096 vs 0.062).

---

## 12. What the next models must beat (BR-5)

| | **Baseline** | Transformer from scratch | DistilBERT |
|---|---|---|---|
| Type macro F1 | **0.804** | – | – |
| Department macro F1 | **0.305** | – | – |
| Department top-3 accuracy | **0.690** | – | – |
| Department ECE | **0.062** | – | – |

All three models are scored on the same `data/processed/v1` test split (checked by SHA-256), with the same `evaluate.py`. The main questions for the next models:

1. Can they separate the group of five, which share words but differ in meaning?
2. Can they lift department top-3 accuracy well above the 0.63 of the frequency baseline?
3. Can they tell Incident from Problem?
4. Do they keep an honest confidence (ECE), so the needs_review rule stays reliable?
