# Mobile Money, Financial Inclusion and Smallholder Welfare in Uganda

### CGAP Smallholder Household Survey 2015 | Machine Learning + Econometric Analysis

**Author:** Ayebare Edgar — `MAY26/MAIDS/0240U`
**Programme:** Master of Artificial Intelligence & Data Science, UTAMU
**Course:** S26.CAI 7202 - Capstone I
**Supervisor:** Dr. Kassim Kalinaki

> **Read this first:** This study does **not** estimate an income effect in Ugandan Shillings. No income variable exists in the raw data. The welfare outcome is the **Progress out of Poverty Index (PPI) score (0–100)** — higher means less poor. All effects below are in **PPI points**.

---

## What this project does

It asks whether Mobile Money users have higher welfare **because of Mobile Money**, or because Mobile Money users were already different.

It does three things separately:

1. **Describes** Mobile Money and Financial Inclusion patterns
2. **Estimates** the adjusted association with welfare (PPI)
3. **Predicts** Financial Inclusion and PPI with machine learning

---

## Headline result

| Result | Estimate |
| --- | --- |
| Raw PPI gap, unweighted | 5.19 PPI points |
| Raw PPI gap, weighted | 3.7 PPI points |
| **OLS, adjusted** | **1.292 PPI points** (95% CI: -0.112 to 2.696, p = 0.071) |
| **PSM ATT, adjusted** | **0.973 PPI points** (95% CI: -0.797 to 2.743) |

**Interpretation:** after adjustment, the association shrank by ~75–81%, and both confidence intervals include zero. The data do **not** rule out a zero adjusted association at the 5% level.

**No causal claim is made.** The data are cross-sectional and observational.

---

## Data

| File | Records | Variables |
| --- | --- | --- |
| Single respondent file | 2,771 | 948 |
| Multiple respondent file | 5,517 | 388 |
| **Analytical dataset** | **2,766 households** | **968 columns** |

Linked on `HHID`. `HHID` was used only for linking / leakage prevention — never as a model feature.

**Source:** CGAP Smallholder Household Survey 2015, Uganda (CGAP / World Bank).

---

## Key definitions

- **Financial Inclusion:** owns bank (`F3_3`) OR Mobile Money (`F3_2`) OR SACCO/MFI (`F3_5`)
- **Mobile Money ownership:** `F3_2 = 1`
- **Welfare:** PPI score (0–100)
- **Income in UGX:** not present in either CSV — set to missing, never used

---

## Machine learning results

**Test set:** n = 415 (77 actually not-included, 338 actually included)

| Model | F1 Score | Precision | Recall | ROC-AUC | Undercoverage |
| --- | --- | --- | --- | --- | --- |
| **Random Forest (best by F1)** | **0.917** | 0.997 | 0.849 | 0.938 | 15.1% |
| XGBoost | 0.904 | 0.963 | 0.852 | 0.936 | 14.8% |
| Logistic Regression | 0.901 | 1.000 | 0.820 | 0.954 | 18.0% |

### Confusion matrices

| Model | True Negative | False Positive | False Negative | True Positive |
| --- | --- | --- | --- | --- |
| Random Forest | 76 | 1 | 51 | 287 |
| XGBoost | 66 | 11 | 50 | 288 |
| Logistic Regression | 77 | 0 | 61 | 277 |

### SHAP — top features

| Feature | Mean Absolute SHAP |
| --- | --- |
| Mobile Money ownership | 3.9065 |
| Mobile Money intensity | 0.4867 |
| Farm per person | 0.2609 |

> SHAP is **predictive attribution, not causation**. Mobile Money dominates SHAP largely because it is part of the definition of Financial Inclusion.

---

## Prototype dashboard

`app.py` loads `best_classifier.pkl` + `best_regressor.pkl` and predicts:

- Probability of Financial Inclusion
- Predicted PPI score

```bash
streamlit run app.py
