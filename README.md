# CGAP Smallholder Household Survey UGA 2015

### The Impact and Correlation of Digital Financial Inclusion (Mobile Money) on Smallholder Farmers' Income in Uganda: A Machine Learning and Econometric Analysis

---

| Item | Detail |
| :--- | :--- |
| **Student** | Ayebare Edgar |
| **Registration Number** | MAY26/MAIDS/0240U |
| **Programme** | Master of Artificial Intelligence & Data Science |
| **School** | School of Computing and Engineering |
| **Course** | S26.CAI 7202 – Capstone Project I |
| **Supervisor** | [Insert Supervisor Name] |
| **Year / Semester** | Year 1, Semester 2 |
| **Dataset** | CGAP Smallholder Household Survey 2015, Uganda |
| **Repository** | CGAP-Smallholder-Household-Survey-UGA-2015 |
| **GitHub** | https://github.com/eagleeye-edgar/CGAP-Smallholder-Household-Survey-UGA-2015 |
| **Language** | Python 3.11 |

---

## 1. Project Overview

This project investigates whether mobile money adoption is associated with higher income among smallholder farmer households in Uganda, after controlling for demographic, agricultural, and socioeconomic characteristics.

It does **not** claim that mobile money *causes* higher income. The data are cross-sectional (2015), so the study reports:

1. **Descriptive patterns** – who owns / uses mobile money
2. **Conditional association** – income gap after controls (OLS + PSM)
3. **Prediction** – who is financially included, and what income is predicted
4. **Explanation** – which features drive predictions (SHAP)

> **Key distinction maintained throughout:**
> - Econometrics → association
> - Machine Learning → prediction
> - SHAP → predictive contribution, NOT causal effect

---

## 2. Research Questions

**Primary:**
> To what extent is mobile money adoption associated with smallholder farmers' income in Uganda, after controlling for demographic, agricultural, and socioeconomic characteristics?

**Secondary:**
1. How can the two CGAP files be integrated at household level into a clean, reproducible analytical dataset?
2. What are the patterns of mobile money ownership and active usage, by gender, age, education, farm size, and region?
3. Is the mobile money–income association robust and heterogeneous?
4. Which ML model predicts financial inclusion and income best on held-out household data?
5. Which features contribute most to predictions, and how does mobile money compare to education, farm size, and wealth?
6. Can a prototype dashboard present predictions and SHAP explanations for non-technical stakeholders?

## 3. Objectives

1. Integrate and clean the Multiple Respondent and Single Respondent files into one ML-ready household-level dataset.
2. Describe mobile money ownership, active usage, and financial inclusion by gender, age, education, farm size, and region.
3. Estimate the conditional association between mobile money adoption and log monthly household income (OLS + PSM).
4. Compare Logistic Regression, Random Forest, and XGBoost for (a) financial inclusion classification and (b) log income prediction.
5. Explain models with SHAP, globally and locally.
6. Build a prototype Streamlit dashboard for prediction and exploration.

---

## 4. Dataset

**Source:** CGAP Smallholder Household Survey 2015, Uganda
Commissioned by the Consultative Group to Assist the Poor (CGAP) and the World Bank.

**This GitHub Repository:**
https://github.com/eagleeye-edgar/CGAP-Smallholder-Household-Survey-UGA-2015

**Other sources:**
- World Bank Microdata Library: Catalog 2574 / 2585
- Hugging Face: `electricsheepafrica/cgap-smallholder-survey-uganda-2015` (CC-BY 4.0)
- Kaggle (mirror): https://www.kaggle.com/datasets/ayebareedgar/cgap-smallholder-household-survey-2015 (CC0 1.0)

### Files in this Repo

| File | Rows | Columns | Unit |
| :--- | :--- | :--- | :--- |
| `data/raw/CGAP_Multiple_Respondent.csv` | 5,517 | 388 | One row per household member |
| `data/raw/CGAP_Single_Respondent.csv` | 2,771 | 948 | One row per selected respondent |
| `data/raw/UGA_2015_SHS_v02_M.json` | Same survey | – | JSON serialisation of the survey |
| `data/raw/UGA_2015_SHS_v02_M.xml` | Same survey | – | XML serialisation of the survey |
| **Overlap (HHID in both CSVs)** | **2,766 HHIDs** | – | – |
| Single only / Multiple only | 5 / 93 HHIDs | – | – |

> The JSON and XML files are alternative serialisations of the same survey. The CSV files are used for analysis. They are **not** three different datasets.

**Key variables:**

| Concept | Construction |
| :--- | :--- |
| `HHID` | Household identifier – used only for linking and leakage prevention |
| `financial_inclusion` | 1 if any member owns bank OR mobile money OR SACCO/MFI account, else 0 |
| `mobile_money_own` | 1 if any member owns a mobile money account, else 0 |
| `active_mm_use` | 1 if any member used mobile money to send / receive / save in last 90 days |
| `income_UGX` | Monthly household income in Ugandan Shillings (crop + livestock + wage + non-farm) |
| `log_income` | `log(1 + income_UGX)` – handles skew and zero income |
| `weight` | `INDSING_weight` (Single) / `INDMUL_weight` (Multiple) – survey weights |

> No names, phone numbers, or precise addresses are in the data. `HHID` is a survey code. No attempt is made to re-identify any household.

### Documentation in this Repo

| File | What it is |
| :--- | :--- |
| `docs/CGAP_PROPOSAL_FINAL.pdf` | Full Capstone Project I proposal |
| `docs/CGAP_DOCUMENTATION.pdf` | CGAP survey documentation / codebook |
| `docs/FINANCIAL_INCLUSION_CONCEPT_NOTE_FINAL.pdf` | Concept note on financial inclusion |

---

## 5. Repository Structure

