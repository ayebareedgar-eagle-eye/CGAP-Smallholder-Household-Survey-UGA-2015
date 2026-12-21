# The Impact and Correlation of Digital Financial Inclusion (Mobile Money) on Smallholder Farmers' Welfare in Uganda

### A Machine Learning and Econometric Analysis Using the CGAP Smallholder Household Survey 2015 Dataset

**Author:** Ayebare Edgar — `MAY26/MAIDS/0240U`
**Programme:** Master of Artificial Intelligence & Data Science
**Institution:** Universal Technology and Management University (UTAMU) — School of Computing and Engineering
**Course:** S26.CAI 7202 - Capstone I
**Supervisor:** Dr. Kassim Kalinaki

> **Important reading note:** This study does **not** estimate an income effect in Ugandan Shillings or in percentage terms. No monthly income variable exists in either raw CSV file. The continuous welfare outcome is the **Progress out of Poverty Index (PPI) score (0–100)**, where a higher score means less poor. All coefficients below are therefore in **PPI points**.

---

## Table of Contents

- [Overview](#overview)
- [Research Question and Objectives](#research-question-and-objectives)
- [Data](#data)
- [Key Definitions](#key-definitions)
- [Methods](#methods)
- [Results](#results)
- [Explainability, Fairness and Calibration](#explainability-fairness-and-calibration)
- [Prototype Dashboard](#prototype-dashboard)
- [Repository Structure](#repository-structure)
- [Reproduce the Analysis](#reproduce-the-analysis)
- [Limitations and Known Gaps](#limitations-and-known-gaps)
- [Ethics and Responsible Use](#ethics-and-responsible-use)
- [Citation and Data Source](#citation-and-data-source)
- [Abbreviations](#abbreviations)

---

## Overview

This capstone project asks a simple but easily misread question: **do smallholder households that use Mobile Money have higher welfare because of Mobile Money, or because Mobile Money users were already different?**

The study separates three claims that must not be confused:

1. **Descriptive:** Mobile Money adopters scored higher on the PPI than non-adopters.
2. **Associational:** After controlling for demographic, agricultural and socioeconomic characteristics, the adjusted association was small and **not statistically distinguishable from zero at the 5% level**.
3. **Predictive:** A machine-learning classifier could predict Financial Inclusion well, but that predictive success is **largely definitional**, because Mobile Money ownership is part of the definition of Financial Inclusion.

**Headline finding:** the raw PPI gap shrank by about **75% in OLS** and **81% in PSM** after adjustment. A policymaker using the raw gap alone would overstate the adjusted association by roughly a factor of four.

---

## Research Question and Objectives

### Primary research question

> What is the association between Mobile Money adoption and smallholder farmers' welfare in Uganda, after controlling for demographic, agricultural and socioeconomic characteristics — and how well can Financial Inclusion and PPI be predicted?

### Specific objectives

1. Integrate, clean and curate the two raw files into one reproducible household-level analytical dataset, with full documentation of merging, missing data and variable construction.
2. Describe Mobile Money ownership and Financial Inclusion by gender, age, education, farm size and region.
3. Estimate the conditional association between Mobile Money adoption and welfare (PPI score), controlling for demographic, agricultural and socioeconomic characteristics, and test heterogeneity and robustness.
4. Compare Logistic Regression, Random Forest and XGBoost for Financial Inclusion classification, and Random Forest / XGBoost regressors for PPI prediction, using household-level splitting and leakage prevention.
5. Implement SHAP explainability, with the explicit caveat that SHAP measures predictive attribution, not a causal effect.
6. Develop a prototype dashboard for interactive inspection of predictions, SHAP explanations and subgroup patterns.

---

## Data

**Source:** CGAP Smallholder Household Survey 2015, Uganda — via CGAP / World Bank Microdata Library.

| File | Records | Variables | Unit | Linking key |
| --- | --- | --- | --- | --- |
| `CGAP_Smallholder_Household_Survey_UGA_2015_Single_Mar18.csv` | 2,771 individual records | 948 variables | Selected individual respondent | `HHID` |
| `CGAP_smallholder_household_survey_uga_2015_multiple_feb_16.csv` | 5,517 individual records | 388 variables | Household member who responded | `HHID` |
| **Analytical dataset** | **2,766 households** | **968 columns including original and derived variables** | **Household** | **`HHID`** |

### How the analytical dataset was built

- The Multiple file was aggregated before merging.
- Household size = count of responding members per `HHID`.
- Farm size = maximum `A2` per `HHID`, winsorised at the 1st and 99th percentiles.
- Income diversification = number of distinct `H1_1` to `H1_9` sources reported, using the maximum across members for each source and then summing.
- Households with no PPI score were dropped.
- `HHID` was used only for linking and leakage prevention — **never as a model feature**.

---

## Key Definitions

| Variable | Definition |
| --- | --- |
| **Financial Inclusion** | `1` if household owns at least one of: bank account (`F3_3`), Mobile Money account (`F3_2`), or SACCO / Microfinance Institution account (`F3_5`); else `0` |
| **Mobile Money ownership** | `1` if `F3_2 = 1`; else `0` |
| **Welfare outcome** | PPI score (`PPI_SCORE`), 0–100. Higher = less poor |
| **Wealth index** | First principal component (PCA PC1) on assets `H16_1` to `H16_14`, fitted on training data only |
| **Farm per person** | Farm size / household size |
| **Mobile Money intensity** | Mobile Money ownership + phone ownership |
| **Income in UGX / log income** | **Not present in either CSV.** Explicitly set to missing (`NaN`) in the notebook with an audit note. Never used. |

> **F3 mapping caveat:** the mapping `F3_3 = bank / F3_2 = Mobile Money / F3_5 = SACCO-MFI` is supported by Yes-rates in the data, but still requires verification against the official codebook.

---

## Methods

### Design

Quantitative, cross-sectional, secondary-data design. Observational, not experimental — no household was randomly assigned to Mobile Money adoption, so **no causal claim is made**.

### Preprocessing and features

- Sentinel and text missing values recoded.
- Binary variables passed through a `to_binary()` function.
- Farm size winsorised; farm per person, age group, age-squared and Mobile Money intensity constructed.
- Missing indicators added for variables with more than 5% missingness.
- `analytical_dataset_step3.csv` saved for audit.

### Splitting and leakage prevention

- **70% training / 15% validation / 15% test**
- **Household-level split** — not random row split — because members of the same household share characteristics. Random row splitting would put members of the same household in both train and test and inflate performance.
- `GroupKFold` on `HHID` for tuning.
- Wealth PCA fitted on training data only, then applied to all splits.
- Fixed seed: `42`.

### Econometric models

| Model | Setup |
| --- | --- |
| **Survey-weighted OLS** | PPI score on Mobile Money + controls, robust standard errors; VIFs, interaction models and a no-wealth sensitivity model |
| **PSM** | Logistic propensity scores; nearest-neighbour matching on logit propensity score; caliper = 0.05 SD of logit score; balance checked with standardised mean differences < 0.1 and variance ratios near 1; common support checked; bootstrapped SEs from 200 resamples at seed 42 |
| **MICE sensitivity** | Multiple Imputation by Chained Equations, reported as a stability check only |

> **Known PSM code fix:** the PSM cell originally defined `nnn = NearestNeighbors(...)` and then called `nn.kneighbors(...)`, so `nn` was undefined. Fix by renaming `nnn` to `nn`, or changing the call to `nnn.kneighbors(...)`, then re-run and save ATT, SE, CI, matched count and balance table.

### Machine-learning models

- **Classifiers:** Logistic Regression, Random Forest, XGBoost
- **Regressors:** Random Forest and XGBoost regressors for PPI prediction
- Best classifier selected by **F1 score** (harmonic mean of precision and recall)
- Threshold tuned on validation data only
- Explainability: **SHAP (TreeExplainer)**
- Fairness: subgroup F1, recall and false positive rate; calibration: Brier score and calibration curve

### Tools

Python in Google Colab: pandas, NumPy, scikit-learn, XGBoost, statsmodels, SHAP, matplotlib, Streamlit.

---

## Results

### Econometric results — Mobile Money and PPI

| Result | Estimate | Standard Error | 95% Confidence Interval | Source |
| --- | --- | --- | --- | --- |
| Raw gap, unweighted | 5.19 PPI points | Not applicable | Not applicable | Analytical dataset |
| Raw gap, weighted | 3.7 PPI points | Not applicable | Not applicable | Analytical dataset |
| **OLS coefficient, Mobile Money** | **1.292 PPI points** | **0.716** | **-0.112 to 2.696** | Notebook final-summary cell |
| **PSM ATT, Mobile Money** | **0.973 PPI points** | **0.903** | **-0.797 to 2.743** | Notebook final-summary cell |
| MICE pooled coefficient | 1.304 PPI points | 0.667 | -0.003 to 2.612 | Notebook final-summary cell |

OLS model R-squared = **0.327**. OLS p-value = **0.071**.

**Interpretation:** both OLS and PSM confidence intervals include zero. The data do **not** rule out a zero adjusted association at the 5% level.

Other notable patterns from the report:

- Central–Northern PPI gap: **24.1 points** — about 19× the OLS estimate. Regional inequality dwarfs the adjusted Mobile Money association.
- Wealth index was not significant in OLS (coefficient 0.093, p-value = 0.876), likely because the PCA wealth index, region and education controls already absorb much of the wealth variation, and because PPI and the PCA index measure overlapping but not identical constructs. This does **not** mean wealth does not matter.
- Adoption gaps remained by gender, education and age 60+.

### Classification results — test set (n = 415)

| Model | Best parameters | CV F1 | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | Leakage | Undercoverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Random Forest (best by F1)** | `max_depth = 10` | 0.923 ± 0.013 | 0.875 | 0.997 | 0.849 | **0.917** | 0.938 | 0.987 | 0.003 | 0.151 |
| XGBoost | `lr = 0.10, depth = 4, subsample = 1.0` | 0.927 ± 0.013 | 0.853 | 0.963 | 0.852 | 0.904 | 0.936 | 0.986 | 0.037 | 0.148 |
| Logistic Regression | `C = 0.01` | 0.922 ± 0.014 | 0.853 | 1.000 | 0.820 | 0.901 | **0.954** | **0.990** | 0.000 | 0.180 |

**Three takeaways:**

1. Random Forest was extremely precise — of 288 predicted-included households, 287 were actually included.
2. It missed 51 of 338 actually included households — recall 0.849, undercoverage **15.1%**.
3. Logistic Regression had the highest ROC-AUC and PR-AUC, but lower recall. The “best” model depends on the objective. This study followed its pre-specified plan and selected by F1, so Random Forest was selected.

Threshold tuning on validation only gave best threshold **0.70**, F1 **0.918**, precision **1.000**, recall **0.849**. F1 ranged only 0.901–0.918 across thresholds 0.10–0.90, so the result is not a threshold artefact.

### Confusion matrices — test set (77 actually not-included, 338 actually included)

| Model | True Negative | False Positive | False Negative | True Positive |
| --- | --- | --- | --- | --- |
| Random Forest | 76 | 1 | 51 | 287 |
| XGBoost | 66 | 11 | 50 | 288 |
| Logistic Regression | 77 | 0 | 61 | 277 |

---

## Explainability, Fairness and Calibration

### SHAP global importance (separate XGBoost classifier, TreeExplainer, test set)

| Feature | Mean Absolute SHAP Value |
| --- | --- |
| Mobile Money ownership | 3.9065 |
| Mobile Money intensity | 0.4867 |
| Farm per person | 0.2609 |
| Age | 0.2371 |
| Farm size | 0.2302 |
| Education | 0.1425 |
| Region Northern | 0.1411 |
| Wealth index | 0.1410 |
| Income diversification | 0.0983 |
| Region Eastern | 0.0849 |

Mobile Money ownership ranked first by a very large margin — about **8×** the second feature and **27×** education.

> **Do not read this as a causal effect.** Financial Inclusion is defined as owning a bank, Mobile Money, or SACCO/MFI account, so a household that owns Mobile Money is included **by definition**. SHAP shows the model learned the definitional relationship.

### Subgroup fairness and calibration

| Subgroup | Sample Size | F1 Score | Recall | False Positive Rate |
| --- | --- | --- | --- | --- |
| Female | 218 | 0.917 | 0.847 | 0.000 |
| Male | 197 | 0.917 | 0.851 | 0.034 |
| Central | 99 | 0.897 | 0.824 | 0.071 |
| Eastern | 109 | 0.912 | 0.839 | 0.000 |
| Northern | 84 | 0.912 | 0.838 | 0.000 |
| Western | 123 | 0.941 | 0.888 | 0.000 |
| Education Code 6 | 54 | 0.915 | 0.860 | 0.250 |

- Gender performance is identical on F1; recall is near-identical across genders.
- Central has slightly lower recall than Western.
- Education Code 6 has a high false positive rate (0.250), but n = 54, so the estimate is unstable.
- Test-set Brier score: **0.082** — good calibration overall.
- Best classifier predicted inclusion for **73.1%** of male respondents and **66.1%** of female respondents in the test set.

### Exploratory risk score (proof-of-concept only)

Risk score = `1 - predicted probability of inclusion`, grouped as:

- **Low:** 0.33 or below
- **Medium:** between Low and High
- **High:** above 0.66

Test set: **259 Low, 36 Medium, 100 High**.

**Do not use this to target real households.**

---

## Prototype Dashboard

`app.py` (defined in the notebook) loads `best_classifier.pkl` and `best_regressor.pkl` plus `analytical_dataset.csv`, and accepts:

- Age, household size, farm size, gender, region, Mobile Money ownership, education, urban/rural

It builds a row from training medians/modes and overwrites only the slider values, then displays:

- Predicted probability of Financial Inclusion
- Predicted PPI score

With the warning: **changing Mobile Money from No to Yes changes the prediction, not a causal effect.**

Copy Link and Launch Project Dashboard on 
Streamlit at :

```bash
streamlit run app.py
https://cgap-smallholder-household-survey-uga-2015-ep4ury7cnne7zxzs7kn.streamlit.app/
