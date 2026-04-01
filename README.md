# Mental Health in Tech — Predictive Analysis

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Can we predict whether a tech employee will seek mental health treatment — based purely on their workplace environment?**

This project answers that question by building a complete end-to-end machine learning pipeline: from cleaning a notoriously messy real-world survey to training and evaluating two production-ready classifiers.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Project Structure](#3-project-structure)
4. [Data Engineering — Handling the Chaos](#4-data-engineering--handling-the-chaos)
5. [Exploratory Data Analysis — Key Findings](#5-exploratory-data-analysis--key-findings)
6. [Machine Learning — Model Development](#6-machine-learning--model-development)
7. [Results](#7-results)
8. [How to Run](#8-how-to-run)
9. [Conclusions & Business Relevance](#9-conclusions--business-relevance)

---

## 1. Project Overview

This project analyses the **OSMI Mental Health in Tech Survey** to understand how workplace factors influence mental health and to predict whether an individual will seek professional treatment.

**Three core goals:**

| Goal | Description |
|---|---|
| 🧹 **Data Quality** | Clean a human-typed, free-text survey with significant noise in key fields |
| 📊 **Insights** | Identify which workplace factors are the strongest drivers of treatment-seeking behavior |
| 🤖 **Prediction** | Train a classifier that generalises well to unseen data — without overfitting |

---

## 2. Dataset

- **Source:** [OSMI Mental Health in Tech Survey](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey) via Kaggle
- **Size:** ~1,259 survey responses, 27 features
- **Target variable:** `treatment` — whether the respondent has sought professional mental health help (binary: Yes/No)
- **Key challenge:** Several columns (`Gender`, `Age`) were free-text inputs, resulting in 40+ inconsistent category values

---

## 3. Project Structure

```
mental-health-tech/
│
├── data/
│   ├── raw/
│   │   └── survey.csv               # Original OSMI dataset (download from Kaggle)
│   └── processed/
│       ├── cleaned_survey.csv       # After data_cleaning.py
│       └── encoded_survey.csv       # After encoding_pipeline()
│
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb   # Full EDA walkthrough
│   └── 02_modeling.ipynb                # Model training & evaluation
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py             # Cleaning & encoding logic
│   ├── evaluation.py                # Metrics, plots, learning curves
│   └── train.py                     # Standalone end-to-end training script
│
├── reports/
│   └── figures/                     # All saved visualisations
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. Data Engineering — Handling the Chaos

Real-world survey data is messy. These were the most critical issues and how I resolved them:

### 4.1 Age — Outlier Removal
The `Age` column contained clearly erroneous entries (e.g. `999999999`, `-1`). I restricted the valid range to **18–100**, which represents the realistic working-age population and removed all records outside it.

### 4.2 Gender — Text Normalisation
Because `Gender` was a free-text field, respondents entered over 40 different variations: *"Male"*, *"male"*, *"cis male"*, *"M"*, *"msle"*, *"Malr"*, etc.

I wrote a rule-based normalisation function (`gender_identifier`) that maps all variations to three canonical categories:

| Raw Input Examples | Mapped To |
|---|---|
| male, Male, cis male, M, man | `Male` |
| female, Female, cis female, F, woman, femake | `Female` |
| non-binary, queer, fluid, genderqueer, … | `Other` |

### 4.3 Country & State — Low-Frequency Binning
Countries with fewer than 15 responses were grouped into an **`Other`** category to reduce statistical noise without discarding the records entirely. For the `state` column, all non-US respondents were assigned `International`, as US states are not meaningful for respondents in other countries.

### 4.4 Missing Values — Strategy by Volume

| Column | Missing Count | Strategy | Rationale |
|---|---|---|---|
| `self_employed` | ~11 (< 1%) | **Mode imputation** | Low missingness; majority class replacement introduces negligible bias |
| `work_interfere` | ~200 (> 20%) | **New category `Unknown`** | High missingness; imputing a value would fabricate signal. Preserving uncertainty is more honest and — as it turned out — more informative |

---

## 5. Exploratory Data Analysis — Key Findings

The EDA revealed several actionable patterns. Full visualisations are in [`reports/figures/`](reports/figures/).

### Finding 1 — The Communication Gap 💬
A large proportion of respondents answered *"I don't know"* when asked about their employer's mental health benefits, care options, and wellness programmes.

> **Insight:** The mere existence of mental health benefits is not enough. If employees don't know what they are entitled to, those benefits have no practical effect. Communication and accessibility are the real barriers.

### Finding 2 — Work Interference is the Strongest Predictor 🔑

| Work Interference Level | Likely to Seek Treatment |
|---|---|
| Often / Sometimes | **~3× more likely** than those who report "Never" |
| Rarely | Moderate likelihood |
| Never | Lowest likelihood |

`work_interfere` showed the highest correlation with `treatment` (r = 0.66) among all features. Employees tend to seek help only when their productivity is already visibly affected — a reactive, not proactive, pattern.

### Finding 3 — Gender Matters 👥
Female respondents showed a noticeably higher treatment-seeking rate compared to Male respondents. This aligns with broader psychological research on help-seeking behaviour and stigma.

### Finding 4 — Age is Irrelevant 📈
Age showed a near-zero correlation with `treatment` (r = 0.07). Mental health challenges affect tech workers across all career stages equally — there is no "safe age" bracket.

### Finding 5 — Company Size has a Non-Linear Effect 🏢
Treatment-seeking is highest in **mid-size companies (6–500 employees)** and also elevated in companies with **1,000+ employees**. Very small companies (1–5) show the lowest rates — likely due to reduced anonymity and fewer formal support structures.

### Finding 6 — The "Don't Know" Problem at Scale 🧩
When asked about anonymity protections, supervisors' attitudes, and company policies, a substantial majority answered *"Don't know"*. This suggests that workplace mental health culture, even in the tech industry, is not being communicated effectively from management down.

---

## 6. Machine Learning — Model Development

### 6.1 Feature Encoding
All categorical variables were converted to numerical representations before modelling:
- **Binary columns** (`treatment`, `family_history`, etc.): Yes → 1, No → 0
- **Ordinal columns** (`work_interfere`, `leave`, `no_employees`): Mapped to integer scales preserving natural order
- **Multi-class columns** (`benefits`, `coworkers`, etc.): Three-point scale (0 = No, 1 = Maybe/Uncertain, 2 = Yes)
- **Nominal columns** (`Gender`, `Country`, `state`): `LabelEncoder`

### 6.2 The Overfitting Problem & How I Fixed It

The first Random Forest run produced **100% training accuracy** — a textbook overfit. Each tree was growing deep enough to memorise individual records as single leaves.

**Solution — Structural Regularisation:**

| Parameter | Default | Tuned Value | Effect |
|---|---|---|---|
| `max_depth` | None (unlimited) | **5** | Forces trees to focus on the most separable features |
| `min_samples_leaf` | 1 | **5** | Prevents single-record leaves; each leaf must represent a group |

This narrowed the training–test accuracy gap from **~16.5% → 3.3%**, confirming that the model now generalises rather than memorises.

---

## 7. Results

| Model | Training Acc | Test Acc | Gap | Recall (Treatment=1) | CV Mean ± Std |
|---|---|---|---|---|---|
| Logistic Regression | 82.3% | **81.5%** | 0.8% | 0.84 | 0.83 ± 0.03 |
| **Random Forest (Tuned)** | 85.6% | **82.3%** | 3.3% | **0.88** | 0.81 ± 0.03 |

**Model choice:** The **tuned Random Forest** is preferred for deployment. It achieves a higher test accuracy and — more importantly — a higher recall for the positive class (treatment = 1). In a mental health context, minimising false negatives (missing people who need support) is more valuable than marginal precision gains.

### Confusion Matrices

| | Logistic Regression | Random Forest |
|---|---|---|
| **Confusion Matrix** | ![LR CM](reports/figures/logistic_regression_cm.png) | ![RF CM](reports/figures/random_forest_cm.png) |

### Feature Importances (Random Forest)

![Feature Importances](reports/figures/random_forest_features.png)

---

## 8. How to Run

### Prerequisites
- Python 3.9+
- [Download the dataset](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey) and place `survey.csv` in `data/raw/`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/mental-health-tech.git
cd mental-health-tech

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Option A — Run the full pipeline in one command

```bash
python src/train.py
```

This will clean the data, encode features, train both models, print evaluation results, and save all figures to `reports/figures/`.

### Option B — Explore interactively via Jupyter

```bash
jupyter notebook
```

Open the notebooks in order:
1. `notebooks/01_data_cleaning_and_eda.ipynb` — Data cleaning, EDA, and visualisations
2. `notebooks/02_modeling.ipynb` — Feature engineering, model training, and evaluation

---

## 9. Conclusions & Business Relevance

This project demonstrates that **workplace environment alone can predict mental health treatment-seeking with ~82% accuracy** — without requiring any personal medical history.

The three most actionable takeaways for HR and Occupational Health teams:

1. **Measure work interference early.** `work_interfere` is by far the strongest signal. Regular, anonymous pulse surveys asking whether mental health affects productivity are a low-cost early-warning system.

2. **Communicate benefits clearly.** A large portion of employees simply don't know what support is available to them. Structured onboarding and recurring communication can unlock existing resources at zero additional cost.

3. **Mid-size companies are not immune.** Treatment-seeking peaks in the 6–500 employee range — often the size of growing tech startups — where formal mental health structures are frequently absent.

---

## Contact

**Abdullah Nakhal**
[LinkedIn](https://www.linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)
