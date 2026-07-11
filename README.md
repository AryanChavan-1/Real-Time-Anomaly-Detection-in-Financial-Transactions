# Real-Time Anomaly Detection in Financial Transactions
### SecurePay FinTech — AI Engineering Initiative

> **Unsupervised anomaly detection** that learns what "normal" looks like — and flags everything that deviates. Built to tackle the extreme class-imbalance challenge where fraud is only 0.17% of all transactions.

---

## 🏗️ Project Structure

```
Real-Time-Anomaly-Detection-in-Financial-Transactions/
├── data/
│   └── creditcard.csv          ← Place your dataset here
├── notebooks/
│   └── anomaly_detection.ipynb ← Main technical notebook (4 phases)
├── src/
│   ├── data_loader.py          ← Dataset loading, validation, splitting
│   ├── preprocessing.py        ← EDA helpers + RobustScaler pipeline
│   ├── models.py               ← IsolationForest & LOF wrappers
│   ├── evaluation.py           ← Metrics, PR curves, confusion matrices
│   └── visualizations.py       ← All plotting utilities
├── reports/
│   ├── performance_analysis.md ← Full written report & recommendations
│   └── fig_*.png               ← All generated visualizations (16 total)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Add the Dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at:
```
data/creditcard.csv
```

### 3. Launch the Notebook
```bash
cd notebooks
jupyter lab anomaly_detection.ipynb
```

---

## 📊 Approach Overview

```
Dataset (284,807 transactions)
         │
         ▼
  ┌──────────────┐
  │  EDA + Scale │  RobustScaler on Amount & Time
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐
  │ Normal-only  │  Train on 99.83% — the "normal" baseline
  │ Training Set │
  └──────┬───────┘
         │
    ┌────┴────┐
    ▼         ▼
  [IF]      [LOF]         Isolation Forest + Local Outlier Factor
    │         │
    └────┬────┘
         ▼
  ┌──────────────┐
  │  Evaluation  │  Precision / Recall / F1 (NOT accuracy)
  │  PR Curves   │  Threshold sweep (contamination 0.001–0.05)
  └──────────────┘
```

---

## 🧠 Algorithms

### Isolation Forest
- **Principle:** Anomalies are *few and different* → isolated by random splits in fewer steps
- **Strength:** O(n) complexity, scales to millions of transactions, real-time ready
- **Config:** `n_estimators=200`, contamination tuned via sweep

### Local Outlier Factor (LOF)
- **Principle:** Density-based — fraud sits in sparse regions relative to its neighbours
- **Strength:** Captures locally anomalous points that global methods miss
- **Config:** `n_neighbors=20`, `novelty=True`, contamination tuned via sweep

---

## 📈 Visualizations Generated

| # | Figure | Description |
|---|---|---|
| 01 | Class Imbalance | Bar chart (linear + log scale) showing 99.83% vs 0.17% split |
| 02 | Amount Distribution | KDE + violin of transaction amounts by class |
| 03 | Time Distribution | Hourly histogram of transaction activity |
| 04 | Feature Distributions | KDE of V1–V8 split by normal vs. fraud |
| 05 | IF Confusion Matrix | Isolation Forest prediction outcomes |
| 06 | IF PCA Scatter | 2D PCA scatter: TP, TN, FP, FN colored |
| 07 | IF Score Distribution | Anomaly score KDE by true class |
| 08 | IF Threshold Sweep | P/R/F1 vs. contamination curve |
| 09 | LOF Confusion Matrix | LOF prediction outcomes |
| 10 | LOF PCA Scatter | 2D PCA scatter for LOF |
| 11 | Score Distributions | Both models side-by-side |
| 12 | LOF Threshold Sweep | P/R/F1 vs. contamination curve |
| 13 | PR Curves | Overlaid Precision-Recall curves + best F1 markers |
| 14 | Confusion Comparison | Side-by-side confusion matrices |
| 15 | Feature Contribution | Top features by class separation |
| 16 | Final Comparison Bars | Grouped P/R/F1 bar chart |

---

## 📋 Key Concepts

| Concept | Why It Matters |
|---|---|
| **Unsupervised Learning** | No labelled fraud examples needed; learns normal behaviour |
| **RobustScaler** | Uses median/IQR — not skewed by the outliers we're trying to detect |
| **Contamination Parameter** | Sets the decision threshold; tuned via F1-maximisation |
| **Precision-Recall over Accuracy** | Accuracy is meaningless with 0.17% fraud rate |
| **Normal-only Training** | Forces models to define the "acceptable" boundary |

---

## ✅ Deliverables Checklist

- [x] **Week 1:** EDA, class imbalance visualisation, RobustScaler
- [x] **Week 2:** Isolation Forest — training, tuning, evaluation, PCA scatter
- [x] **Week 3:** LOF — training, comparison with IF, timing analysis
- [x] **Week 4:** PR curves, threshold recommendation, performance report

---

## 📄 License

For educational and research use — SecurePay AI Engineering Initiative.