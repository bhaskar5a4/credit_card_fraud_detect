# 🛡️ FraudShield AI — Credit Card Fraud Detection System
> Production-grade real-time fraud detection platform built with Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Info

| Field | Detail |
|-------|--------|
| **Team** | Eedula Bhaskar · Gajula Umesh Chandra · Gatla Bhuvanesh · Chiranji Abhiram |
| **Guide** | Mr. Arun Kumar, M.Tech, Assistant Professor |
| **College** | NRCM Engineering College |
| **Degree** | B.Tech Computer Science & Engineering |
| **Year** | 2026 |

---

## 🏗️ Project Structure

```
fraud_system/
├── app.py               ← Streamlit dashboard (4 pages)
├── preprocessing.py     ← Data loading, feature engineering, SMOTE
├── train_model.py       ← Model training & evaluation
├── predict.py           ← Real-time prediction engine
├── requirements.txt     ← Python dependencies
├── README.md            ← This file
├── creditcard.csv       ← (optional) Kaggle ULB dataset
└── models/              ← Auto-created after training
    ├── rf_model.joblib
    ├── lr_model.joblib
    ├── scaler.joblib
    ├── feature_cols.joblib
    ├── metrics.joblib
    └── dataset.joblib
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Download the real dataset
Get the Kaggle ULB Credit Card Fraud dataset:
```
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
```
Save as `creditcard.csv` in the `fraud_system/` directory.
If absent, the system auto-generates a realistic synthetic dataset.

### 3. Train the models
```bash
python train_model.py
```
This will:
- Load/generate the dataset
- Apply SMOTE for class balancing
- Train Random Forest + Logistic Regression
- Save all artifacts to `models/`
- Print full evaluation metrics

### 4. Launch the dashboard
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

> **Note:** On first launch, if `models/` does not exist, the app auto-trains
> in the background before loading.

---

## 🖥️ Dashboard Pages

### 1. Live Transactions Dashboard
- Real-time transaction table with color-coded risk
- KPIs: total processed, fraud rate, volume, amount blocked
- Simulate single / bulk / forced-fraud transactions
- Auto-refresh mode (5-second streaming)

### 2. Fraud Detection Panel
- Manual transaction input form
- Instant ML prediction with animated risk gauge
- Decision badge: APPROVED / FLAGGED / BLOCKED
- Fraud signal explainability
- Feature importance chart

### 3. Analytics Dashboard
- Model performance comparison (RF vs LR)
- Confusion matrices for both models
- Feature importance bar chart (top 20)
- Session analytics: decision distribution, risk histogram,
  amount-over-time chart

### 4. Alerts Center
- All FLAGGED and BLOCKED transactions
- Filter by decision type and risk level
- Detailed alert cards with fraud signals
- Export to CSV

---

## 🤖 ML Architecture

### Models
| Model | Purpose | Tuning |
|-------|---------|--------|
| Random Forest (200 trees) | Primary classifier | `max_depth=20`, `class_weight=balanced` |
| Logistic Regression | Baseline / ensemble | `C=0.1`, `class_weight=balanced` |

### Preprocessing Pipeline
1. Load CSV or generate synthetic data (284K+ transactions)
2. Engineer features: `Log_Amount`, `Amount_zscore`, `Hour_sin/cos`
3. StandardScaler normalization
4. SMOTE oversampling on train set (fallback: manual oversampling)
5. 80/20 stratified train/test split

### Smart Fraud Heuristics (rule layer on top of ML)
| Signal | Probability Boost |
|--------|-------------------|
| Amount > 80% of credit limit | +18% |
| International transaction | +20% |
| Velocity alert (3 txns in 2 min) | +25% |
| Odd hours (1–5 AM) | +8% |
| High-risk category (ATM, Jewellery) | +12% |
| Round-number amount | +6% |

---

## 📊 Expected Model Performance

| Metric | Random Forest | Logistic Regression |
|--------|--------------|---------------------|
| Accuracy | ~99.5% | ~97.8% |
| Precision | ~93% | ~85% |
| Recall | ~90% | ~83% |
| F1-Score | ~91% | ~84% |
| ROC-AUC | ~99% | ~97% |

*(Results vary based on dataset — real CSV gives higher scores)*

---

## 🔧 Run in VS Code / Anaconda

**VS Code:**
```bash
cd fraud_system
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

**Anaconda:**
```bash
conda activate base  # or your env
cd fraud_system
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

---

## 📦 Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Framework | scikit-learn |
| Imbalance handling | imbalanced-learn (SMOTE) |
| Dashboard | Streamlit |
| Charts | Plotly |
| Data Processing | Pandas, NumPy |
| Model Persistence | joblib |

---

*Built for academic project — NRCM Engineering College, B.Tech CSE, 2026*
