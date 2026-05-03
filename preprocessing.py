"""
preprocessing.py
────────────────────────────────────────────────────────────────────────────────
Handles:
  • Loading the Kaggle ULB Credit Card CSV (if present)
  • Generating a realistic synthetic dataset when the CSV is absent
  • Full feature-engineering pipeline
  • Class-imbalance correction via SMOTE (with RandomOverSampler fallback)
  • StandardScaler fit/transform
────────────────────────────────────────────────────────────────────────────────
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ── SMOTE with graceful fallback ─────────────────────────────────────────────
try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False

DATASET_PATH = "creditcard.csv"
MODEL_DIR    = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Synthetic data config ─────────────────────────────────────────────────────
N_LEGIT  = 9_000
N_FRAUD  = 450          # ~4.8 % — intentionally higher for demo richness
N_FEAT   = 28           # V1 … V28  (PCA-like)
SEED     = 42
rng      = np.random.default_rng(SEED)


def _make_synthetic() -> pd.DataFrame:
    """Create a realistic synthetic credit-card transaction dataset."""
    np.random.seed(SEED)

    # ── Legitimate transactions ───────────────────────────────────────────────
    legit_v = np.random.randn(N_LEGIT, N_FEAT)
    legit_time   = np.sort(np.random.uniform(0, 172_800, N_LEGIT))
    legit_amount = np.abs(np.random.lognormal(mean=3.5, sigma=1.2, size=N_LEGIT)).clip(1, 5_000)

    # ── Fraudulent transactions ───────────────────────────────────────────────
    # Fraud has different feature distribution (shifted means, higher variance)
    fraud_v = np.random.randn(N_FRAUD, N_FEAT) * 1.8 + np.random.uniform(-3, 3, N_FEAT)
    fraud_time   = np.random.uniform(0, 172_800, N_FRAUD)
    fraud_amount = np.abs(np.random.lognormal(mean=5.0, sigma=1.5, size=N_FRAUD)).clip(50, 15_000)

    legit_df = pd.DataFrame(legit_v, columns=[f"V{i}" for i in range(1, N_FEAT + 1)])
    legit_df.insert(0, "Time",   legit_time)
    legit_df.insert(1, "Amount", legit_amount)
    legit_df["Class"] = 0

    fraud_df = pd.DataFrame(fraud_v, columns=[f"V{i}" for i in range(1, N_FEAT + 1)])
    fraud_df.insert(0, "Time",   fraud_time)
    fraud_df.insert(1, "Amount", fraud_amount)
    fraud_df["Class"] = 1

    df = pd.concat([legit_df, fraud_df], ignore_index=True).sample(frac=1, random_state=SEED)
    return df


def load_raw_data() -> pd.DataFrame:
    """Return the raw dataset (real CSV or synthetic fallback)."""
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        required = {"Time", "Amount", "Class"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV must contain columns: {required}")
        print(f"[preprocessing] Loaded real dataset  ({len(df):,} rows)")
        return df
    else:
        print("[preprocessing] creditcard.csv not found — generating synthetic data")
        return _make_synthetic()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features on top of the raw frame."""
    df = df.copy()

    # Hour of day (cyclic encoding)
    df["Hour"]      = (df["Time"] // 3600) % 24
    df["Hour_sin"]  = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"]  = np.cos(2 * np.pi * df["Hour"] / 24)

    # Log-transform Amount (heavy right skew)
    df["Log_Amount"] = np.log1p(df["Amount"])

    # Amount z-score (deviation from median)
    median_amt = df["Amount"].median()
    mad_amt    = np.median(np.abs(df["Amount"] - median_amt)) + 1e-9
    df["Amount_zscore"] = (df["Amount"] - median_amt) / (1.4826 * mad_amt)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the ordered list of feature columns (excludes Class, Time, Hour)."""
    drop = {"Class", "Time", "Hour"}
    return [c for c in df.columns if c not in drop]


def preprocess(df: pd.DataFrame, scaler: StandardScaler | None = None,
               fit_scaler: bool = True):
    """
    Returns
    -------
    X_train, X_test, y_train, y_test, scaler, feature_names
    """
    df = build_features(df)
    feat_cols = get_feature_columns(df)

    X = df[feat_cols].values.astype(np.float32)
    y = df["Class"].values.astype(int)

    # Scale
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    # Train / test split  (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    # ── Balance training set ──────────────────────────────────────────────────
    if _SMOTE_AVAILABLE:
        try:
            sm = SMOTE(random_state=SEED, k_neighbors=min(5, y_train.sum() - 1))
            X_train, y_train = sm.fit_resample(X_train, y_train)
            print(f"[preprocessing] SMOTE applied  →  "
                  f"legit={sum(y_train==0):,}  fraud={sum(y_train==1):,}")
        except Exception as e:
            print(f"[preprocessing] SMOTE failed ({e}) — using raw imbalanced data")
    else:
        # Manual over-sampling (repeat minority class)
        minority_idx = np.where(y_train == 1)[0]
        majority_idx = np.where(y_train == 0)[0]
        n_oversample = len(majority_idx) - len(minority_idx)
        extra_idx = np.random.choice(minority_idx, size=n_oversample, replace=True)
        X_train = np.vstack([X_train, X_train[extra_idx]])
        y_train = np.concatenate([y_train, y_train[extra_idx]])
        print(f"[preprocessing] Manual over-sample  →  "
              f"legit={sum(y_train==0):,}  fraud={sum(y_train==1):,}")

    # Shuffle after resampling
    idx = np.random.permutation(len(X_train))
    X_train, y_train = X_train[idx], y_train[idx]

    return X_train, X_test, y_train, y_test, scaler, feat_cols


def preprocess_single(row: dict, scaler: StandardScaler,
                       feat_cols: list[str]) -> np.ndarray:
    """
    Transform a single transaction dict into a scaled feature vector.
    Missing features are filled with 0.
    """
    df_row = pd.DataFrame([row])

    # Ensure V1..V28 exist (fill 0 if not provided)
    for i in range(1, N_FEAT + 1):
        col = f"V{i}"
        if col not in df_row.columns:
            df_row[col] = 0.0

    df_row = build_features(df_row)

    for col in feat_cols:
        if col not in df_row.columns:
            df_row[col] = 0.0

    X = df_row[feat_cols].values.astype(np.float32)
    return scaler.transform(X)
