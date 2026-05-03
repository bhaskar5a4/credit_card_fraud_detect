"""
train_model.py
────────────────────────────────────────────────────────────────────────────────
Trains:
  • Random Forest  (primary model)
  • Logistic Regression (baseline / ensemble blend)

Saves to  models/
  rf_model.joblib
  lr_model.joblib
  scaler.joblib
  feature_cols.joblib
  metrics.joblib
────────────────────────────────────────────────────────────────────────────────
Run:  python train_model.py
"""

import os, time, joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model  import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, f1_score, precision_score, recall_score,
    accuracy_score,
)

from preprocessing import load_raw_data, preprocess, MODEL_DIR

# ─────────────────────────────────────────────────────────────────────────────
def evaluate(name, model, X_test, y_test) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy"  : round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision" : round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "recall"    : round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "f1"        : round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "roc_auc"   : round(roc_auc_score(y_test, y_proba) * 100, 2),
        "pr_auc"    : round(average_precision_score(y_test, y_proba) * 100, 2),
        "confusion" : confusion_matrix(y_test, y_pred).tolist(),
        "report"    : classification_report(y_test, y_pred, output_dict=True),
        "y_test"    : y_test.tolist(),
        "y_proba"   : y_proba.tolist(),
    }

    print(f"\n{'═'*54}")
    print(f"  {name}")
    print(f"{'═'*54}")
    print(f"  Accuracy   : {metrics['accuracy']:.2f} %")
    print(f"  Precision  : {metrics['precision']:.2f} %")
    print(f"  Recall     : {metrics['recall']:.2f} %")
    print(f"  F1-Score   : {metrics['f1']:.2f} %")
    print(f"  ROC-AUC    : {metrics['roc_auc']:.2f} %")
    print(f"  PR-AUC     : {metrics['pr_auc']:.2f} %")
    print(f"\n  Confusion Matrix:")
    cm = np.array(metrics["confusion"])
    print(f"    TN={cm[0,0]:>6,}   FP={cm[0,1]:>6,}")
    print(f"    FN={cm[1,0]:>6,}   TP={cm[1,1]:>6,}")
    return metrics


def get_feature_importance(rf_model, feat_cols: list[str]) -> dict:
    fi = rf_model.feature_importances_
    ranked = sorted(zip(feat_cols, fi), key=lambda x: x[1], reverse=True)
    return {name: float(imp) for name, imp in ranked}


# ─────────────────────────────────────────────────────────────────────────────
def train():
    print("\n[train_model] Loading and preprocessing data …")
    df = load_raw_data()
    X_train, X_test, y_train, y_test, scaler, feat_cols = preprocess(df)

    print(f"\n[train_model] Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")
    print(f"[train_model] Features  : {len(feat_cols)}")

    # ── Random Forest ─────────────────────────────────────────────────────────
    print("\n[train_model] Training Random Forest …")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    print(f"[train_model] RF trained in {time.time()-t0:.1f}s")
    rf_metrics = evaluate("Random Forest", rf, X_test, y_test)
    rf_metrics["feature_importance"] = get_feature_importance(rf, feat_cols)

    # ── Logistic Regression ───────────────────────────────────────────────────
    print("\n[train_model] Training Logistic Regression …")
    t0 = time.time()
    lr = LogisticRegression(
        max_iter=1000,
        C=0.1,
        class_weight="balanced",
        solver="lbfgs",
        n_jobs=-1,
        random_state=42,
    )
    lr.fit(X_train, y_train)
    print(f"[train_model] LR trained in {time.time()-t0:.1f}s")
    lr_metrics = evaluate("Logistic Regression", lr, X_test, y_test)

    # ── Persist ───────────────────────────────────────────────────────────────
    joblib.dump(rf,        os.path.join(MODEL_DIR, "rf_model.joblib"))
    joblib.dump(lr,        os.path.join(MODEL_DIR, "lr_model.joblib"))
    joblib.dump(scaler,    os.path.join(MODEL_DIR, "scaler.joblib"))
    joblib.dump(feat_cols, os.path.join(MODEL_DIR, "feature_cols.joblib"))
    joblib.dump({"rf": rf_metrics, "lr": lr_metrics},
                os.path.join(MODEL_DIR, "metrics.joblib"))
    joblib.dump(df,        os.path.join(MODEL_DIR, "dataset.joblib"))

    print(f"\n[train_model] ✓ All artifacts saved to  '{MODEL_DIR}/'")
    return rf, lr, scaler, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
