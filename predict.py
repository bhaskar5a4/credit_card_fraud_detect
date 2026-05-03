"""
predict.py
────────────────────────────────────────────────────────────────────────────────
Real-time prediction engine:
  • Loads saved model artifacts
  • Generates/scores synthetic transactions for live dashboard
  • Applies smart fraud heuristics (velocity, amount anomaly, location)
  • Returns rich prediction objects with full explainability
────────────────────────────────────────────────────────────────────────────────
"""

import os, uuid, random, time
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import joblib

from preprocessing import preprocess_single, MODEL_DIR, N_FEAT

# ─────────────────────────────────────────────────────────────────────────────
# Artifact paths
# ─────────────────────────────────────────────────────────────────────────────
RF_PATH   = os.path.join(MODEL_DIR, "rf_model.joblib")
LR_PATH   = os.path.join(MODEL_DIR, "lr_model.joblib")
SC_PATH   = os.path.join(MODEL_DIR, "scaler.joblib")
FEAT_PATH = os.path.join(MODEL_DIR, "feature_cols.joblib")

# ─────────────────────────────────────────────────────────────────────────────
# Geographic simulation data
# ─────────────────────────────────────────────────────────────────────────────
CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Surat",
    "Lucknow", "Kanpur", "Nagpur", "Indore", "Thane",
    "New York", "London", "Dubai", "Singapore", "Tokyo",
]
MERCHANTS = [
    "Amazon IN",  "Flipkart",    "Swiggy",       "Zomato",
    "Uber",       "Ola",         "BookMyShow",   "MakeMyTrip",
    "Apple Store","Google Play", "Netflix",      "Hotstar",
    "IRCTC",      "Paytm Mall",  "Myntra",       "Nykaa",
    "Shell Petrol","BigBazaar",  "Reliance Fresh","DMart",
    "ATM Withdrawal","POS – Jewellers","Foreign Exchange","Wire Transfer",
]
CATEGORIES = [
    "E-Commerce", "Food & Dining", "Transportation", "Entertainment",
    "Utilities",  "Travel",        "ATM/Cash",       "Retail",
    "Jewellery",  "International",
]

# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PredictionResult:
    transaction_id : str
    timestamp      : str
    amount         : float
    merchant       : str
    category       : str
    city           : str
    card_last4     : str
    credit_limit   : float

    # Model outputs
    fraud_probability : float   # 0.0 – 1.0
    risk_score        : int     # 0 – 100
    risk_level        : str     # LOW / MEDIUM / HIGH / CRITICAL
    decision          : str     # APPROVED / FLAGGED / BLOCKED
    model_used        : str

    # Explainability
    fraud_signals     : list[str] = field(default_factory=list)
    top_features      : list[tuple] = field(default_factory=list)   # (name, importance)
    heuristic_boost   : float = 0.0    # extra probability from rule layer


# ─────────────────────────────────────────────────────────────────────────────
class FraudPredictor:
    """Singleton prediction engine that loads artifacts once."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    # ── Load ──────────────────────────────────────────────────────────────────
    def load(self) -> bool:
        """Return True if artifacts loaded successfully."""
        if self._loaded:
            return True
        try:
            self.rf        = joblib.load(RF_PATH)
            self.lr        = joblib.load(LR_PATH)
            self.scaler    = joblib.load(SC_PATH)
            self.feat_cols = joblib.load(FEAT_PATH)
            self._loaded   = True
            return True
        except FileNotFoundError:
            return False

    @property
    def ready(self) -> bool:
        return self._loaded

    # ── Heuristic fraud signals ───────────────────────────────────────────────
    def _heuristic_signals(self, txn: dict,
                            velocity_store: list | None = None) -> tuple[list[str], float]:
        """
        Returns (signal_messages, probability_boost 0‒0.5)
        velocity_store: last N timestamps for this card (to check rapid txns)
        """
        signals: list[str] = []
        boost = 0.0

        amount      = txn.get("Amount", 0)
        credit_limit= txn.get("credit_limit", 50_000)
        home_city   = txn.get("home_city", "")
        txn_city    = txn.get("city", "")
        category    = txn.get("category", "")
        hour        = txn.get("hour", 12)

        # 1. Amount anomaly
        util = amount / max(credit_limit, 1)
        if util > 0.80:
            signals.append("⚠️ Transaction exceeds 80 % of credit limit")
            boost += 0.18
        elif util > 0.50:
            signals.append("⚠️ Unusually high spend relative to credit limit")
            boost += 0.09
        elif amount > 10_000:
            signals.append("⚠️ High absolute transaction amount")
            boost += 0.07

        # 2. Location anomaly
        if home_city and txn_city and home_city.strip().lower() != txn_city.strip().lower():
            if txn_city in ["New York","London","Dubai","Singapore","Tokyo"]:
                signals.append(f"🌍 International transaction — card home city: {home_city}")
                boost += 0.20
            else:
                signals.append(f"📍 Transaction in {txn_city} (home: {home_city})")
                boost += 0.10

        # 3. Velocity check
        if velocity_store and len(velocity_store) >= 3:
            recent = velocity_store[-3:]
            if max(recent) - min(recent) < 120:   # 3 txns within 2 minutes
                signals.append("⚡ Velocity alert: 3+ rapid transactions detected")
                boost += 0.25

        # 4. Odd-hours
        if hour in range(1, 5):
            signals.append("🌙 Transaction at unusual hour (1 AM – 5 AM)")
            boost += 0.08

        # 5. High-risk category
        if category in ["ATM/Cash", "Jewellery", "International"]:
            signals.append(f"💎 High-risk merchant category: {category}")
            boost += 0.12

        # 6. Round-amount test (common in fraud)
        if amount > 500 and amount == int(amount) and amount % 500 == 0:
            signals.append("🔢 Suspiciously round transaction amount")
            boost += 0.06

        return signals, min(boost, 0.50)

    # ── Core predict ─────────────────────────────────────────────────────────
    def predict(self, txn: dict,
                velocity_store: list | None = None,
                model: str = "rf") -> PredictionResult:
        """
        txn must contain: Time, Amount, V1..V28 (optional),
                          city, home_city, category, merchant,
                          credit_limit, card_last4, hour
        """
        if not self.ready:
            raise RuntimeError("Model not loaded. Run train_model.py first.")

        # Feature vector
        X = preprocess_single(txn, self.scaler, self.feat_cols)

        # ML probability
        chosen = self.rf if model == "rf" else self.lr
        ml_prob = float(chosen.predict_proba(X)[0, 1])

        # Heuristic layer
        signals, boost = self._heuristic_signals(txn, velocity_store)
        final_prob = min(ml_prob + boost * (1 - ml_prob), 1.0)   # no ceiling past 1

        # Risk scoring  0 – 100
        risk_score = int(final_prob * 100)

        # Risk tier
        if risk_score >= 75:
            risk_level = "CRITICAL"
        elif risk_score >= 50:
            risk_level = "HIGH"
        elif risk_score >= 25:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # Decision
        if risk_score >= 75:
            decision = "BLOCKED"
        elif risk_score >= 45:
            decision = "FLAGGED"
        else:
            decision = "APPROVED"

        # Top feature contributions (RF only)
        fi = {}
        if hasattr(self.rf, "feature_importances_"):
            fi = dict(zip(self.feat_cols, self.rf.feature_importances_))
        top_feats = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:6]

        return PredictionResult(
            transaction_id   = txn.get("transaction_id", str(uuid.uuid4())[:8].upper()),
            timestamp        = txn.get("timestamp",      datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            amount           = txn.get("Amount", 0),
            merchant         = txn.get("merchant", "Unknown"),
            category         = txn.get("category", "General"),
            city             = txn.get("city", "Unknown"),
            card_last4       = txn.get("card_last4", "****"),
            credit_limit     = txn.get("credit_limit", 50_000),
            fraud_probability= round(final_prob, 4),
            risk_score       = risk_score,
            risk_level       = risk_level,
            decision         = decision,
            model_used       = model.upper(),
            fraud_signals    = signals,
            top_features     = top_feats,
            heuristic_boost  = round(boost, 4),
        )

    # ── Transaction generator ─────────────────────────────────────────────────
    def generate_transaction(self, force_fraud: bool = False) -> dict:
        """Simulate a realistic incoming transaction."""
        is_fraud = force_fraud or (random.random() < 0.07)

        city      = random.choice(CITIES)
        home_city = random.choice(CITIES[:10])    # domestic cities only
        merchant  = random.choice(MERCHANTS)
        category  = random.choice(CATEGORIES)
        hour      = random.randint(0, 23) if is_fraud else random.randint(7, 22)
        limit     = random.choice([25_000, 50_000, 75_000, 1_00_000, 2_00_000])

        if is_fraud:
            amount = random.choice([
                round(random.uniform(500, 15_000), 2),
                round(limit * random.uniform(0.7, 1.2), 0),   # over-limit
                round(random.choice([1000, 2000, 5000, 10000]), 0),  # round amounts
            ])
            # Force high-risk features
            v_vals = {f"V{i}": float(np.random.randn() * 2.5 + np.random.uniform(-4, 4))
                      for i in range(1, N_FEAT + 1)}
        else:
            amount = round(random.expovariate(1 / 800) + 10, 2)
            amount = min(amount, limit * 0.4)
            v_vals = {f"V{i}": float(np.random.randn() * 0.8)
                      for i in range(1, N_FEAT + 1)}

        txn = {
            "transaction_id" : str(uuid.uuid4())[:8].upper(),
            "timestamp"      : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Time"           : (hour * 3600) + random.randint(0, 3599),
            "Amount"         : amount,
            "city"           : city,
            "home_city"      : home_city,
            "merchant"       : merchant,
            "category"       : category,
            "hour"           : hour,
            "card_last4"     : str(random.randint(1000, 9999)),
            "credit_limit"   : limit,
            "_is_fraud"      : is_fraud,   # ground truth label (for dashboard)
            **v_vals,
        }
        return txn


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────
predictor = FraudPredictor()
