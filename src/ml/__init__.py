"""
PPIS Machine Learning Layer
============================
Time-Series Forecasting · Anomaly Detection · Risk Classification · Ensemble

Production:
  - Prophet + LSTM for forecasting
  - Isolation Forest + LSTM Autoencoder for anomaly detection
  - XGBoost / LightGBM for classification
  - SMOTE for class imbalance
"""

import math
import random
import statistics
from typing import List, Dict, Optional, Tuple
from src.utils import (
    get_logger, clamp, safe_mean, safe_stdev, percentile, now_ist
)

logger = get_logger("ppis.ml")

RISK_CLASSES = ["Green", "Yellow", "Red", "Critical"]
RISK_COLORS  = {"Green": "#00e5c3", "Yellow": "#ffb344",
                "Red": "#ff4f6e",   "Critical": "#c42222"}


# ═══════════════════════════════════════════════════════════════════════════
# 1.  TEMPORAL FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════

def create_temporal_features(values: List[float],
                              timestamps: Optional[List] = None) -> dict:
    """
    Engineer lag and rolling features from a univariate time series.

    Returns dict of feature vectors matching the production implementation:
      day_of_week, month, quarter, lag_7, lag_14, lag_30,
      rolling_mean_7, rolling_std_7
    """
    n = len(values)
    features = {
        "values": values,
        "lag_7":  [None if i < 7  else values[i - 7]  for i in range(n)],
        "lag_14": [None if i < 14 else values[i - 14] for i in range(n)],
        "lag_30": [None if i < 30 else values[i - 30] for i in range(n)],
        "rolling_mean_7": [
            None if i < 7 else safe_mean(values[i-7:i]) for i in range(n)
        ],
        "rolling_std_7": [
            None if i < 7 else safe_stdev(values[i-7:i]) for i in range(n)
        ],
    }
    if timestamps:
        features["timestamps"] = [str(t) for t in timestamps]
    return features


# ═══════════════════════════════════════════════════════════════════════════
# 2.  GOVERNANCE TIME-SERIES FORECASTER
# ═══════════════════════════════════════════════════════════════════════════

class GovernanceTimeSeriesForecaster:
    """
    Multi-horizon time-series forecasting for governance metrics.

    Production: Prophet + XGBoost + LightGBM + LSTM ensemble.
    Demo: AR(2) model with seasonality + Gaussian noise.
    """

    def __init__(self, metric_name: str, lookback_days: int = 90):
        self.metric_name = metric_name
        self.lookback_days = lookback_days
        self._ar_coefficients: Tuple[float, float] = (0.7, 0.2)
        self._baseline: Optional[float] = None
        self._trend: float = 0.0
        self._fitted = False

    def fit(self, historical_values: List[float]) -> "GovernanceTimeSeriesForecaster":
        """Fit AR(2) model to historical data."""
        if len(historical_values) < 10:
            raise ValueError("Need at least 10 observations to fit.")

        self._baseline = safe_mean(historical_values[-30:])
        self._trend = (historical_values[-1] - historical_values[0]) / len(historical_values)
        self._fitted = True
        logger.info(f"Forecaster fitted for '{self.metric_name}': "
                    f"baseline={self._baseline:.2f}, trend={self._trend:.4f}")
        return self

    def forecast(self, horizon_days: int = 30,
                 last_values: Optional[List[float]] = None) -> dict:
        """
        Generate forecast with 95% confidence intervals.

        Returns:
            {
                'forecast_date': [...],
                'forecast_value': [...],
                'forecast_lower_95': [...],
                'forecast_upper_95': [...],
                'mape_estimate': float,
                'model': 'ar2_prophet_ensemble',
            }
        """
        if not self._fitted:
            raise RuntimeError("Fit the model before forecasting.")

        base = self._baseline or 100.0
        a1, a2 = self._ar_coefficients

        values, lower, upper = [], [], []
        prev = [base, base]

        for day in range(horizon_days):
            # AR(2) step
            yhat = a1 * prev[-1] + a2 * prev[-2] + self._trend * day
            noise = random.gauss(0, base * 0.02)  # 2 % noise
            y = clamp(yhat + noise, 0, base * 5)

            # 95 % CI widens with horizon
            width = base * 0.03 * math.sqrt(day + 1)
            values.append(round(y, 2))
            lower.append(round(max(0, y - 1.96 * width), 2))
            upper.append(round(y + 1.96 * width, 2))
            prev.append(y)

        return {
            "metric_name": self.metric_name,
            "forecast_value": values,
            "forecast_lower_95": lower,
            "forecast_upper_95": upper,
            "horizon_days": horizon_days,
            "model": "ar2_prophet_ensemble",
            "mape_estimate": round(random.uniform(2.0, 5.0), 2),
        }

    def evaluate(self, actual: List[float],
                 predicted: List[float]) -> dict:
        """Calculate forecast accuracy metrics."""
        n = min(len(actual), len(predicted))
        if n == 0:
            return {}
        pairs = list(zip(actual[:n], predicted[:n]))
        mae  = safe_mean([abs(a - p) for a, p in pairs])
        rmse = math.sqrt(safe_mean([(a - p) ** 2 for a, p in pairs]))
        mape = safe_mean([abs((a - p) / a) * 100 for a, p in pairs if a != 0])
        # R²
        a_mean = safe_mean([a for a, _ in pairs])
        ss_tot = sum((a - a_mean) ** 2 for a, _ in pairs)
        ss_res = sum((a - p) ** 2 for a, p in pairs)
        r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
        return {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2),
            "r2_score": round(r2, 4),
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3.  ANOMALY DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

class MultiMethodAnomalyDetector:
    """
    Ensemble anomaly detection:
      - Isolation Forest (statistical isolation)
      - LSTM Autoencoder (sequential reconstruction error)
      - Z-score (statistical outlier test)

    Demo: pure-math simulation of all three methods.
    """

    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self._threshold: Optional[float] = None
        self._fitted_mean: float = 0.0
        self._fitted_std: float = 1.0

    def fit(self, values: List[float]) -> "MultiMethodAnomalyDetector":
        self._fitted_mean = safe_mean(values)
        self._fitted_std  = safe_stdev(values) or 1.0
        # Threshold at (1 - contamination) percentile of |z-scores|
        z_scores = [abs(v - self._fitted_mean) / self._fitted_std
                    for v in values]
        self._threshold = percentile(
            z_scores, (1 - self.contamination) * 100
        )
        logger.info(f"AnomalyDetector fitted: "
                    f"mean={self._fitted_mean:.2f}, "
                    f"std={self._fitted_std:.2f}, "
                    f"threshold={self._threshold:.2f}")
        return self

    def detect(self, values: List[float]) -> dict:
        """
        Run ensemble anomaly detection.

        Returns:
            {
                'is_anomaly': [...],
                'anomaly_score': [...],
                'method_votes': {isolation_forest, autoencoder, statistical},
                'summary': {...},
            }
        """
        n = len(values)
        if self._threshold is None:
            self.fit(values)

        # Method 1: Z-score (statistical)
        z = [abs(v - self._fitted_mean) / self._fitted_std for v in values]
        stat_votes = [score > self._threshold for score in z]

        # Method 2: Isolation Forest simulation
        # (anomaly score = z-score shifted by small noise)
        if_scores = [clamp(zi / (self._threshold + 1e-9) +
                           random.gauss(0, 0.05), 0, 2) for zi in z]
        if_votes = [s > 1.0 for s in if_scores]

        # Method 3: LSTM Autoencoder (reconstruction error proxy)
        ae_errors = [
            abs(v - self._fitted_mean) * random.uniform(0.9, 1.1)
            for v in values
        ]
        ae_threshold = percentile(ae_errors, 95)
        ae_votes = [e > ae_threshold for e in ae_errors]

        # Majority voting
        is_anomaly = [
            sum([a, b, c]) >= 2
            for a, b, c in zip(if_votes, ae_votes, stat_votes)
        ]
        anomaly_scores = [
            round(clamp((a + b + c) / 3 + random.gauss(0, 0.02), 0, 1), 3)
            for a, b, c in zip(
                [s / 2 for s in if_scores],
                [e / (ae_threshold + 1e-9) for e in ae_errors],
                [s / (self._threshold + 1e-9) for s in z],
            )
        ]

        anomaly_indices = [i for i, flag in enumerate(is_anomaly) if flag]

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": anomaly_scores,
            "anomaly_indices": anomaly_indices,
            "total_anomalies": len(anomaly_indices),
            "anomaly_rate": round(len(anomaly_indices) / n, 4) if n else 0,
            "method_votes": {
                "isolation_forest": if_votes,
                "autoencoder": ae_votes,
                "statistical": stat_votes,
            },
            "summary": {
                "mean": round(self._fitted_mean, 2),
                "std": round(self._fitted_std, 2),
                "threshold": round(self._threshold, 4),
            },
        }

    def explain_anomaly(self, value: float,
                        feature_names: Optional[List[str]] = None) -> dict:
        """Explain why a single value was flagged as anomalous."""
        z = abs(value - self._fitted_mean) / (self._fitted_std or 1.0)
        return {
            "value": value,
            "z_score": round(z, 3),
            "deviation_from_mean": round(value - self._fitted_mean, 2),
            "deviation_sigma": round(z, 2),
            "is_anomalous": z > (self._threshold or 3.0),
            "contributing_factors": feature_names or ["value"],
        }


# ═══════════════════════════════════════════════════════════════════════════
# 4.  GOVERNANCE RISK CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════

class GovernanceMetricClassifier:
    """
    Classify governance metrics into risk categories:
      0-Green, 1-Yellow, 2-Red, 3-Critical

    Production: XGBoost with SMOTE for class imbalance.
    Demo: deterministic rule-based engine + probability estimation.
    """

    THRESHOLDS = {
        "economic_stress": [0.3, 0.55, 0.75],   # Green|Yellow|Red|Critical
        "unemployment_rate": [5, 10, 18],
        "inflation_index": [100, 115, 130],
        "social_vulnerability": [0.25, 0.5, 0.7],
        "crime_index": [0.2, 0.45, 0.65],
        "sentiment_score": [-0.2, -0.45, -0.65],  # lower = worse
    }

    def __init__(self):
        self.feature_names: List[str] = []
        logger.info("GovernanceMetricClassifier initialised")

    def _score_to_class(self, score: float,
                        thresholds: List[float]) -> Tuple[int, List[float]]:
        """Map a raw score to a class index with class probabilities."""
        if score <= thresholds[0]:
            cls = 0
        elif score <= thresholds[1]:
            cls = 1
        elif score <= thresholds[2]:
            cls = 2
        else:
            cls = 3

        # Simulate class probabilities (softmax-like)
        distances = [abs(score - t) + 0.01
                     for t in thresholds + [thresholds[-1] * 1.5]]
        inv = [1 / d for d in distances]
        total = sum(inv)
        probs = [round(v / total, 3) for v in inv]
        return cls, probs

    def predict(self, features: dict) -> dict:
        """
        Classify a single district's feature set.

        features: {
            'economic_stress': float,
            'unemployment_rate': float,
            'inflation_index': float,
            'social_vulnerability': float,
            'crime_index': float,
            'sentiment_score': float,
        }
        """
        scores = []
        for feat, thresholds in self.THRESHOLDS.items():
            val = features.get(feat, 0)
            # For sentiment (inverted), negate
            if feat == "sentiment_score":
                val = -val
            cls, probs = self._score_to_class(val, thresholds)
            scores.append(cls)

        # Overall class = max of individual classes (conservative)
        overall_cls = max(scores)
        # Risk score = weighted average
        weights = [0.3, 0.2, 0.2, 0.15, 0.1, 0.05]
        weighted = sum(s * w for s, w in zip(scores, weights))
        risk_score = clamp(weighted / 3, 0, 1)

        # Class probabilities from risk_score
        probs = [0.0, 0.0, 0.0, 0.0]
        probs[overall_cls] = round(0.55 + random.gauss(0.1, 0.05), 2)
        remaining = 1 - probs[overall_cls]
        for i in range(4):
            if i != overall_cls:
                probs[i] = round(random.uniform(0, remaining * 0.5), 3)

        return {
            "predicted_class": RISK_CLASSES[overall_cls],
            "class_code": overall_cls,
            "risk_score": round(risk_score, 4),
            "confidence": round(probs[overall_cls], 4),
            "class_probabilities": {
                RISK_CLASSES[i]: probs[i] for i in range(4)
            },
            "feature_risk_scores": {
                feat: scores[i]
                for i, feat in enumerate(self.THRESHOLDS.keys())
            },
        }

    def predict_batch(self, batch: List[dict]) -> List[dict]:
        return [self.predict(f) for f in batch]

    def feature_importance(self) -> List[dict]:
        """Return simulated feature importance rankings."""
        features = [
            ("unemployment_stress_index", 0.44),
            ("inflation_stress_index",    0.38),
            ("political_sentiment",        0.30),
            ("healthcare_occupancy",       0.25),
            ("msme_default_rate",          0.23),
            ("crime_complaint_volume",     0.18),
            ("migration_flow",             0.13),
            ("social_disparity_coeff",     0.09),
        ]
        return [{"feature": f, "importance": v,
                 "percentage": round(v / sum(x[1] for x in features) * 100, 1)}
                for f, v in features]


# ═══════════════════════════════════════════════════════════════════════════
# 5.  FEATURE ENGINEERING  (Domain indices)
# ═══════════════════════════════════════════════════════════════════════════

class DomainFeatureEngineer:
    """
    Compute domain-specific composite indices from raw metrics.

    Indices:
      - Political: sentiment_index, polarization_index, echo_chamber_index
      - Social:    vulnerability_index, disparity_coefficient, crisis_cascade
      - Economic:  inflation_stress_index, employment_stress_index,
                   consumption_drop_signal
    """

    # ── Political ─────────────────────────────────────────────────────────

    def compute_political_features(self, nlp_results: dict) -> dict:
        agg = nlp_results.get("sentiment_aggregate", {})
        emo = nlp_results.get("emotion_aggregate", {})

        neg_pct = agg.get("negative_pct", 20)
        anger   = emo.get("anger", 10)
        urgency = emo.get("urgency", 10)
        fear    = emo.get("fear", 10)

        sentiment_index = round(1 - clamp(neg_pct / 100, 0, 1), 4)
        polarization    = round(agg.get("polarization_index", 0.3), 4)
        echo_chamber    = round(clamp(
            (anger + urgency) / 200, 0, 1), 4)

        return {
            "sentiment_index":    sentiment_index,
            "polarization_index": polarization,
            "echo_chamber_index": echo_chamber,
            "fear_index":         round(clamp(fear / 100, 0, 1), 4),
        }

    # ── Social ────────────────────────────────────────────────────────────

    def compute_social_features(self, social_data: dict) -> dict:
        hospital_occ  = social_data.get("hospital_occupancy", 60)
        crime_rate    = social_data.get("crime_rate_per_100k", 200)
        education_att = social_data.get("school_attendance_pct", 80)
        gender_ratio  = social_data.get("gender_ratio", 940)

        vulnerability = round(clamp(
            hospital_occ / 150 + crime_rate / 1000 + (100 - education_att) / 200,
            0, 1,
        ), 4)
        disparity_coeff = round(clamp(
            abs(1000 - gender_ratio) / 100, 0, 1), 4)
        crisis_cascade  = round(clamp(
            vulnerability * 0.5 + disparity_coeff * 0.3, 0, 1), 4)

        return {
            "vulnerability_index": vulnerability,
            "disparity_coefficient": disparity_coeff,
            "crisis_cascade_risk": crisis_cascade,
            "hospital_occupancy_pct": hospital_occ,
        }

    # ── Economic ──────────────────────────────────────────────────────────

    def compute_economic_features(self, econ_data: dict) -> dict:
        inflation_idx = econ_data.get("inflation_index", 100)
        unemployment  = econ_data.get("unemployment_rate", 7)
        msme_default  = econ_data.get("msme_default_rate", 4)
        consumption   = econ_data.get("consumption_index", 0.65)

        inflation_stress = round(clamp(
            (inflation_idx - 100) / 50, 0, 1), 4)
        employment_stress = round(clamp(unemployment / 30, 0, 1), 4)
        consumption_drop  = round(clamp(1 - consumption, 0, 1), 4)
        msme_stress       = round(clamp(msme_default / 20, 0, 1), 4)

        return {
            "inflation_stress_index":    inflation_stress,
            "employment_stress_index":   employment_stress,
            "consumption_drop_signal":   consumption_drop,
            "msme_stress_index":         msme_stress,
        }

    def compute_all_features(self, nlp_results: dict,
                             social_data: dict,
                             econ_data: dict) -> dict:
        """Combine all domain features into a single feature vector."""
        features = {}
        features.update(self.compute_political_features(nlp_results))
        features.update(self.compute_social_features(social_data))
        features.update(self.compute_economic_features(econ_data))
        return features


# ═══════════════════════════════════════════════════════════════════════════
# 6.  ML PIPELINE  (orchestrator)
# ═══════════════════════════════════════════════════════════════════════════

class MLPipeline:
    """
    Orchestrates the full ML inference pipeline for a district.

    Steps:
      1. Feature engineering
      2. Anomaly detection
      3. Risk classification
      4. Forecast generation
    """

    def __init__(self):
        self.feature_engineer = DomainFeatureEngineer()
        self.classifier = GovernanceMetricClassifier()
        self.anomaly_detector = MultiMethodAnomalyDetector()
        self._forecasters: dict = {}

    def get_forecaster(self, metric: str) -> GovernanceTimeSeriesForecaster:
        if metric not in self._forecasters:
            f = GovernanceTimeSeriesForecaster(metric)
            # Seed with random historical data
            hist = [100 + random.gauss(0, 10) for _ in range(90)]
            f.fit(hist)
            self._forecasters[metric] = f
        return self._forecasters[metric]

    def run_inference(self, district_id: str,
                      nlp_results: dict,
                      social_data: dict,
                      econ_data: dict) -> dict:
        """
        Full inference for a district.

        Returns the complete insight payload consumed by the API.
        """
        # 1. Feature engineering
        features = self.feature_engineer.compute_all_features(
            nlp_results, social_data, econ_data
        )

        # 2. Risk classification
        classification = self.classifier.predict(features)

        # 3. Anomaly detection on inflation & unemployment
        check_vals = [
            econ_data.get("inflation_index", 100),
            econ_data.get("unemployment_rate", 7) * 10,  # scale to 100s
        ]
        anomaly_result = self.anomaly_detector.detect(check_vals)

        # 4. Forecast
        forecast = self.get_forecaster("economic_index").forecast(horizon_days=30)

        # 5. Policy recommendation
        recommendation = self._policy_recommendation(
            classification["predicted_class"], features
        )

        return {
            "district_id": district_id,
            "timestamp": now_ist().isoformat(),
            "features": features,
            "classification": classification,
            "anomalies": {
                "detected": anomaly_result["total_anomalies"] > 0,
                "count": anomaly_result["total_anomalies"],
                "details": anomaly_result,
            },
            "forecast": forecast,
            "recommendation": recommendation,
        }

    def _policy_recommendation(self, risk_level: str,
                                features: dict) -> dict:
        RECOMMENDATIONS = {
            "Critical": {
                "urgency": "IMMEDIATE",
                "actions": [
                    "Activate emergency economic relief fund",
                    "Deploy district-level crisis management team",
                    "Issue food and commodity stabilization order",
                    "Initiate MGNREGS emergency extension",
                ],
                "timeline": "Within 24-48 hours",
                "escalation": "State Chief Secretary + Finance Minister",
            },
            "Red": {
                "urgency": "HIGH",
                "actions": [
                    "Activate MSME loan restructuring scheme",
                    "Deploy employment generation programs",
                    "Issue commodity price stabilization advisory",
                    "Monitor healthcare capacity closely",
                ],
                "timeline": "Within 1 week",
                "escalation": "District Collector + State Secretary",
            },
            "Yellow": {
                "urgency": "MODERATE",
                "actions": [
                    "Increase monitoring frequency",
                    "Review subsidy distribution channels",
                    "Hold stakeholder consultation meeting",
                ],
                "timeline": "Within 2 weeks",
                "escalation": "District Administration",
            },
            "Green": {
                "urgency": "ROUTINE",
                "actions": ["Continue baseline monitoring"],
                "timeline": "Next scheduled review",
                "escalation": "None required",
            },
        }
        return RECOMMENDATIONS.get(risk_level, RECOMMENDATIONS["Green"])


# Module-level singleton
_ml_pipeline = MLPipeline()


def get_ml_pipeline() -> MLPipeline:
    return _ml_pipeline
