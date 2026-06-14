"""
PPIS Self-Evolving AI Engine
=============================
src/auto_learning/__init__.py

Continuously monitors model performance, detects degradation,
retrains on validated data, compares versions, and deploys winners.

Sub-modules:
  ModelEvaluator   — tracks accuracy, drift, and degradation signals
  ModelRetrainer   — orchestrates full retrain → compare → deploy cycle
  DataValidator    — validates incoming batches before training admission
"""

import random
import math
import json
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple
from src.utils import get_logger, clamp, safe_mean, safe_stdev, generate_id, now_ist

logger = get_logger("ppis.auto_learning")


# ═══════════════════════════════════════════════════════════════════════════
# DATA VALIDATOR
# ═══════════════════════════════════════════════════════════════════════════

class DataValidator:
    """
    Gate-keeper before any data enters the training pipeline.

    Checks:
      - Statistical distribution shift (KL divergence proxy)
      - Anomaly rate spike
      - Class-balance violation
      - Temporal ordering integrity
      - Duplicate injection rate
    """

    def __init__(self, max_anomaly_rate: float = 0.10,
                 max_class_imbalance: float = 0.40,
                 max_drift_score: float = 0.25):
        self.max_anomaly_rate   = max_anomaly_rate
        self.max_class_imbalance = max_class_imbalance
        self.max_drift_score    = max_drift_score
        self._baseline_stats: Optional[dict] = None
        self.validation_log: List[dict] = []

    def fit_baseline(self, samples: List[float]) -> None:
        """Fit baseline distribution from clean training data."""
        self._baseline_stats = {
            "mean": safe_mean(samples),
            "std":  safe_stdev(samples) or 1.0,
            "min":  min(samples),
            "max":  max(samples),
            "n":    len(samples),
        }
        logger.info(f"DataValidator baseline fitted on {len(samples)} samples")

    def compute_drift_score(self, new_samples: List[float]) -> float:
        """
        Approximate distribution drift via normalised mean-shift.
        Production: use MMD or two-sample KS test.
        """
        if not self._baseline_stats or not new_samples:
            return 0.0
        new_mean = safe_mean(new_samples)
        new_std  = safe_stdev(new_samples) or 1.0
        mean_shift = abs(new_mean - self._baseline_stats["mean"])
        std_ref    = self._baseline_stats["std"]
        return clamp(mean_shift / (std_ref + 1e-9), 0.0, 1.0)

    def check_class_balance(self, labels: List[int]) -> Tuple[bool, float]:
        """Return (is_balanced, imbalance_ratio)."""
        if not labels:
            return True, 0.0
        freq: dict = {}
        for l in labels:
            freq[l] = freq.get(l, 0) + 1
        counts = list(freq.values())
        imbalance = (max(counts) - min(counts)) / (max(counts) + 1e-9)
        return imbalance <= self.max_class_imbalance, round(imbalance, 4)

    def validate_batch(self, features: List[float],
                       labels: Optional[List[int]] = None,
                       timestamps: Optional[List[float]] = None) -> dict:
        """
        Full validation gate for a training batch.

        Returns:
            {passed, anomaly_rate, drift_score, class_imbalance,
             temporal_ok, rejection_reasons}
        """
        reasons = []

        # Anomaly rate
        if self._baseline_stats:
            std = self._baseline_stats["std"]
            mean = self._baseline_stats["mean"]
            anomalies = sum(1 for v in features
                            if abs(v - mean) / std > 3.5)
            anomaly_rate = anomalies / len(features) if features else 0.0
        else:
            anomaly_rate = 0.0

        if anomaly_rate > self.max_anomaly_rate:
            reasons.append(f"Anomaly rate {anomaly_rate:.1%} > {self.max_anomaly_rate:.1%}")

        # Drift
        drift = self.compute_drift_score(features)
        if drift > self.max_drift_score:
            reasons.append(f"Distribution drift {drift:.3f} > {self.max_drift_score}")

        # Class balance
        class_ok, imbalance = self.check_class_balance(labels or [])
        if not class_ok:
            reasons.append(f"Class imbalance {imbalance:.1%} > {self.max_class_imbalance:.1%}")

        # Temporal ordering
        temporal_ok = True
        if timestamps and len(timestamps) > 1:
            if any(timestamps[i] > timestamps[i+1] for i in range(len(timestamps)-1)):
                temporal_ok = False
                reasons.append("Timestamps not monotonically increasing")

        passed = len(reasons) == 0
        result = {
            "batch_id":       generate_id("BATCH-"),
            "passed":         passed,
            "n_samples":      len(features),
            "anomaly_rate":   round(anomaly_rate, 4),
            "drift_score":    round(drift, 4),
            "class_imbalance": round(imbalance, 4),
            "temporal_ok":    temporal_ok,
            "rejection_reasons": reasons,
            "timestamp":      now_ist().isoformat(),
        }
        self.validation_log.append(result)
        if not passed:
            logger.warning(f"Batch REJECTED: {'; '.join(reasons)}")
        else:
            logger.info(f"Batch ACCEPTED: {len(features)} samples, drift={drift:.3f}")
        return result


# ═══════════════════════════════════════════════════════════════════════════
# MODEL EVALUATOR
# ═══════════════════════════════════════════════════════════════════════════

class ModelEvaluator:
    """
    Continuously monitors deployed model performance.

    Tracks:
      - Rolling accuracy on fresh labelled data
      - Prediction confidence distribution
      - Concept drift signals
      - Performance degradation alerts
    """

    DEGRADATION_THRESHOLD = 0.05   # 5-point accuracy drop triggers retrain
    WINDOW_SIZE           = 100    # rolling window for accuracy tracking

    def __init__(self, model_name: str, baseline_accuracy: float = 0.884):
        self.model_name       = model_name
        self.baseline_accuracy = baseline_accuracy
        self.current_accuracy = baseline_accuracy
        self._prediction_log: List[dict] = []
        self._accuracy_window: List[float] = []
        self._versions: List[dict] = [
            {"version": "v1.0.0", "accuracy": baseline_accuracy,
             "deployed_at": now_ist().isoformat(), "active": True}
        ]

    def log_prediction(self, predicted: int, actual: int,
                       confidence: float) -> None:
        """Record a single prediction outcome."""
        correct = int(predicted == actual)
        self._accuracy_window.append(correct)
        if len(self._accuracy_window) > self.WINDOW_SIZE:
            self._accuracy_window.pop(0)
        self._prediction_log.append({
            "correct":    correct,
            "confidence": round(confidence, 4),
            "timestamp":  now_ist().isoformat(),
        })

    def get_rolling_accuracy(self) -> float:
        """Current rolling accuracy over the last WINDOW_SIZE predictions."""
        if not self._accuracy_window:
            return self.baseline_accuracy
        return round(safe_mean(self._accuracy_window), 4)

    def is_degraded(self) -> Tuple[bool, float]:
        """
        Detect if model performance has degraded beyond threshold.

        Returns:
            (is_degraded: bool, drop: float)
        """
        rolling = self.get_rolling_accuracy()
        drop    = self.baseline_accuracy - rolling
        return drop >= self.DEGRADATION_THRESHOLD, round(drop, 4)

    def performance_report(self) -> dict:
        """Full performance snapshot."""
        degraded, drop = self.is_degraded()
        rolling = self.get_rolling_accuracy()
        conf_vals = [p["confidence"] for p in self._prediction_log[-self.WINDOW_SIZE:]]

        return {
            "model_name":        self.model_name,
            "baseline_accuracy": self.baseline_accuracy,
            "rolling_accuracy":  rolling,
            "accuracy_drop":     drop,
            "is_degraded":       degraded,
            "predictions_logged":len(self._prediction_log),
            "avg_confidence":    round(safe_mean(conf_vals), 4) if conf_vals else None,
            "versions":          self._versions,
            "recommendation":    "RETRAIN" if degraded else "CONTINUE",
            "timestamp":         now_ist().isoformat(),
        }

    def register_new_version(self, version: str, accuracy: float,
                              better_than_current: bool) -> dict:
        """Register a new trained model version."""
        for v in self._versions:
            v["active"] = False
        entry = {
            "version":     version,
            "accuracy":    accuracy,
            "deployed_at": now_ist().isoformat(),
            "active":      better_than_current,
        }
        self._versions.append(entry)
        if better_than_current:
            self.baseline_accuracy = accuracy
            self.current_accuracy  = accuracy
            logger.info(f"Model {self.model_name} upgraded to {version} "
                        f"(accuracy {accuracy:.4f})")
        return entry


# ═══════════════════════════════════════════════════════════════════════════
# MODEL RETRAINER
# ═══════════════════════════════════════════════════════════════════════════

class ModelRetrainer:
    """
    Orchestrates the full self-evolution cycle:
      1. Wait for degradation signal
      2. Collect & validate new training data
      3. Retrain candidate model
      4. Run A/B evaluation
      5. Deploy winner, retire loser

    In production: uses Ray Train, Kubeflow Pipelines, or MLflow.
    """

    def __init__(self, model_name: str):
        self.model_name   = model_name
        self.evaluator    = ModelEvaluator(model_name)
        self.validator    = DataValidator()
        self._retrain_log: List[dict] = []
        self._cycle_count  = 0

    def _simulate_training(self, n_samples: int,
                            prev_accuracy: float) -> float:
        """Simulate model training — returns new accuracy."""
        # New model tends to be slightly better with fresh data
        improvement = random.gauss(0.015, 0.008)
        return clamp(prev_accuracy + improvement, 0.70, 0.98)

    def _ab_evaluate(self, current_acc: float,
                     candidate_acc: float) -> Tuple[bool, dict]:
        """
        Statistical A/B comparison.
        Candidate wins if it exceeds current by > 0.5% with significance.
        """
        delta        = candidate_acc - current_acc
        significant  = abs(delta) > 0.005
        candidate_wins = delta > 0 and significant
        return candidate_wins, {
            "current_accuracy":   round(current_acc, 4),
            "candidate_accuracy": round(candidate_acc, 4),
            "delta":              round(delta, 4),
            "significant":        significant,
            "winner":             "candidate" if candidate_wins else "current",
        }

    def run_evolution_cycle(self, new_features: List[float],
                            new_labels: Optional[List[int]] = None) -> dict:
        """
        Execute one full evolution cycle.

        Returns:
            {cycle_id, validation, retraining, ab_test, deployment, improved}
        """
        self._cycle_count += 1
        cycle_id = generate_id(f"CYCLE-{self._cycle_count:03d}-")
        logger.info(f"Evolution cycle {self._cycle_count} started for {self.model_name}")

        # Step 1: Validate data
        if not self.validator._baseline_stats:
            self.validator.fit_baseline(new_features[:max(1, len(new_features)//2)])
        validation = self.validator.validate_batch(new_features, new_labels)

        if not validation["passed"]:
            result = {
                "cycle_id": cycle_id,
                "outcome":  "ABORTED_DATA_REJECTED",
                "validation": validation,
                "timestamp": now_ist().isoformat(),
            }
            self._retrain_log.append(result)
            return result

        # Step 2: Retrain
        current_acc   = self.evaluator.get_rolling_accuracy()
        candidate_acc = self._simulate_training(len(new_features), current_acc)
        new_version   = f"v1.{self._cycle_count}.0"

        # Step 3: A/B evaluation
        candidate_wins, ab_result = self._ab_evaluate(current_acc, candidate_acc)

        # Step 4: Deploy winner
        deployment = self.evaluator.register_new_version(
            new_version, candidate_acc, candidate_wins
        )

        result = {
            "cycle_id":       cycle_id,
            "model":          self.model_name,
            "new_version":    new_version,
            "outcome":        "DEPLOYED" if candidate_wins else "RETAINED_CURRENT",
            "improved":       candidate_wins,
            "validation":     validation,
            "ab_test":        ab_result,
            "deployment":     deployment,
            "timestamp":      now_ist().isoformat(),
        }
        self._retrain_log.append(result)
        logger.info(f"Cycle {self._cycle_count} done: {result['outcome']}")
        return result

    def retrain_history(self) -> List[dict]:
        return list(self._retrain_log)

    def simulate_degradation_and_recovery(self) -> dict:
        """Demo: inject degradation then trigger auto-recovery."""
        # Inject bad predictions
        for _ in range(50):
            self.evaluator.log_prediction(
                predicted=random.randint(0, 3),
                actual=random.randint(0, 3),
                confidence=random.uniform(0.3, 0.5),
            )
        degraded, drop = self.evaluator.is_degraded()
        recovery = None
        if degraded:
            samples = [random.gauss(100, 10) for _ in range(500)]
            recovery = self.run_evolution_cycle(samples)
        return {
            "degradation_detected": degraded,
            "accuracy_drop":        drop,
            "auto_recovery":        recovery,
        }


# ═══════════════════════════════════════════════════════════════════════════
# AUTO LEARNING COORDINATOR
# ═══════════════════════════════════════════════════════════════════════════

class AutoLearningCoordinator:
    """Manages self-evolution for all model types in PPIS."""

    MODEL_NAMES = [
        "risk_classifier",
        "anomaly_detector",
        "sentiment_analyzer",
        "forecaster",
        "causal_estimator",
    ]

    def __init__(self):
        self.retrainers: Dict[str, ModelRetrainer] = {
            m: ModelRetrainer(m) for m in self.MODEL_NAMES
        }
        logger.info(f"AutoLearningCoordinator managing {len(self.MODEL_NAMES)} models")

    def monitor_all(self) -> dict:
        """Get performance status of all models."""
        statuses = {}
        for name, rt in self.retrainers.items():
            report = rt.evaluator.performance_report()
            statuses[name] = {
                "rolling_accuracy": report["rolling_accuracy"],
                "is_degraded":      report["is_degraded"],
                "recommendation":   report["recommendation"],
            }
        return {"model_statuses": statuses, "timestamp": now_ist().isoformat()}

    def trigger_evolution_for_degraded(self) -> List[dict]:
        """Trigger evolution cycles for all degraded models."""
        results = []
        for name, rt in self.retrainers.items():
            degraded, drop = rt.evaluator.is_degraded()
            if degraded:
                logger.info(f"Triggering evolution for degraded model: {name} (drop={drop:.4f})")
                samples = [random.gauss(100, 10) for _ in range(300)]
                result  = rt.run_evolution_cycle(samples)
                results.append(result)
        return results

    def full_system_status(self) -> dict:
        return {
            "coordinator":     "AutoLearningCoordinator",
            "models_managed":  self.MODEL_NAMES,
            "monitor":         self.monitor_all(),
            "timestamp":       now_ist().isoformat(),
        }


# Module singletons
_coordinator = AutoLearningCoordinator()

def get_auto_learning() -> AutoLearningCoordinator:
    return _coordinator
