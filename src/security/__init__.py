"""
PPIS Data Poisoning Detection Engine
======================================
src/security/__init__.py

Defends the training pipeline against adversarial data injection.

Techniques:
  1. Statistical anomaly detection  (Z-score, Isolation Forest proxy, LOF proxy)
  2. Model ensemble disagreement    (high variance = suspicious label)
  3. Dataset distribution monitoring (drift-based fingerprinting)
  4. Data fingerprinting            (hash-based duplicate/replay detection)
"""

import random
import math
import hashlib
import json
from typing import List, Dict, Optional, Tuple
from src.utils import get_logger, clamp, safe_mean, safe_stdev, percentile, generate_id, now_ist

logger = get_logger("ppis.security")


# ═══════════════════════════════════════════════════════════════════════════
# 1.  STATISTICAL ANOMALY DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

class StatisticalAnomalyDetector:
    """
    Three-method statistical poison detection.

    Methods:
      - Z-score         : flag values > z_threshold sigma from mean
      - Isolation score  : rank-based isolation proxy (no sklearn required)
      - LOF proxy       : local reachability density via k-nearest distances
    """

    def __init__(self, z_threshold: float = 3.5,
                 contamination: float = 0.05):
        self.z_threshold   = z_threshold
        self.contamination = contamination
        self._fitted_mean: float  = 0.0
        self._fitted_std:  float  = 1.0
        self._fitted_n:    int    = 0
        self._sorted_train: List[float] = []

    def fit(self, clean_data: List[float]) -> "StatisticalAnomalyDetector":
        self._fitted_mean   = safe_mean(clean_data)
        self._fitted_std    = safe_stdev(clean_data) or 1.0
        self._fitted_n      = len(clean_data)
        self._sorted_train  = sorted(clean_data)
        logger.info(f"StatisticalAnomalyDetector fitted: "
                    f"mean={self._fitted_mean:.2f}, std={self._fitted_std:.2f}")
        return self

    def z_scores(self, data: List[float]) -> List[float]:
        return [abs(x - self._fitted_mean) / self._fitted_std for x in data]

    def isolation_scores(self, data: List[float]) -> List[float]:
        """
        Proxy isolation score: percentile rank distance from median.
        Extreme percentile ranks ≈ easy to isolate.
        """
        if not self._sorted_train:
            return [0.0] * len(data)
        n = len(self._sorted_train)
        scores = []
        for x in data:
            # Binary search rank
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi) // 2
                if self._sorted_train[mid] < x:
                    lo = mid + 1
                else:
                    hi = mid
            rank = lo / n  # [0,1]
            # Distance from centre
            scores.append(2 * abs(rank - 0.5))
        return scores

    def lof_scores(self, data: List[float], k: int = 5) -> List[float]:
        """
        Local Outlier Factor proxy for 1-D data using nearest-neighbour distances.
        """
        combined = self._sorted_train + data
        scores = []
        for xi in data:
            dists = sorted(abs(xi - xj) for xj in combined if xj != xi)
            k_dist = dists[min(k-1, len(dists)-1)] if dists else 0
            # Normalise
            scores.append(clamp(k_dist / (self._fitted_std + 1e-9), 0, 10))
        return scores

    def detect(self, data: List[float]) -> dict:
        """Ensemble poison detection."""
        z    = self.z_scores(data)
        iso  = self.isolation_scores(data)
        lof  = self.lof_scores(data)

        flags = []
        for i, (zi, ii, li) in enumerate(zip(z, iso, lof)):
            votes = sum([zi > self.z_threshold, ii > 0.85, li > 3.0])
            flags.append({
                "index":           i,
                "value":           round(data[i], 4),
                "z_score":         round(zi, 3),
                "isolation_score": round(ii, 3),
                "lof_score":       round(li, 3),
                "votes":           votes,
                "is_poisoned":     votes >= 2,
            })

        poisoned_indices = [f["index"] for f in flags if f["is_poisoned"]]
        poison_rate      = len(poisoned_indices) / len(data) if data else 0.0

        return {
            "n_samples":        len(data),
            "poisoned_count":   len(poisoned_indices),
            "poison_rate":      round(poison_rate, 4),
            "poisoned_indices": poisoned_indices[:20],  # cap output
            "details":          flags[:50],
            "alert":            poison_rate > self.contamination,
        }


# ═══════════════════════════════════════════════════════════════════════════
# 2.  ENSEMBLE DISAGREEMENT DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

class EnsembleDisagreementDetector:
    """
    Use prediction variance across an ensemble of models as a poison signal.

    Poisoned samples tend to cause high variance (disagreement) among
    ensemble members because they lie outside the clean data manifold.
    """

    N_MODELS = 5

    def __init__(self, disagreement_threshold: float = 0.6):
        self.threshold = disagreement_threshold
        # Simulate 5 diverse model weights
        self._model_biases = [random.gauss(0, 0.05) for _ in range(self.N_MODELS)]

    def _predict_single(self, value: float, bias: float) -> int:
        """Single model prediction (0-3 risk class)."""
        score = clamp((value - 80) / 60 + bias, 0, 1)
        if score < 0.25:  return 0
        if score < 0.50:  return 1
        if score < 0.75:  return 2
        return 3

    def disagreement_score(self, values: List[float]) -> List[dict]:
        """
        Compute per-sample disagreement score across ensemble.
        High disagreement (> threshold) = potential poisoning.
        """
        results = []
        for val in values:
            preds = [self._predict_single(val, b) for b in self._model_biases]
            # Disagreement = normalised variance of predictions
            p_mean = safe_mean(preds)
            p_var  = safe_mean([(p - p_mean)**2 for p in preds])
            score  = clamp(p_var / 2.25, 0, 1)  # max variance for 4 classes = 2.25
            results.append({
                "value":        round(val, 4),
                "predictions":  preds,
                "disagreement": round(score, 4),
                "is_suspicious": score > self.threshold,
            })
        return results

    def batch_analysis(self, values: List[float]) -> dict:
        details   = self.disagreement_score(values)
        suspicious = [d for d in details if d["is_suspicious"]]
        return {
            "n_samples":        len(values),
            "suspicious_count": len(suspicious),
            "suspicious_rate":  round(len(suspicious) / len(values), 4) if values else 0,
            "high_risk":        len(suspicious) / len(values) > 0.10 if values else False,
            "details":          details[:30],
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3.  DISTRIBUTION MONITOR
# ═══════════════════════════════════════════════════════════════════════════

class DistributionMonitor:
    """
    Continuously monitor dataset distribution for sudden shifts
    that could indicate data poisoning campaigns.

    Tracks: mean shift, variance inflation, skewness change,
            class-frequency manipulation.
    """

    def __init__(self, window: int = 500, alert_threshold: float = 0.30):
        self.window    = window
        self.threshold = alert_threshold
        self._history: List[dict] = []
        self._baseline: Optional[dict] = None

    def _compute_stats(self, values: List[float]) -> dict:
        if not values:
            return {}
        n    = len(values)
        mean = safe_mean(values)
        std  = safe_stdev(values) or 1e-9
        # Skewness approximation
        skew = safe_mean([(v - mean)**3 for v in values]) / std**3
        return {"mean": round(mean, 4), "std": round(std, 4),
                "skew": round(skew, 4), "n": n}

    def set_baseline(self, values: List[float]) -> None:
        self._baseline = self._compute_stats(values)
        logger.info(f"DistributionMonitor baseline set: {self._baseline}")

    def check_window(self, values: List[float]) -> dict:
        current = self._compute_stats(values)
        if not self._baseline:
            self.set_baseline(values)
            return {**current, "drift": 0.0, "alert": False}

        drift_mean = abs(current["mean"] - self._baseline["mean"]) / (self._baseline["std"] + 1e-9)
        drift_std  = abs(current["std"]  - self._baseline["std"])  / (self._baseline["std"] + 1e-9)
        drift_skew = abs(current.get("skew", 0) - self._baseline.get("skew", 0))

        composite_drift = clamp((drift_mean * 0.5 + drift_std * 0.3 + drift_skew * 0.2), 0, 1)
        alert           = composite_drift > self.threshold

        record = {
            **current,
            "drift_mean":       round(drift_mean, 4),
            "drift_std":        round(drift_std, 4),
            "drift_skew":       round(drift_skew, 4),
            "composite_drift":  round(composite_drift, 4),
            "alert":            alert,
            "timestamp":        now_ist().isoformat(),
        }
        self._history.append(record)
        if alert:
            logger.warning(f"Distribution shift detected: composite_drift={composite_drift:.3f}")
        return record

    def trend_analysis(self, n: int = 10) -> dict:
        recent = self._history[-n:]
        if not recent:
            return {"trend": "stable", "drift_trend": []}
        drifts = [r["composite_drift"] for r in recent]
        avg_drift = safe_mean(drifts)
        increasing = len(drifts) > 2 and drifts[-1] > drifts[0] * 1.2
        return {
            "trend":        "INCREASING" if increasing else "STABLE",
            "avg_drift":    round(avg_drift, 4),
            "drift_series": drifts,
            "alert_count":  sum(1 for r in recent if r["alert"]),
        }


# ═══════════════════════════════════════════════════════════════════════════
# 4.  DATA FINGERPRINTER
# ═══════════════════════════════════════════════════════════════════════════

class DataFingerprinter:
    """
    Hash-based fingerprinting to detect:
      - Exact duplicate injection
      - Replay attacks
      - Label flipping (same features, different label)
    """

    def __init__(self):
        self._seen_hashes: Dict[str, dict] = {}
        self._replay_log: List[dict] = []

    def _hash_sample(self, features: List[float],
                     label: Optional[int] = None) -> str:
        """SHA256 fingerprint of a (features, label) tuple."""
        payload = json.dumps({"f": [round(v, 3) for v in features],
                              "l": label}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def register(self, features: List[float],
                 label: Optional[int] = None,
                 source: str = "unknown") -> dict:
        """Register a sample and check for replay/duplicate."""
        h = self._hash_sample(features, label)
        # Check feature hash without label (for label-flip detection)
        feat_h = self._hash_sample(features, None)

        is_replay     = h in self._seen_hashes
        is_label_flip = (feat_h in {self._hash_sample(list(v["features"]), None)
                                    for v in self._seen_hashes.values()
                                    if v.get("label") != label
                                    and len(features) == len(v.get("features", []))})

        if not is_replay:
            self._seen_hashes[h] = {
                "hash":       h,
                "label":      label,
                "features":   features[:5],  # store summary only
                "source":     source,
                "seen_at":    now_ist().isoformat(),
            }

        result = {
            "hash":          h,
            "is_replay":     is_replay,
            "is_label_flip": is_label_flip,
            "suspicious":    is_replay or is_label_flip,
        }
        if is_replay:
            self._replay_log.append({"hash": h, "ts": now_ist().isoformat()})
        return result

    def batch_fingerprint(self, batch: List[Tuple[List[float], Optional[int]]],
                          source: str = "unknown") -> dict:
        results  = [self.register(f, l, source) for f, l in batch]
        replays  = sum(1 for r in results if r["is_replay"])
        flips    = sum(1 for r in results if r["is_label_flip"])
        return {
            "n_samples":    len(batch),
            "replay_count": replays,
            "flip_count":   flips,
            "replay_rate":  round(replays / len(batch), 4) if batch else 0,
            "alert":        replays > 0 or flips > 0,
            "details":      results[:20],
        }


# ═══════════════════════════════════════════════════════════════════════════
# 5.  DATA POISONING DETECTOR  (master orchestrator)
# ═══════════════════════════════════════════════════════════════════════════

class DataPoisoningDetector:
    """
    Master security gate that runs all four detection methods in parallel
    and issues a consolidated threat assessment.

    Threat levels:
      LOW     — no signals above threshold
      MEDIUM  — 1 method flagging
      HIGH    — 2 methods flagging
      CRITICAL — 3+ methods flagging → block batch automatically
    """

    def __init__(self):
        self.statistical   = StatisticalAnomalyDetector()
        self.ensemble      = EnsembleDisagreementDetector()
        self.distribution  = DistributionMonitor()
        self.fingerprinter = DataFingerprinter()
        self._incident_log: List[dict] = []
        logger.info("DataPoisoningDetector initialised (4 methods active)")

    def fit_clean_baseline(self, clean_values: List[float]) -> None:
        """Fit all detectors on a known-clean dataset."""
        self.statistical.fit(clean_values)
        self.distribution.set_baseline(clean_values)
        logger.info("Poison detector baseline fitted on clean data")

    def analyse_batch(self, values: List[float],
                      labels: Optional[List[int]] = None,
                      source: str = "unknown") -> dict:
        """
        Run full poisoning analysis on a data batch.

        Returns consolidated threat report.
        """
        # Method 1: Statistical
        stat_result = self.statistical.detect(values)

        # Method 2: Ensemble disagreement
        ens_result = self.ensemble.batch_analysis(values)

        # Method 3: Distribution monitoring
        dist_result = self.distribution.check_window(values)

        # Method 4: Fingerprinting
        batch_pairs = [(list(v), labels[i] if labels else None)
                       for i, v in enumerate([[x] for x in values])]
        fp_result  = self.fingerprinter.batch_fingerprint(batch_pairs, source)

        # Consolidate
        signals = sum([
            stat_result["alert"],
            ens_result["high_risk"],
            dist_result["alert"],
            fp_result["alert"],
        ])

        threat_level = (
            "CRITICAL" if signals >= 3 else
            "HIGH"     if signals == 2 else
            "MEDIUM"   if signals == 1 else
            "LOW"
        )
        block = signals >= 3

        incident = {
            "incident_id":    generate_id("INC-"),
            "source":         source,
            "n_samples":      len(values),
            "threat_level":   threat_level,
            "signals_fired":  signals,
            "blocked":        block,
            "statistical":    stat_result,
            "ensemble":       ens_result,
            "distribution":   dist_result,
            "fingerprint":    fp_result,
            "timestamp":      now_ist().isoformat(),
        }
        self._incident_log.append({
            "incident_id":  incident["incident_id"],
            "threat_level": threat_level,
            "blocked":      block,
            "timestamp":    incident["timestamp"],
        })

        if block:
            logger.warning(f"BATCH BLOCKED — threat level CRITICAL, source={source}")
        elif threat_level != "LOW":
            logger.warning(f"Poisoning signal: threat={threat_level}, "
                           f"signals={signals}, source={source}")
        return incident

    def incident_summary(self) -> dict:
        if not self._incident_log:
            return {"total_incidents": 0}
        by_level: dict = {}
        for inc in self._incident_log:
            lvl = inc["threat_level"]
            by_level[lvl] = by_level.get(lvl, 0) + 1
        return {
            "total_incidents":     len(self._incident_log),
            "by_threat_level":     by_level,
            "blocked_count":       sum(1 for i in self._incident_log if i["blocked"]),
            "recent_incidents":    self._incident_log[-5:],
        }


# Module singleton
_detector = DataPoisoningDetector()

def get_poison_detector() -> DataPoisoningDetector:
    return _detector
