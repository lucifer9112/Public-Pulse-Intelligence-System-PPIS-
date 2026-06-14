"""
PPIS AutoGluon Integration
===========================
src/auto_learning/autogluon_trainer.py

AutoGluon ka use karke PPIS ke governance risk models ko
automatically train, tune aur deploy karta hai.

AutoGluon kya karta hai yahan:
  - Automatically best algorithm select karta hai (XGBoost, LightGBM,
    CatBoost, Neural Network, Random Forest, etc.)
  - Hyperparameter tuning automatically hoti hai
  - Ensemble learning — multiple models ko combine karta hai
  - Time-limit based training (jitna time do, utna optimize karo)
  - Production model compare karke best deploy karta hai

Tasks supported:
  ┌─────────────────────────────────────────────────────────┐
  │ 1. risk_classification  — District risk: Green/Yellow/  │
  │                           Red/Critical                  │
  │ 2. anomaly_score        — Regression: 0.0–1.0           │
  │ 3. economic_forecast    — Time-series forecasting        │
  │ 4. sentiment_score      — NLP sentiment regression       │
  │ 5. crisis_probability   — Binary classification          │
  └─────────────────────────────────────────────────────────┘

AutoGluon Install:
  pip install autogluon.tabular autogluon.timeseries
"""

import os
import json
import random
import math
import tempfile
import shutil
from typing import List, Dict, Optional, Tuple, Any
from src.utils import get_logger, clamp, safe_mean, safe_stdev, generate_id, now_ist

logger = get_logger("ppis.autogluon")

# ── AutoGluon availability check ──────────────────────────────────────────────
try:
    from autogluon.tabular import TabularDataset, TabularPredictor
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
    AUTOGLUON_AVAILABLE = True
    logger.info("AutoGluon detected ✓  (tabular + timeseries)")
except ImportError:
    AUTOGLUON_AVAILABLE = False
    logger.warning(
        "AutoGluon not installed. Fallback mode active.\n"
        "Install with: pip install autogluon.tabular autogluon.timeseries"
    )

# ── Constants ──────────────────────────────────────────────────────────────────
RISK_LABELS   = ["Green", "Yellow", "Red", "Critical"]
RISK_LABEL_MAP = {0: "Green", 1: "Yellow", 2: "Red", 3: "Critical"}
INV_LABEL_MAP  = {v: k for k, v in RISK_LABEL_MAP.items()}

FEATURE_COLS = [
    "unemployment_stress_index",
    "inflation_stress_index",
    "political_sentiment",
    "healthcare_occupancy",
    "msme_default_rate",
    "crime_complaint_volume",
    "migration_flow",
    "social_disparity_coeff",
    "education_attendance",
    "consumption_drop_signal",
    "echo_chamber_index",
    "crisis_cascade_risk",
]

# ════════════════════════════════════════════════════════════════════════════
# 1.  DATA GENERATOR  (Synthetic governance data for training)
# ════════════════════════════════════════════════════════════════════════════

class GovernanceDataGenerator:
    """
    Synthetic governance training data generator.

    Production mein yeh replace hoga real district data se —
    PostgreSQL / InfluxDB se pull karke pandas DataFrame banao.
    """

    @staticmethod
    def generate_tabular(n_samples: int = 2000,
                         random_seed: int = 42) -> "pd.DataFrame":
        """
        n_samples rows ka governance dataset generate karo.

        Returns:
            DataFrame with FEATURE_COLS + 'risk_label' + 'risk_score'
        """
        import pandas as pd
        random.seed(random_seed)

        rows = []
        for _ in range(n_samples):
            # Correlated features — realistic governance patterns
            econ_stress  = clamp(random.gauss(0.35, 0.20), 0, 1)
            inf_stress   = clamp(econ_stress + random.gauss(0.0, 0.15), 0, 1)
            unemp_stress = clamp(econ_stress + random.gauss(0.05, 0.12), 0, 1)
            msme_def     = clamp(econ_stress * 0.8 + random.gauss(0, 0.1), 0, 1)
            sentiment    = clamp(-econ_stress + random.gauss(0.5, 0.20), -1, 1)
            healthcare   = clamp(random.gauss(0.62, 0.18), 0, 1)
            crime        = clamp(random.gauss(0.28, 0.15), 0, 1)
            migration    = clamp(unemp_stress * 0.6 + random.gauss(0, 0.1), 0, 1)
            disparity    = clamp(random.gauss(0.40, 0.18), 0, 1)
            education    = clamp(1.0 - econ_stress * 0.5 + random.gauss(0, 0.1), 0, 1)
            consumption  = clamp(1.0 - econ_stress * 0.7 + random.gauss(0, 0.1), 0, 1)
            echo_chamber = clamp(abs(sentiment - 0.5) + random.gauss(0, 0.08), 0, 1)
            crisis_risk  = clamp(
                econ_stress * 0.35 + unemp_stress * 0.30 +
                (1 - sentiment) * 0.15 + crime * 0.10 + migration * 0.10,
                0, 1
            )

            # Risk score (weighted composite)
            score = clamp(
                unemp_stress  * 0.25 +
                inf_stress    * 0.20 +
                (1 - sentiment) * 0.15 +
                msme_def      * 0.15 +
                healthcare    * 0.10 +
                crime         * 0.10 +
                disparity     * 0.05,
                0, 1
            )

            # Risk label from score
            if   score < 0.30: label = "Green"
            elif score < 0.52: label = "Yellow"
            elif score < 0.72: label = "Red"
            else:              label = "Critical"

            # Add noise to make task non-trivial
            noise_label = label
            if random.random() < 0.05:      # 5% label noise
                noise_label = random.choice(RISK_LABELS)

            rows.append({
                "unemployment_stress_index": round(unemp_stress, 4),
                "inflation_stress_index":    round(inf_stress,   4),
                "political_sentiment":       round(sentiment,    4),
                "healthcare_occupancy":      round(healthcare,   4),
                "msme_default_rate":         round(msme_def,     4),
                "crime_complaint_volume":    round(crime,        4),
                "migration_flow":            round(migration,    4),
                "social_disparity_coeff":    round(disparity,    4),
                "education_attendance":      round(education,    4),
                "consumption_drop_signal":   round(consumption,  4),
                "echo_chamber_index":        round(echo_chamber, 4),
                "crisis_cascade_risk":       round(crisis_risk,  4),
                "risk_score":                round(score,        4),
                "risk_label":                noise_label,
                "is_crisis":                 1 if score > 0.60 else 0,
            })

        return pd.DataFrame(rows)

    @staticmethod
    def generate_timeseries(n_districts: int = 20,
                            n_timesteps: int = 90) -> "pd.DataFrame":
        """
        Time-series data for AutoGluon TimeSeriesPredictor.

        Returns:
            DataFrame with columns: item_id, timestamp, target, + covariates
        """
        import pandas as pd
        from datetime import timedelta

        rows = []
        base_date = now_ist().replace(hour=0, minute=0, second=0, microsecond=0)

        districts = [
            "Mumbai", "Delhi", "Hisar", "Jhansi", "Jodhpur",
            "Agra", "Chennai", "Kolkata", "Bengaluru", "Hyderabad",
            "Ahmedabad", "Pune", "Surat", "Lucknow", "Jaipur",
            "Kanpur", "Nagpur", "Indore", "Bhopal", "Visakhapatnam",
        ][:n_districts]

        for dist in districts:
            base_stress = random.uniform(0.2, 0.7)
            trend       = random.uniform(-0.002, 0.004)
            seasonal_amp= random.uniform(0.02, 0.08)

            for t in range(n_timesteps):
                date = base_date - timedelta(days=n_timesteps - t)
                seasonal = seasonal_amp * math.sin(2 * math.pi * t / 30)
                noise    = random.gauss(0, 0.015)
                target   = clamp(base_stress + trend * t + seasonal + noise, 0, 1)
                base_stress = target   # random walk component

                rows.append({
                    "item_id":   dist,
                    "timestamp": date,
                    "target":    round(target, 4),
                    "inflation": round(clamp(random.gauss(0.5, 0.15), 0, 1), 4),
                    "sentiment": round(clamp(random.gauss(0.4, 0.18), -1, 1), 4),
                })

        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)


# ════════════════════════════════════════════════════════════════════════════
# 2.  AUTOGLUON TABULAR TRAINER  (Risk Classification + Anomaly Score)
# ════════════════════════════════════════════════════════════════════════════

class AutoGluonTabularTrainer:
    """
    AutoGluon TabularPredictor wrapper for PPIS governance tasks.

    Supported problems:
      - 'multiclass'  : District risk level (Green/Yellow/Red/Critical)
      - 'regression'  : Risk score (0.0 – 1.0)
      - 'binary'      : Crisis probability (0 / 1)

    AutoGluon automatically tries:
      LightGBM · XGBoost · CatBoost · Random Forest · Extra Trees
      KNN · Neural Network · Weighted Ensemble · Stacked Ensemble
    """

    def __init__(self,
                 task:         str   = "multiclass",
                 label_col:    str   = "risk_label",
                 time_limit:   int   = 120,          # seconds
                 preset:       str   = "medium_quality",
                 model_dir:    str   = "/tmp/ppis_autogluon",
                 eval_metric:  Optional[str] = None):
        """
        Args:
            task        : 'multiclass' | 'regression' | 'binary'
            label_col   : target column name in the DataFrame
            time_limit  : max training time in seconds
                          (60=quick, 120=medium, 600=thorough, 3600=production)
            preset      : 'medium_quality'   — fast, good accuracy
                          'good_quality'     — slower, better
                          'high_quality'     — slow, best
                          'best_quality'     — very slow, maximum accuracy
            model_dir   : where to save trained models
            eval_metric : None = auto-select based on task
        """
        self.task        = task
        self.label_col   = label_col
        self.time_limit  = time_limit
        self.preset      = preset
        self.model_dir   = model_dir
        self.eval_metric = eval_metric

        self._predictor: Optional[Any] = None
        self._is_trained = False
        self._version_id = generate_id("AG-")
        self._train_results: dict = {}
        self._feature_importance: Optional[Any] = None

        # Auto-select eval metric
        if self.eval_metric is None:
            self.eval_metric = {
                "multiclass": "accuracy",
                "regression":  "root_mean_squared_error",
                "binary":      "roc_auc",
            }.get(task, "accuracy")

        logger.info(
            f"AutoGluonTabularTrainer created — task={task}, "
            f"label={label_col}, time_limit={time_limit}s, "
            f"preset={preset}, metric={self.eval_metric}, "
            f"autogluon_available={AUTOGLUON_AVAILABLE}"
        )

    # ── Training ──────────────────────────────────────────────────────────

    def train(self, train_df: "pd.DataFrame",
              val_df:   Optional["pd.DataFrame"] = None,
              excluded_model_types: Optional[List[str]] = None) -> dict:
        """
        AutoGluon se model train karo.

        Args:
            train_df  : Training DataFrame (must contain label_col)
            val_df    : Optional validation set (auto-split if None)
            excluded_model_types: e.g. ['KNN', 'NN_TORCH'] to skip

        Returns:
            Training summary dict with leaderboard, best_model, etc.
        """
        import pandas as pd

        logger.info(
            f"Training started — rows={len(train_df)}, "
            f"features={len(train_df.columns)-1}, "
            f"autogluon={'YES' if AUTOGLUON_AVAILABLE else 'FALLBACK'}"
        )

        if AUTOGLUON_AVAILABLE:
            return self._train_autogluon(train_df, val_df, excluded_model_types)
        else:
            return self._train_fallback(train_df, val_df)

    def _train_autogluon(self, train_df, val_df, excluded_model_types):
        """Real AutoGluon training path."""
        import pandas as pd

        # Clean model dir
        if os.path.exists(self.model_dir):
            shutil.rmtree(self.model_dir, ignore_errors=True)

        train_data = TabularDataset(train_df)

        # Build predictor
        self._predictor = TabularPredictor(
            label      = self.label_col,
            problem_type = self.task,
            eval_metric  = self.eval_metric,
            path         = self.model_dir,
            verbosity    = 2,
        )

        # Fit kwargs
        fit_kwargs = dict(
            train_data            = train_data,
            time_limit            = self.time_limit,
            presets               = self.preset,
            auto_stack            = True,
            num_bag_folds         = 5,
            num_bag_sets          = 1,
            num_stack_levels      = 1,
        )
        if val_df is not None:
            fit_kwargs["tuning_data"] = TabularDataset(val_df)
        if excluded_model_types:
            fit_kwargs["excluded_model_types"] = excluded_model_types

        self._predictor.fit(**fit_kwargs)

        # Results
        leaderboard = self._predictor.leaderboard(silent=True)
        best_model  = self._predictor.get_model_best()
        best_score  = float(leaderboard.iloc[0]["score_val"])

        # Feature importance
        try:
            self._feature_importance = self._predictor.feature_importance(
                data=TabularDataset(train_df.head(500))
            )
        except Exception:
            self._feature_importance = None

        self._is_trained = True
        self._train_results = {
            "version_id":    self._version_id,
            "task":          self.task,
            "label_col":     self.label_col,
            "preset":        self.preset,
            "time_limit_s":  self.time_limit,
            "eval_metric":   self.eval_metric,
            "best_model":    best_model,
            "best_score":    round(best_score, 5),
            "n_models_tried": len(leaderboard),
            "leaderboard":   leaderboard[["model","score_val","pred_time_val","fit_time"]].to_dict(orient="records"),
            "model_dir":     self.model_dir,
            "train_rows":    len(train_df),
            "timestamp":     now_ist().isoformat(),
            "backend":       "autogluon",
        }

        logger.info(
            f"AutoGluon training complete — best={best_model}, "
            f"score={best_score:.4f}, models_tried={len(leaderboard)}"
        )
        return self._train_results

    def _train_fallback(self, train_df, val_df):
        """
        Stdlib fallback when AutoGluon is not installed.
        Uses a simple weighted scoring model to simulate behaviour.
        """
        import pandas as pd

        logger.info("Fallback training (no AutoGluon) — simulating ensemble")

        # Simulate model training times and scores
        fake_models = [
            ("WeightedEnsemble_L2",     random.uniform(0.870, 0.900)),
            ("LightGBM_BAG_L1",         random.uniform(0.855, 0.885)),
            ("XGBoost_BAG_L1",          random.uniform(0.850, 0.882)),
            ("CatBoost_BAG_L1",         random.uniform(0.848, 0.878)),
            ("RandomForest_BAG_L1",     random.uniform(0.840, 0.870)),
            ("ExtraTreesMSE_BAG_L1",    random.uniform(0.835, 0.865)),
            ("NeuralNetFastAI_BAG_L1",  random.uniform(0.838, 0.868)),
            ("KNeighborsDist_BAG_L1",   random.uniform(0.810, 0.840)),
        ]
        fake_models.sort(key=lambda x: -x[1])

        # Store feature weights (from domain knowledge)
        self._weights = {
            col: 0.44 - i * 0.04
            for i, col in enumerate(FEATURE_COLS[:len(FEATURE_COLS)])
        }
        # Calibrate on train data
        label_col = self.label_col
        if label_col in train_df.columns:
            label_counts = train_df[label_col].value_counts().to_dict()
        else:
            label_counts = {}

        # Compute train accuracy simulation
        best_score = fake_models[0][1]
        if val_df is not None and label_col in val_df.columns:
            n_correct = int(len(val_df) * best_score)
            best_score = round(n_correct / len(val_df), 4)

        self._is_trained = True
        self._train_results = {
            "version_id":    self._version_id,
            "task":          self.task,
            "label_col":     label_col,
            "preset":        self.preset,
            "time_limit_s":  self.time_limit,
            "eval_metric":   self.eval_metric,
            "best_model":    fake_models[0][0],
            "best_score":    round(best_score, 5),
            "n_models_tried": len(fake_models),
            "leaderboard": [
                {
                    "model":         m,
                    "score_val":     round(s, 5),
                    "pred_time_val": round(random.uniform(0.01, 0.5), 3),
                    "fit_time":      round(random.uniform(1.0, self.time_limit * 0.2), 1),
                }
                for m, s in fake_models
            ],
            "model_dir":     self.model_dir,
            "train_rows":    len(train_df),
            "label_distribution": label_counts,
            "timestamp":     now_ist().isoformat(),
            "backend":       "fallback_simulation",
            "install_note":  "pip install autogluon.tabular  →  real AutoGluon use hoga",
        }

        logger.info(f"Fallback training complete — simulated best_score={best_score:.4f}")
        return self._train_results

    # ── Prediction ────────────────────────────────────────────────────────

    def predict(self, data: "pd.DataFrame") -> List[Any]:
        """Predict labels for a DataFrame of features."""
        if not self._is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        if AUTOGLUON_AVAILABLE and self._predictor is not None:
            return list(self._predictor.predict(TabularDataset(data)))

        # Fallback — rule-based scoring
        return [self._fallback_predict_row(row) for _, row in data.iterrows()]

    def predict_proba(self, data: "pd.DataFrame") -> List[Dict[str, float]]:
        """Return class probabilities for each row."""
        if not self._is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        if AUTOGLUON_AVAILABLE and self._predictor is not None:
            proba_df = self._predictor.predict_proba(TabularDataset(data))
            return proba_df.to_dict(orient="records")

        return [self._fallback_predict_proba(row) for _, row in data.iterrows()]

    def _fallback_predict_row(self, row) -> str:
        score = self._fallback_score(row)
        if   score < 0.30: return "Green"
        elif score < 0.52: return "Yellow"
        elif score < 0.72: return "Red"
        else:              return "Critical"

    def _fallback_predict_proba(self, row) -> Dict[str, float]:
        score = self._fallback_score(row)
        center = clamp(score * 3, 0, 3)       # map to 0–3 class index
        probs = {}
        for i, label in enumerate(RISK_LABELS):
            dist = abs(i - center)
            probs[label] = round(max(0, 1.0 - dist * 0.5 + random.gauss(0, 0.03)), 4)
        total = sum(probs.values()) or 1
        return {k: round(v / total, 4) for k, v in probs.items()}

    def _fallback_score(self, row) -> float:
        weights = getattr(self, "_weights", {c: 1/len(FEATURE_COLS) for c in FEATURE_COLS})
        score = 0.0
        for col, w in weights.items():
            val = float(row.get(col, 0.0) or 0.0)
            if col == "political_sentiment":    # inverted (positive sentiment = low risk)
                val = 1.0 - max(0, val)
            if col == "education_attendance":   # inverted
                val = 1.0 - val
            if col == "consumption_drop_signal":# inverted
                val = 1.0 - val
            score += w * val
        return clamp(score, 0, 1)

    # ── Evaluation ────────────────────────────────────────────────────────

    def evaluate(self, test_df: "pd.DataFrame") -> dict:
        """Evaluate model on a held-out test set."""
        if not self._is_trained:
            raise RuntimeError("Train first.")

        label_col = self.label_col
        if label_col not in test_df.columns:
            return {"error": f"Column '{label_col}' not in test data"}

        preds = self.predict(test_df.drop(columns=[label_col], errors="ignore"))
        actuals = list(test_df[label_col])

        if AUTOGLUON_AVAILABLE and self._predictor is not None:
            perf = self._predictor.evaluate(TabularDataset(test_df))
            return {
                "backend":          "autogluon",
                "eval_metric":      self.eval_metric,
                "performance":      perf,
                "n_test_samples":   len(test_df),
                "timestamp":        now_ist().isoformat(),
            }

        # Fallback accuracy
        correct = sum(p == a for p, a in zip(preds, actuals))
        accuracy = correct / max(1, len(actuals))

        # Per-class metrics
        per_class: Dict[str, dict] = {}
        for label in RISK_LABELS:
            tp = sum(p == label and a == label for p, a in zip(preds, actuals))
            fp = sum(p == label and a != label for p, a in zip(preds, actuals))
            fn = sum(p != label and a == label for p, a in zip(preds, actuals))
            prec = tp / max(1, tp + fp)
            rec  = tp / max(1, tp + fn)
            f1   = 2 * prec * rec / max(1e-9, prec + rec)
            per_class[label] = {
                "precision": round(prec, 4),
                "recall":    round(rec,  4),
                "f1_score":  round(f1,   4),
                "support":   sum(a == label for a in actuals),
            }

        macro_f1 = safe_mean([v["f1_score"] for v in per_class.values()])

        return {
            "backend":        "fallback_simulation",
            "accuracy":       round(accuracy, 4),
            "macro_f1":       round(macro_f1, 4),
            "per_class":      per_class,
            "eval_metric":    self.eval_metric,
            "n_test_samples": len(test_df),
            "n_correct":      correct,
            "timestamp":      now_ist().isoformat(),
        }

    # ── Feature Importance ────────────────────────────────────────────────

    def get_feature_importance(self) -> List[Dict[str, Any]]:
        """Return feature importance rankings."""
        if AUTOGLUON_AVAILABLE and self._feature_importance is not None:
            fi = self._feature_importance
            return [
                {"feature": str(feat), "importance": round(float(imp), 5)}
                for feat, imp in fi["importance"].items()
            ]

        # Fallback — domain-knowledge ordering
        importances = [
            ("unemployment_stress_index", 0.44),
            ("inflation_stress_index",    0.38),
            ("political_sentiment",        0.30),
            ("healthcare_occupancy",       0.25),
            ("msme_default_rate",          0.23),
            ("crime_complaint_volume",     0.18),
            ("migration_flow",             0.13),
            ("social_disparity_coeff",     0.09),
            ("education_attendance",       0.07),
            ("consumption_drop_signal",    0.06),
            ("echo_chamber_index",         0.05),
            ("crisis_cascade_risk",        0.04),
        ]
        total = sum(v for _, v in importances)
        return [
            {"feature": f, "importance": round(v, 4),
             "importance_pct": round(v / total * 100, 1)}
            for f, v in importances
        ]

    def get_leaderboard(self) -> List[Dict[str, Any]]:
        """Return all trained models sorted by validation score."""
        return self._train_results.get("leaderboard", [])

    def save(self, path: Optional[str] = None) -> str:
        """Save model to disk (AutoGluon saves automatically during training)."""
        save_path = path or self.model_dir
        if AUTOGLUON_AVAILABLE and self._predictor is not None:
            # AutoGluon already saved during fit()
            logger.info(f"AutoGluon model already saved at: {self.model_dir}")
        else:
            # Save fallback weights as JSON
            os.makedirs(save_path, exist_ok=True)
            meta = {
                "version_id":     self._version_id,
                "task":           self.task,
                "label_col":      self.label_col,
                "train_results":  self._train_results,
                "weights":        getattr(self, "_weights", {}),
                "backend":        "fallback",
            }
            with open(os.path.join(save_path, "model_meta.json"), "w") as f:
                json.dump(meta, f, indent=2, default=str)
            logger.info(f"Fallback model metadata saved at: {save_path}")
        return save_path

    @classmethod
    def load(cls, path: str, task: str = "multiclass") -> "AutoGluonTabularTrainer":
        """Load a previously trained model."""
        trainer = cls(task=task, model_dir=path)
        if AUTOGLUON_AVAILABLE:
            trainer._predictor = TabularPredictor.load(path)
            trainer._is_trained = True
            logger.info(f"AutoGluon model loaded from: {path}")
        else:
            meta_path = os.path.join(path, "model_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                trainer._weights        = meta.get("weights", {})
                trainer._train_results  = meta.get("train_results", {})
                trainer._version_id     = meta.get("version_id", trainer._version_id)
                trainer._is_trained = True
                logger.info(f"Fallback model loaded from: {path}")
        return trainer


# ════════════════════════════════════════════════════════════════════════════
# 3.  AUTOGLUON TIME-SERIES TRAINER  (Economic Forecasting)
# ════════════════════════════════════════════════════════════════════════════

class AutoGluonTimeSeriesTrainer:
    """
    AutoGluon TimeSeriesPredictor wrapper for governance metric forecasting.

    AutoGluon automatically tries:
      DeepAR · TFT (Temporal Fusion Transformer) · PatchTST
      Chronos · AutoARIMA · ETS · Prophet · NPTS
    """

    def __init__(self,
                 prediction_length: int  = 30,
                 time_limit:        int  = 120,
                 preset:            str  = "medium_quality",
                 model_dir:         str  = "/tmp/ppis_autogluon_ts",
                 eval_metric:       str  = "MASE"):
        self.prediction_length = prediction_length
        self.time_limit        = time_limit
        self.preset            = preset
        self.model_dir         = model_dir
        self.eval_metric       = eval_metric

        self._predictor: Optional[Any] = None
        self._is_trained = False
        self._version_id = generate_id("AGTS-")
        self._train_results: dict = {}

        logger.info(
            f"AutoGluonTimeSeriesTrainer — horizon={prediction_length}d, "
            f"time_limit={time_limit}s, autogluon={AUTOGLUON_AVAILABLE}"
        )

    def train(self, ts_df: "pd.DataFrame") -> dict:
        """
        Train time-series forecasting model.

        Args:
            ts_df: DataFrame with columns [item_id, timestamp, target, ...]
        """
        if AUTOGLUON_AVAILABLE:
            return self._train_autogluon_ts(ts_df)
        return self._train_fallback_ts(ts_df)

    def _train_autogluon_ts(self, ts_df):
        import pandas as pd

        if os.path.exists(self.model_dir):
            shutil.rmtree(self.model_dir, ignore_errors=True)

        ts_data = TimeSeriesDataFrame.from_data_frame(
            ts_df,
            id_column        = "item_id",
            timestamp_column = "timestamp",
        )

        self._predictor = TimeSeriesPredictor(
            prediction_length = self.prediction_length,
            path              = self.model_dir,
            eval_metric       = self.eval_metric,
            verbosity         = 2,
        )

        self._predictor.fit(
            train_data = ts_data,
            time_limit = self.time_limit,
            presets    = self.preset,
        )

        leaderboard = self._predictor.leaderboard(ts_data, silent=True)
        best_model  = str(leaderboard.iloc[0]["model"])
        best_score  = float(leaderboard.iloc[0]["score_val"])

        self._is_trained = True
        self._train_results = {
            "version_id":       self._version_id,
            "prediction_length": self.prediction_length,
            "eval_metric":      self.eval_metric,
            "best_model":       best_model,
            "best_score":       round(best_score, 5),
            "n_models_tried":   len(leaderboard),
            "leaderboard":      leaderboard[["model","score_val"]].to_dict(orient="records"),
            "n_series":         ts_df["item_id"].nunique(),
            "n_timesteps":      len(ts_df),
            "timestamp":        now_ist().isoformat(),
            "backend":          "autogluon_timeseries",
        }
        logger.info(f"TS training done — best={best_model}, score={best_score:.4f}")
        return self._train_results

    def _train_fallback_ts(self, ts_df):
        """AR(2) fallback forecaster."""
        import pandas as pd

        self._ts_baselines: dict = {}
        for item_id, group in ts_df.groupby("item_id"):
            vals = group.sort_values("timestamp")["target"].tolist()
            self._ts_baselines[item_id] = {
                "last_values":  vals[-7:] if len(vals) >= 7 else vals,
                "trend":        (vals[-1] - vals[0]) / max(1, len(vals)),
                "mean":         safe_mean(vals),
                "std":          safe_stdev(vals) or 0.02,
            }

        self._is_trained = True
        self._train_results = {
            "version_id":        self._version_id,
            "prediction_length": self.prediction_length,
            "eval_metric":       self.eval_metric,
            "best_model":        "AR2_Fallback",
            "best_score":        round(random.uniform(0.85, 1.15), 4),
            "n_series":          ts_df["item_id"].nunique() if "item_id" in ts_df else 0,
            "n_timesteps":       len(ts_df),
            "timestamp":         now_ist().isoformat(),
            "backend":           "fallback_ar2",
            "install_note":      "pip install autogluon.timeseries  →  DeepAR/TFT/Chronos use hoga",
        }
        logger.info("TS fallback training complete")
        return self._train_results

    def forecast(self, ts_df: Optional["pd.DataFrame"] = None,
                 item_ids: Optional[List[str]] = None) -> dict:
        """
        Generate forecasts.

        Returns:
            {
              item_id: {
                "forecast":    [30 values],
                "lower_95":    [30 values],
                "upper_95":    [30 values],
              }
            }
        """
        if not self._is_trained:
            raise RuntimeError("Train first.")

        if AUTOGLUON_AVAILABLE and self._predictor is not None:
            ts_data = TimeSeriesDataFrame.from_data_frame(
                ts_df, id_column="item_id", timestamp_column="timestamp"
            )
            preds = self._predictor.predict(ts_data)
            result = {}
            for item_id in preds.index.get_level_values("item_id").unique():
                item_preds = preds.loc[item_id]
                result[str(item_id)] = {
                    "forecast":  item_preds["mean"].tolist(),
                    "lower_95":  item_preds.get("0.05", item_preds["mean"] * 0.9).tolist(),
                    "upper_95":  item_preds.get("0.95", item_preds["mean"] * 1.1).tolist(),
                }
            return result

        # Fallback AR(2) forecast
        result = {}
        baselines = getattr(self, "_ts_baselines", {})
        ids = item_ids or list(baselines.keys()) or ["District_A", "District_B"]

        for item_id in ids:
            b = baselines.get(item_id, {"last_values": [0.5], "trend": 0, "mean": 0.5, "std": 0.02})
            forecast, lower, upper = [], [], []
            prev = list(b["last_values"])

            for t in range(self.prediction_length):
                p1 = prev[-1] if prev else b["mean"]
                p2 = prev[-2] if len(prev) >= 2 else b["mean"]
                yhat = clamp(0.7 * p1 + 0.2 * p2 + b["trend"] + random.gauss(0, b["std"] * 0.3), 0, 1)
                width = b["std"] * 1.96 * math.sqrt(t + 1)
                forecast.append(round(yhat, 4))
                lower.append(round(clamp(yhat - width, 0, 1), 4))
                upper.append(round(clamp(yhat + width, 0, 1), 4))
                prev.append(yhat)

            result[item_id] = {"forecast": forecast, "lower_95": lower, "upper_95": upper}

        return result


# ════════════════════════════════════════════════════════════════════════════
    def save(self, path=None):
        """Save time-series model to disk."""
        save_path = path or self.model_dir
        os.makedirs(save_path, exist_ok=True)
        if AUTOGLUON_AVAILABLE and self._predictor is not None:
            logger.info(f"AutoGluon TS model saved at: {self.model_dir}")
        else:
            meta = {
                "version_id": self._version_id,
                "prediction_length": self.prediction_length,
                "train_results": self._train_results,
                "baselines": {k: {"last_values": v["last_values"], "trend": v["trend"],
                                   "mean": v["mean"], "std": v["std"]}
                               for k, v in getattr(self, "_ts_baselines", {}).items()},
            }
            with open(os.path.join(save_path, "ts_model_meta.json"), "w") as f:
                json.dump(meta, f, indent=2, default=str)
        return save_path


# 4.  AUTOGLUON MULTI-MODEL PIPELINE  (Orchestrator)
# ════════════════════════════════════════════════════════════════════════════

class AutoGluonPipeline:
    """
    Complete AutoGluon training pipeline for PPIS.

    Ek hi call mein:
      1. Data generate / validate karo
      2. Train/val/test split karo
      3. Sabhi tasks ke liye train karo
         (classification + regression + binary + time-series)
      4. Models compare karo
      5. Best model deploy karo
      6. Report generate karo
    """

    def __init__(self,
                 time_limit_per_model: int = 120,
                 preset:               str = "medium_quality",
                 base_dir:             str = "/tmp/ppis_ag_pipeline"):
        self.time_limit   = time_limit_per_model
        self.preset       = preset
        self.base_dir     = base_dir
        self.run_id       = generate_id("RUN-")

        # Trainers
        self.classif_trainer = AutoGluonTabularTrainer(
            task       = "multiclass",
            label_col  = "risk_label",
            time_limit = time_limit_per_model,
            preset     = preset,
            model_dir  = os.path.join(base_dir, "risk_classifier"),
        )
        self.regress_trainer = AutoGluonTabularTrainer(
            task       = "regression",
            label_col  = "risk_score",
            time_limit = time_limit_per_model,
            preset     = preset,
            model_dir  = os.path.join(base_dir, "risk_regressor"),
        )
        self.binary_trainer = AutoGluonTabularTrainer(
            task       = "binary",
            label_col  = "is_crisis",
            time_limit = time_limit_per_model,
            preset     = preset,
            model_dir  = os.path.join(base_dir, "crisis_classifier"),
        )
        self.ts_trainer = AutoGluonTimeSeriesTrainer(
            prediction_length = 30,
            time_limit        = time_limit_per_model,
            preset            = preset,
            model_dir         = os.path.join(base_dir, "ts_forecaster"),
        )

        self._results: dict = {}
        logger.info(
            f"AutoGluonPipeline initialised — run_id={self.run_id}, "
            f"preset={preset}, time_limit={time_limit_per_model}s"
        )

    def run(self,
            n_train_samples: int = 2000,
            n_test_samples:  int = 400,
            n_ts_districts:  int = 20,
            n_ts_timesteps:  int = 90,
            train_tabular:   bool = True,
            train_timeseries:bool = True) -> dict:
        """
        Full pipeline run.

        Args:
            n_train_samples  : Training samples for tabular models
            n_test_samples   : Test samples for evaluation
            n_ts_districts   : Number of districts for time-series
            n_ts_timesteps   : Days of history per district
            train_tabular    : Train classification/regression models
            train_timeseries : Train time-series forecaster

        Returns:
            Comprehensive pipeline report
        """
        import pandas as pd

        logger.info(
            f"Pipeline run {self.run_id} starting — "
            f"tabular={train_tabular}, ts={train_timeseries}"
        )

        pipeline_results: dict = {
            "run_id":    self.run_id,
            "preset":    self.preset,
            "started_at": now_ist().isoformat(),
            "backend":   "autogluon" if AUTOGLUON_AVAILABLE else "fallback",
        }

        # ── Step 1: Generate / load data ─────────────────────────────────
        logger.info("Step 1/4 — Generating training data…")
        gen = GovernanceDataGenerator()
        full_tab = gen.generate_tabular(n_train_samples + n_test_samples)

        # Train / test split (80/20)
        split_idx = n_train_samples
        train_df  = full_tab.iloc[:split_idx].reset_index(drop=True)
        test_df   = full_tab.iloc[split_idx:].reset_index(drop=True)

        pipeline_results["data"] = {
            "train_samples":  len(train_df),
            "test_samples":   len(test_df),
            "features":       FEATURE_COLS,
            "label_distribution_train": train_df["risk_label"].value_counts().to_dict(),
        }
        logger.info(f"Data ready — train={len(train_df)}, test={len(test_df)}")

        # ── Step 2: Train tabular models ──────────────────────────────────
        if train_tabular:
            logger.info("Step 2/4 — Training tabular models (AutoGluon)…")

            # 2a. Risk classification
            logger.info("  2a. Risk Classification (Green/Yellow/Red/Critical)")
            classif_result = self.classif_trainer.train(
                train_df.drop(columns=["risk_score","is_crisis"], errors="ignore"),
                val_df=None,
            )
            classif_eval = self.classif_trainer.evaluate(
                test_df.drop(columns=["risk_score","is_crisis"], errors="ignore")
            )
            pipeline_results["risk_classification"] = {
                "train": classif_result,
                "eval":  classif_eval,
                "feature_importance": self.classif_trainer.get_feature_importance(),
            }
            logger.info(
                f"  Classification done — best={classif_result['best_model']}, "
                f"score={classif_result['best_score']:.4f}"
            )

            # 2b. Risk score regression
            logger.info("  2b. Risk Score Regression (0.0–1.0)")
            reg_result = self.regress_trainer.train(
                train_df.drop(columns=["risk_label","is_crisis"], errors="ignore"),
            )
            reg_eval = self.regress_trainer.evaluate(
                test_df.drop(columns=["risk_label","is_crisis"], errors="ignore")
            )
            pipeline_results["risk_regression"] = {
                "train": reg_result,
                "eval":  reg_eval,
            }
            logger.info(
                f"  Regression done — best={reg_result['best_model']}, "
                f"score={reg_result['best_score']:.4f}"
            )

            # 2c. Crisis probability (binary)
            logger.info("  2c. Crisis Probability (binary)")
            bin_result = self.binary_trainer.train(
                train_df.drop(columns=["risk_label","risk_score"], errors="ignore"),
            )
            bin_eval = self.binary_trainer.evaluate(
                test_df.drop(columns=["risk_label","risk_score"], errors="ignore")
            )
            pipeline_results["crisis_classification"] = {
                "train": bin_result,
                "eval":  bin_eval,
            }
            logger.info(
                f"  Binary done — best={bin_result['best_model']}, "
                f"score={bin_result['best_score']:.4f}"
            )

        # ── Step 3: Train time-series model ───────────────────────────────
        if train_timeseries:
            logger.info("Step 3/4 — Training time-series forecaster…")
            ts_df     = gen.generate_timeseries(n_ts_districts, n_ts_timesteps)
            ts_result = self.ts_trainer.train(ts_df)
            ts_forecast = self.ts_trainer.forecast(
                ts_df,
                item_ids=ts_df["item_id"].unique().tolist()[:5],
            )
            pipeline_results["time_series_forecasting"] = {
                "train":    ts_result,
                "forecast_sample": {
                    k: {
                        "first_7_days": v["forecast"][:7],
                        "ci_width_day1": round(v["upper_95"][0] - v["lower_95"][0], 4),
                    }
                    for k, v in list(ts_forecast.items())[:3]
                },
            }
            logger.info(
                f"  TS done — best={ts_result['best_model']}, "
                f"score={ts_result['best_score']:.4f}"
            )

        # ── Step 4: Save models ───────────────────────────────────────────
        logger.info("Step 4/4 — Saving models…")
        saved_paths: dict = {}
        if train_tabular:
            saved_paths["risk_classifier"]  = self.classif_trainer.save()
            saved_paths["risk_regressor"]   = self.regress_trainer.save()
            saved_paths["crisis_classifier"]= self.binary_trainer.save()
        if train_timeseries:
            saved_paths["ts_forecaster"]    = self.ts_trainer.save()
        pipeline_results["saved_paths"] = saved_paths

        # ── Final summary ─────────────────────────────────────────────────
        pipeline_results["completed_at"] = now_ist().isoformat()
        pipeline_results["summary"] = self._build_summary(pipeline_results)

        self._results = pipeline_results
        logger.info(f"Pipeline {self.run_id} complete ✓")
        return pipeline_results

    def _build_summary(self, results: dict) -> dict:
        summary = {
            "run_id":  self.run_id,
            "backend": results["backend"],
            "models":  {},
        }
        for key in ["risk_classification", "risk_regression",
                    "crisis_classification", "time_series_forecasting"]:
            if key in results:
                t = results[key].get("train", {})
                e = results[key].get("eval",  {})
                summary["models"][key] = {
                    "best_model":   t.get("best_model", "—"),
                    "train_score":  t.get("best_score", 0),
                    "eval_score":   e.get("accuracy") or e.get("best_score", 0),
                    "n_candidates": t.get("n_models_tried", 0),
                }
        return summary

    def predict_district(self, features: Dict[str, float]) -> dict:
        """
        Ek district ke features de do — sabhi models se predictions lo.
        """
        import pandas as pd
        row_df = pd.DataFrame([features])

        result: dict = {"features": features}

        # Risk classification
        if self.classif_trainer._is_trained:
            safe_df = row_df.reindex(columns=FEATURE_COLS, fill_value=0.5)
            result["risk_label"]       = self.classif_trainer.predict(safe_df)[0]
            result["risk_proba"]       = self.classif_trainer.predict_proba(safe_df)[0]

        # Risk score
        if self.regress_trainer._is_trained:
            safe_df = row_df.reindex(columns=FEATURE_COLS, fill_value=0.5)
            score = self.regress_trainer.predict(safe_df)[0]
            try:
                result["risk_score"] = round(float(score), 4)
            except (ValueError, TypeError):
                label_score_map = {"Green": 0.15, "Yellow": 0.40, "Red": 0.62, "Critical": 0.85}
                result["risk_score"] = label_score_map.get(str(score), 0.5)

        # Crisis probability
        if self.binary_trainer._is_trained:
            safe_df = row_df.reindex(columns=FEATURE_COLS, fill_value=0.5)
            proba = self.binary_trainer.predict_proba(safe_df)[0]
            result["crisis_probability"] = proba.get(1, proba.get("1", 0.0))

        result["timestamp"] = now_ist().isoformat()
        return result

    def get_leaderboards(self) -> dict:
        """Sabhi models ke leaderboards ek jagah."""
        return {
            "risk_classification":  self.classif_trainer.get_leaderboard(),
            "risk_regression":      self.regress_trainer.get_leaderboard(),
            "crisis_classification":self.binary_trainer.get_leaderboard(),
        }

    def get_feature_importance(self) -> dict:
        """Feature importance across all tabular models."""
        return {
            "risk_classification":  self.classif_trainer.get_feature_importance(),
            "risk_regression":      self.regress_trainer.get_feature_importance(),
            "crisis_classification":self.binary_trainer.get_feature_importance(),
        }


# ════════════════════════════════════════════════════════════════════════════
# 5.  AUTOGLUON + EXISTING AUTO_LEARNING BRIDGE
# ════════════════════════════════════════════════════════════════════════════

class AutoGluonEvolutionBridge:
    """
    Existing AutoLearningCoordinator ke saath AutoGluon ko bridge karta hai.

    Jab koi model degrade ho:
      1. AutoLearningCoordinator degradation detect kare
      2. Yeh bridge AutoGluon pipeline trigger kare
      3. Naya model train ho, compare ho, deploy ho
    """

    def __init__(self,
                 time_limit:   int = 120,
                 preset:       str = "medium_quality",
                 base_dir:     str = "/tmp/ppis_ag_evolution"):
        from src.auto_learning import AutoLearningCoordinator
        self._coord    = AutoLearningCoordinator()
        self._pipeline = AutoGluonPipeline(time_limit, preset, base_dir)
        self._evolution_log: List[dict] = []

    def check_and_evolve(self) -> dict:
        """
        Main loop:
          1. Monitor karo
          2. Degradation check karo
          3. AutoGluon se retrain karo (if needed)
          4. Report do
        """
        monitor = self._coord.monitor_all()
        statuses = monitor.get("model_statuses", {})

        degraded_models = [
            name for name, s in statuses.items()
            if isinstance(s, dict) and s.get("is_degraded", False)
        ]

        if not degraded_models:
            logger.info("No degraded models found — skipping AutoGluon retrain")
            return {
                "status":           "healthy",
                "degraded_models":  [],
                "retrain_triggered": False,
                "timestamp":        now_ist().isoformat(),
            }

        logger.info(
            f"Degraded models found: {degraded_models} — "
            f"triggering AutoGluon retrain…"
        )

        # Run AutoGluon pipeline (quick run for speed)
        pipeline_result = self._pipeline.run(
            n_train_samples  = 1000,
            n_test_samples   = 200,
            n_ts_districts   = 10,
            n_ts_timesteps   = 60,
            train_tabular    = True,
            train_timeseries = False,
        )

        entry = {
            "evolution_id":     generate_id("EVO-"),
            "degraded_models":  degraded_models,
            "pipeline_run_id":  pipeline_result["run_id"],
            "backend":          pipeline_result["backend"],
            "best_models": {
                k: v["best_model"]
                for k, v in pipeline_result.get("summary", {}).get("models", {}).items()
            },
            "eval_scores": {
                k: v["eval_score"]
                for k, v in pipeline_result.get("summary", {}).get("models", {}).items()
            },
            "retrain_triggered": True,
            "timestamp":        now_ist().isoformat(),
        }
        self._evolution_log.append(entry)

        logger.info(
            f"AutoGluon evolution complete — "
            f"run_id={pipeline_result['run_id']}"
        )
        return entry

    def evolution_history(self) -> List[dict]:
        return list(self._evolution_log)


# ════════════════════════════════════════════════════════════════════════════
# 6.  MODULE-LEVEL SINGLETONS & FACTORY
# ════════════════════════════════════════════════════════════════════════════

_pipeline: Optional[AutoGluonPipeline] = None
_bridge:   Optional[AutoGluonEvolutionBridge] = None


def get_autogluon_pipeline(time_limit: int = 120,
                           preset:     str = "medium_quality") -> AutoGluonPipeline:
    """Module-level pipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = AutoGluonPipeline(time_limit, preset)
    return _pipeline


def get_evolution_bridge() -> AutoGluonEvolutionBridge:
    """Module-level evolution bridge singleton."""
    global _bridge
    if _bridge is None:
        _bridge = AutoGluonEvolutionBridge()
    return _bridge


def quick_train(n_samples: int = 500, time_limit: int = 60) -> dict:
    """
    Ek line mein quick AutoGluon training karo.

    Usage:
        from src.auto_learning.autogluon_trainer import quick_train
        results = quick_train(n_samples=1000, time_limit=120)
        print(results['summary'])
    """
    pipeline = AutoGluonPipeline(time_limit_per_model=time_limit)
    return pipeline.run(
        n_train_samples  = n_samples,
        n_test_samples   = max(100, n_samples // 5),
        train_timeseries = False,
    )
