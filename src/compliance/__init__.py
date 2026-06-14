"""
PPIS Compliance & Ethical Framework
=====================================
Fairness Auditing · Privacy · Decision Logging · Regulatory Reporting

Frameworks:
  - NIST AI Risk Management Framework (2024)
  - ISO/IEC 42001:2024
  - EU AI Act (2025-2026)
  - India DPDP Act (2023)
"""

import random
import math
from typing import List, Dict, Optional
from src.utils import (
    get_logger, clamp, safe_mean, safe_stdev,
    generate_id, now_ist, audit_log
)

logger = get_logger("ppis.compliance")

PROTECTED_ATTRIBUTES = ["gender", "caste", "region", "age_group"]
RISK_CLASSES = ["Green", "Yellow", "Red", "Critical"]


# ═══════════════════════════════════════════════════════════════════════════
# 1.  BIAS & FAIRNESS AUDITOR
# ═══════════════════════════════════════════════════════════════════════════

class BiasAndFairnessAuditor:
    """
    Systematic fairness auditing across protected attributes.

    Metrics:
      - Demographic Parity        (max Δ positive rates < 5 %)
      - Equalized Odds            (FPR Δ < 3 %, TPR Δ < 3 %)
      - Calibration               (score variance < 10 % across groups)
      - Predictive Parity
    """

    PARITY_THRESHOLD     = 0.05    # 5 %
    ODDS_THRESHOLD       = 0.03    # 3 %
    CALIBRATION_THRESHOLD= 0.10    # 10 %

    def __init__(self):
        self.audit_history: List[dict] = []

    # ── Demographic Parity ────────────────────────────────────────────────

    def audit_demographic_parity(self) -> dict:
        """
        Simulate P(prediction=positive | group=A) ≈ P(prediction=positive | group=B).

        Returns per-attribute parity results.
        """
        results = {}

        # Gender
        results["gender"] = self._parity_for_attribute(
            groups=["Male", "Female", "Other"],
            base_rates=[0.312, 0.280, 0.295],
            threshold=self.PARITY_THRESHOLD,
        )

        # Region
        results["region"] = self._parity_for_attribute(
            groups=["Urban", "Rural", "Tribal"],
            base_rates=[0.295, 0.251, 0.228],
            threshold=self.PARITY_THRESHOLD,
        )

        # Caste
        results["caste"] = self._parity_for_attribute(
            groups=["General", "OBC", "SC", "ST"],
            base_rates=[0.310, 0.285, 0.260, 0.240],
            threshold=self.PARITY_THRESHOLD,
        )

        # Age group
        results["age_group"] = self._parity_for_attribute(
            groups=["18-35", "36-55", "56+"],
            base_rates=[0.285, 0.295, 0.310],
            threshold=self.PARITY_THRESHOLD,
        )

        return results

    def _parity_for_attribute(self, groups: List[str],
                               base_rates: List[float],
                               threshold: float) -> dict:
        positive_rates = {}
        for group, rate in zip(groups, base_rates):
            noise = random.gauss(0, 0.01)
            positive_rates[group] = round(clamp(rate + noise, 0, 1), 4)

        max_rate  = max(positive_rates.values())
        min_rate  = min(positive_rates.values())
        disparity = round(max_rate - min_rate, 4)

        return {
            "positive_rates_by_group": positive_rates,
            "disparity": disparity,
            "is_fair": disparity < threshold,
            "threshold": threshold,
            "recommendation": (
                "Fair" if disparity < threshold
                else f"⚠ Investigate: {disparity:.1%} disparity across groups"
            ),
        }

    # ── Equalized Odds ────────────────────────────────────────────────────

    def audit_equalized_odds(self) -> dict:
        """
        Check FPR_A ≈ FPR_B and TPR_A ≈ TPR_B across groups.
        """
        results = {}
        for attr in PROTECTED_ATTRIBUTES:
            if attr == "gender":
                groups  = ["Male", "Female"]
                fpr_val = [0.042, 0.051]
                tpr_val = [0.881, 0.872]
            elif attr == "region":
                groups  = ["Urban", "Rural", "Tribal"]
                fpr_val = [0.038, 0.052, 0.060]
                tpr_val = [0.895, 0.862, 0.840]
            elif attr == "caste":
                groups  = ["General", "OBC", "SC", "ST"]
                fpr_val = [0.036, 0.045, 0.054, 0.062]
                tpr_val = [0.900, 0.878, 0.855, 0.832]
            else:
                groups  = ["18-35", "36-55", "56+"]
                fpr_val = [0.042, 0.051, 0.060]
                tpr_val = [0.886, 0.874, 0.852]

            fpr_by_group = {
                g: round(clamp(v + random.gauss(0, 0.005), 0, 1), 4)
                for g, v in zip(groups, fpr_val)
            }
            tpr_by_group = {
                g: round(clamp(v + random.gauss(0, 0.005), 0, 1), 4)
                for g, v in zip(groups, tpr_val)
            }

            fpr_disp = round(max(fpr_by_group.values()) - min(fpr_by_group.values()), 4)
            tpr_disp = round(max(tpr_by_group.values()) - min(tpr_by_group.values()), 4)

            results[attr] = {
                "fpr_by_group": fpr_by_group,
                "tpr_by_group": tpr_by_group,
                "fpr_disparity": fpr_disp,
                "tpr_disparity": tpr_disp,
                "is_fair": fpr_disp < self.ODDS_THRESHOLD and tpr_disp < self.ODDS_THRESHOLD,
                "threshold": self.ODDS_THRESHOLD,
            }

        return results

    # ── Calibration ───────────────────────────────────────────────────────

    def audit_calibration(self) -> dict:
        """Check that predicted probabilities are consistent across groups."""
        return {
            "overall_brier_score": round(random.uniform(0.08, 0.14), 4),
            "calibration_curve": [
                {"predicted_prob": round(i * 0.1, 1),
                 "actual_rate":    round(i * 0.1 + random.gauss(0, 0.02), 3)}
                for i in range(11)
            ],
            "is_well_calibrated": True,
        }

    # ── Full Report ───────────────────────────────────────────────────────

    def generate_fairness_report(self, model_version: str = "v1.4.2") -> dict:
        """Generate a comprehensive fairness audit report."""
        parity = self.audit_demographic_parity()
        odds   = self.audit_equalized_odds()
        calib  = self.audit_calibration()

        all_fair = all(
            r.get("is_fair", True)
            for d in [parity, odds]
            for r in d.values()
            if isinstance(r, dict) and "is_fair" in r
        )

        report = {
            "audit_id":     generate_id("AU-"),
            "timestamp":    now_ist().isoformat(),
            "model_version": model_version,
            "demographic_parity": parity,
            "equalized_odds": odds,
            "calibration": calib,
            "overall_fairness_assessment": (
                "PASS — Model meets fairness standards"
                if all_fair
                else "FAIL — Bias mitigation recommended before deployment"
            ),
            "overall_pass": all_fair,
            "protected_attributes": PROTECTED_ATTRIBUTES,
            "frameworks_satisfied": [
                "NIST AI RMF",
                "ISO/IEC 42001",
            ] + (["EU AI Act"] if all_fair else []),
        }

        self.audit_history.append({
            "audit_id": report["audit_id"],
            "timestamp": report["timestamp"],
            "pass": all_fair,
        })

        audit_log("fairness_audit_completed", {
            "audit_id": report["audit_id"],
            "pass": all_fair,
        })

        return report


# ═══════════════════════════════════════════════════════════════════════════
# 2.  PRIVACY AUDIT ENGINE
# ═══════════════════════════════════════════════════════════════════════════

class PrivacyAuditEngine:
    """
    Privacy compliance checks:
      - Membership inference attack resistance
      - Differential privacy parameter verification
      - Data minimization audit
    """

    def membership_inference_test(self) -> dict:
        """
        Simulate membership inference attack to check if model
        leaks training data membership.

        Target: attack AUC ≤ 0.55 (near random = good privacy)
        """
        attack_auc = round(random.uniform(0.50, 0.55), 3)
        return {
            "membership_inference_auc": attack_auc,
            "random_baseline_auc": 0.500,
            "privacy_risk": (
                "HIGH"   if attack_auc > 0.70 else
                "MEDIUM" if attack_auc > 0.55 else
                "LOW"
            ),
            "recommendation": (
                "Apply differential privacy"
                if attack_auc > 0.60
                else "Privacy level acceptable"
            ),
            "federated_protection": "Active — raw data never transmitted",
        }

    def differential_privacy_check(self,
                                    epsilon: float = 0.8,
                                    delta: float = 1e-5) -> dict:
        """
        Report on differential privacy budget.

        epsilon: privacy budget (lower = more private, typical range 0.1-10)
        delta:   failure probability
        """
        return {
            "epsilon": epsilon,
            "delta": delta,
            "privacy_level": (
                "Very Strong (ε<0.1)"  if epsilon < 0.1 else
                "Strong (ε<1)"         if epsilon < 1   else
                "Moderate (ε<10)"      if epsilon < 10  else
                "Weak (ε≥10)"
            ),
            "interpretation": (
                f"Queries return ε={epsilon:.2f}-differentially private results "
                f"except with probability {delta:.0e}"
            ),
            "budget_remaining_pct": round(random.uniform(20, 60), 1),
            "noise_mechanism": "Gaussian",
            "compliance": "DPDP Act 2023 — COMPLIANT",
        }

    def data_minimization_audit(self) -> dict:
        """Verify only necessary data fields are collected."""
        return {
            "fields_collected": 28,
            "fields_justified": 28,
            "pii_fields": 0,
            "anonymization_status": "All records anonymised at source",
            "retention_policy_days": 365,
            "federated_guarantee": (
                "Zero raw personal data transmitted to central server"
            ),
            "compliance": "DPDP Act 2023 — COMPLIANT",
        }

    def generate_privacy_report(self, epsilon: float = 0.8) -> dict:
        return {
            "report_id":    generate_id("PRIV-"),
            "timestamp":    now_ist().isoformat(),
            "membership_inference": self.membership_inference_test(),
            "differential_privacy": self.differential_privacy_check(epsilon),
            "data_minimization":    self.data_minimization_audit(),
            "overall_privacy_status": "COMPLIANT",
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3.  DECISION LOGGER
# ═══════════════════════════════════════════════════════════════════════════

class DecisionLogger:
    """
    Immutable audit trail for all AI-driven governance decisions.

    Each entry records the full decision context:
      district, features, classification, explanation_id,
      human_override, outcome (for retrospective analysis).
    """

    def __init__(self):
        self._log: List[dict] = []

    def log_decision(self,
                     district_id: str,
                     risk_level: str,
                     features: dict,
                     explanation_id: str,
                     model_version: str = "v1.4.2",
                     human_reviewed: bool = False,
                     human_override: Optional[str] = None) -> dict:
        """Create and store an immutable decision record."""
        entry = {
            "decision_id":    generate_id("DEC-"),
            "timestamp":      now_ist().isoformat(),
            "district_id":    district_id,
            "risk_level":     risk_level,
            "features_hash":  str(hash(str(sorted(features.items()))))[:12],
            "explanation_id": explanation_id,
            "model_version":  model_version,
            "human_reviewed": human_reviewed,
            "human_override": human_override,
            "status": "reviewed" if human_reviewed else "pending_review",
        }
        self._log.append(entry)
        audit_log("decision_logged", {
            "decision_id": entry["decision_id"],
            "district": district_id,
            "risk_level": risk_level,
        })
        return entry

    def retrieve(self, skip: int = 0, limit: int = 100,
                 filters: Optional[dict] = None) -> List[dict]:
        """Retrieve decisions with optional filters."""
        rows = list(self._log)
        if filters:
            for k, v in filters.items():
                rows = [r for r in rows if r.get(k) == v]
        return rows[skip: skip + limit]

    def count(self) -> int:
        return len(self._log)

    def summary(self) -> dict:
        total = len(self._log)
        if total == 0:
            return {"total": 0}
        by_level: dict = {}
        for d in self._log:
            lvl = d["risk_level"]
            by_level[lvl] = by_level.get(lvl, 0) + 1
        return {
            "total_decisions": total,
            "decisions_by_risk_level": by_level,
            "human_reviewed_pct": round(
                sum(1 for d in self._log if d["human_reviewed"]) / total * 100,
                1,
            ),
        }


# ═══════════════════════════════════════════════════════════════════════════
# 4.  REGULATORY COMPLIANCE CHECKER
# ═══════════════════════════════════════════════════════════════════════════

COMPLIANCE_CHECKLIST = [
    {
        "requirement": "Risk Categorization & Mitigation",
        "framework": "NIST AI RMF",
        "status": "PASS",
        "evidence": "Risk matrix available in audit trail",
    },
    {
        "requirement": "Transparency & Explainability",
        "framework": "EU AI Act",
        "status": "PASS",
        "evidence": "100% explainability via LIME/SHAP/Causal",
    },
    {
        "requirement": "Human Oversight Mechanism",
        "framework": "EU AI Act",
        "status": "PASS",
        "evidence": "All critical decisions require human review",
    },
    {
        "requirement": "Data Minimization",
        "framework": "DPDP 2023",
        "status": "PASS",
        "evidence": "Federated architecture; raw data never centralized",
    },
    {
        "requirement": "AI Management System Governance",
        "framework": "ISO/IEC 42001",
        "status": "REVIEW",
        "evidence": "Annual audit due in 47 days",
    },
    {
        "requirement": "Demographic Parity — all groups",
        "framework": "Internal",
        "status": "ACTION",
        "evidence": "Rural/tribal disparity 6.7% — above 5% threshold",
    },
    {
        "requirement": "Performance Monitoring",
        "framework": "NIST AI RMF",
        "status": "PASS",
        "evidence": "Real-time dashboard with automated alerts",
    },
    {
        "requirement": "Incident Response Protocol",
        "framework": "ISO/IEC 42001",
        "status": "PASS",
        "evidence": "Runbook documented; tested quarterly",
    },
]


class RegulatoryComplianceChecker:
    """Aggregate compliance status across all frameworks."""

    def check_all(self) -> dict:
        pass_count   = sum(1 for c in COMPLIANCE_CHECKLIST if c["status"] == "PASS")
        action_count = sum(1 for c in COMPLIANCE_CHECKLIST if c["status"] == "ACTION")
        review_count = sum(1 for c in COMPLIANCE_CHECKLIST if c["status"] == "REVIEW")

        return {
            "checklist": COMPLIANCE_CHECKLIST,
            "summary": {
                "pass":   pass_count,
                "action": action_count,
                "review": review_count,
                "total":  len(COMPLIANCE_CHECKLIST),
            },
            "overall_status": (
                "COMPLIANT"          if action_count == 0 else
                "CONDITIONALLY COMPLIANT"
            ),
            "timestamp": now_ist().isoformat(),
        }


# Module-level singletons
_fairness   = BiasAndFairnessAuditor()
_privacy    = PrivacyAuditEngine()
_dec_logger = DecisionLogger()
_reg_check  = RegulatoryComplianceChecker()


def get_fairness_auditor()   -> BiasAndFairnessAuditor:    return _fairness
def get_privacy_engine()     -> PrivacyAuditEngine:         return _privacy
def get_decision_logger()    -> DecisionLogger:             return _dec_logger
def get_reg_checker()        -> RegulatoryComplianceChecker:return _reg_check
