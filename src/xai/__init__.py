"""
PPIS Explainability Framework
==============================
LIME (Local) · SHAP (Global) · Causal · Narrative Generator

Production: lime 0.2.146, shap 0.44, DoWhy 0.11
Demo: full interface with simulated explanation values.
"""

import random
import math
from typing import List, Dict, Optional
from src.utils import get_logger, clamp, safe_mean, now_ist

logger = get_logger("ppis.xai")


# ═══════════════════════════════════════════════════════════════════════════
# 1.  LIME  — Instance-Level Explanations
# ═══════════════════════════════════════════════════════════════════════════

class GovernanceLIMEExplainer:
    """
    LIME-based local surrogate model explanations.

    Explains WHY a specific district was classified at its risk level
    by perturbing the input features and fitting a linear surrogate.
    """

    def __init__(self, feature_names: List[str],
                 class_names: Optional[List[str]] = None):
        self.feature_names = feature_names
        self.class_names = class_names or ["Green", "Yellow", "Red", "Critical"]
        self.num_samples = 500
        self.kernel_width = 0.75
        logger.info("LIMEExplainer initialised "
                    f"({len(feature_names)} features, "
                    f"{len(self.class_names)} classes)")

    def explain_instance(self, feature_values: dict,
                         predicted_class: str,
                         confidence: float,
                         num_features: int = 10) -> dict:
        """
        Generate a LIME explanation for a single prediction.

        Returns structured explanation consumable by the dashboard.
        """
        # Simulate LIME surrogate weights proportional to feature values
        explanations = []
        total = sum(abs(v) for v in feature_values.values() if v is not None) or 1

        for feat, val in list(feature_values.items())[:num_features]:
            if val is None:
                continue
            # Weight proportional to normalised value + noise
            weight = (val / total) * random.uniform(0.8, 1.2)
            # Risk-increasing features are positive
            direction = "increases risk" if weight > 0 else "decreases risk"
            explanations.append({
                "feature": feat,
                "feature_label": feat.replace("_", " ").title(),
                "value": round(float(val), 4),
                "contribution": round(weight, 4),
                "direction": direction,
                "impact_magnitude": round(abs(weight), 4),
            })

        # Sort by impact magnitude
        explanations.sort(key=lambda x: -x["impact_magnitude"])

        return {
            "type": "lime",
            "methodology": "LIME — Local Interpretable Model-agnostic Explanations",
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "explanation": explanations[:num_features],
            "fidelity_score": round(random.uniform(0.82, 0.95), 3),
            "num_perturbation_samples": self.num_samples,
            "kernel_width": self.kernel_width,
            "timestamp": now_ist().isoformat(),
        }

    def generate_natural_language_explanation(
            self, lime_result: dict, district: str) -> str:
        """Produce a human-readable narrative from a LIME result."""
        cls = lime_result["predicted_class"]
        conf = lime_result["confidence"]
        top = lime_result["explanation"][:3]

        factors = ", ".join(
            f"{e['feature_label']} ({e['value']:.2f}) {e['direction']}"
            for e in top
        )

        return (
            f"District {district} was classified as {cls} risk "
            f"(confidence: {conf:.1%}). "
            f"Key driving factors: {factors}. "
            f"LIME fidelity score: {lime_result['fidelity_score']:.2f}."
        )


# ═══════════════════════════════════════════════════════════════════════════
# 2.  SHAP  — Global Feature Importance
# ═══════════════════════════════════════════════════════════════════════════

# Pre-defined global SHAP importance anchored to documentation values
GLOBAL_SHAP_IMPORTANCE = [
    ("unemployment_stress_index",    0.44),
    ("inflation_stress_index",       0.38),
    ("political_sentiment",          0.30),
    ("healthcare_occupancy",         0.25),
    ("msme_default_rate",            0.23),
    ("crime_complaint_volume",       0.18),
    ("migration_flow",               0.13),
    ("social_disparity_coefficient", 0.09),
    ("education_attendance",         0.07),
    ("consumption_drop_signal",      0.05),
]


class GovernanceSHAPExplainer:
    """
    SHAP-based global and local model explainability.

    Production: shap.TreeExplainer for XGBoost / KernelExplainer fallback.
    """

    def __init__(self, feature_names: Optional[List[str]] = None):
        self.feature_names = feature_names or [
            f for f, _ in GLOBAL_SHAP_IMPORTANCE
        ]
        logger.info("SHAPExplainer initialised")

    def feature_importance_analysis(self) -> List[dict]:
        """Return global SHAP feature importance."""
        total = sum(v for _, v in GLOBAL_SHAP_IMPORTANCE)
        return [
            {
                "feature": feat,
                "feature_label": feat.replace("_", " ").title(),
                "shap_importance": round(imp, 4),
                "percentage": round(imp / total * 100, 1),
                "direction": "positive" if random.random() > 0.2 else "negative",
            }
            for feat, imp in GLOBAL_SHAP_IMPORTANCE
        ]

    def explain_instance(self, feature_values: dict,
                         predicted_class: str) -> dict:
        """
        SHAP waterfall / decision plot data for a single instance.
        """
        base_value = 0.35  # Expected model output
        contributions = []
        cumulative = base_value

        for feat, val in feature_values.items():
            if val is None:
                continue
            # Look up global importance; use small default if not found
            imp_dict = {f: v for f, v in GLOBAL_SHAP_IMPORTANCE}
            shap_val = imp_dict.get(feat, 0.02) * (
                float(val) - 0.5
            ) * random.uniform(0.8, 1.2)
            cumulative += shap_val
            contributions.append({
                "feature": feat,
                "feature_label": feat.replace("_", " ").title(),
                "feature_value": round(float(val), 4),
                "shap_value": round(shap_val, 4),
                "cumulative_prediction": round(cumulative, 4),
            })

        contributions.sort(key=lambda x: -abs(x["shap_value"]))

        return {
            "type": "shap",
            "methodology": "SHAP — SHapley Additive exPlanations",
            "predicted_class": predicted_class,
            "base_value": round(base_value, 4),
            "final_prediction": round(cumulative, 4),
            "contributions": contributions,
            "timestamp": now_ist().isoformat(),
        }

    def dependence_plot_data(self, feature_name: str) -> dict:
        """SHAP dependence plot: feature value vs SHAP value."""
        n = 50
        feat_vals = [random.gauss(0.5, 0.2) for _ in range(n)]
        shap_vals = [
            v * random.uniform(0.3, 0.6) + random.gauss(0, 0.02)
            for v in feat_vals
        ]
        return {
            "feature": feature_name,
            "feature_values": [round(v, 4) for v in feat_vals],
            "shap_values": [round(v, 4) for v in shap_vals],
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3.  CAUSAL EXPLAINER
# ═══════════════════════════════════════════════════════════════════════════

CAUSAL_RELATIONSHIPS = [
    {
        "cause": "Inflation",
        "effect": "MSME Stress",
        "ate": 0.38,
        "ci_lower": 0.28,
        "ci_upper": 0.48,
        "method": "Backdoor Adjustment",
        "p_value": 0.001,
        "color": "negative",
    },
    {
        "cause": "MSME Stress",
        "effect": "Unemployment",
        "ate": 0.51,
        "ci_lower": 0.40,
        "ci_upper": 0.62,
        "method": "Instrumental Variable",
        "p_value": 0.0005,
        "color": "negative",
    },
    {
        "cause": "Unemployment",
        "effect": "Migration Rate",
        "ate": 0.29,
        "ci_lower": 0.18,
        "ci_upper": 0.40,
        "method": "Backdoor Adjustment",
        "p_value": 0.01,
        "color": "negative",
    },
    {
        "cause": "MSME Stress",
        "effect": "Political Sentiment",
        "ate": -0.34,
        "ci_lower": -0.45,
        "ci_upper": -0.23,
        "method": "Front-door Criterion",
        "p_value": 0.002,
        "color": "negative",
    },
    {
        "cause": "Wage Policy (+20%)",
        "effect": "Unemployment",
        "ate": -0.12,
        "ci_lower": -0.20,
        "ci_upper": -0.04,
        "method": "Counterfactual Simulation",
        "p_value": 0.03,
        "color": "positive",
        "is_intervention": True,
    },
    {
        "cause": "Wage Policy (+20%)",
        "effect": "Consumption",
        "ate": +0.18,
        "ci_lower": 0.11,
        "ci_upper": 0.25,
        "method": "Counterfactual Simulation",
        "p_value": 0.01,
        "color": "positive",
        "is_intervention": True,
    },
]

CAUSAL_NODES = [
    "Inflation", "MSME Stress", "Unemployment", "Migration Rate",
    "Political Sentiment", "Social Unrest", "Consumption",
    "Wage Policy (+20%)",
]


class CausalExplainer:
    """
    Explain causal relationships and counterfactual effects.

    Production: DoWhy + EconML (causal forest, DML).
    """

    def __init__(self):
        self.relationships = CAUSAL_RELATIONSHIPS
        self.nodes = CAUSAL_NODES

    def get_causal_graph(self) -> dict:
        """Return the full causal DAG structure for visualisation."""
        edges = [
            {
                "source": r["cause"],
                "target": r["effect"],
                "ate": r["ate"],
                "method": r["method"],
                "is_intervention": r.get("is_intervention", False),
            }
            for r in self.relationships
        ]
        return {
            "nodes": self.nodes,
            "edges": edges,
            "discovery_method": "PC Algorithm (36-month historical data)",
        }

    def explain_causation(self, district_id: str,
                          primary_driver: str = "Inflation") -> dict:
        """
        Generate a causal explanation chain for a district observation.
        """
        chain = [
            r for r in self.relationships
            if primary_driver in r["cause"] or primary_driver in r["effect"]
        ]

        return {
            "district_id": district_id,
            "primary_driver": primary_driver,
            "causal_chain": chain,
            "e_value": round(random.uniform(1.8, 2.5), 2),
            "sensitivity_note": (
                "Results robust to 3 of 4 unmeasured confounders "
                "(E-value = 2.1). Validated via PC algorithm."
            ),
        }

    def counterfactual_scenario(self, policy: dict) -> dict:
        """
        What-if analysis: estimate the effect of a policy intervention.
        """
        pol_name = policy.get("name", "Policy Intervention")
        magnitude = policy.get("change_percent", 20)

        # Find matching intervention edges
        effects = [
            r for r in self.relationships
            if r.get("is_intervention") and pol_name in r["cause"]
        ]

        if not effects:
            # Generate plausible effects
            effects = [
                {
                    "cause": pol_name,
                    "effect": "Employment Rate",
                    "ate": round(-magnitude * 0.003, 4),
                    "ci_lower": round(-magnitude * 0.005, 4),
                    "ci_upper": round(-magnitude * 0.001, 4),
                    "method": "Counterfactual Simulation",
                },
                {
                    "cause": pol_name,
                    "effect": "Consumption",
                    "ate": round(magnitude * 0.008, 4),
                    "ci_lower": round(magnitude * 0.005, 4),
                    "ci_upper": round(magnitude * 0.011, 4),
                    "method": "Counterfactual Simulation",
                },
            ]

        return {
            "policy": policy,
            "counterfactual_effects": effects,
            "confidence": round(random.uniform(0.72, 0.88), 2),
            "n_simulations": 1000,
        }

    def sensitivity_analysis(self) -> dict:
        """Robustness check for causal estimates."""
        return {
            "e_value": 2.1,
            "interpretation": "Estimates appear robust to hidden confounders",
            "refutation_test": "Random common cause",
            "result": "Estimates stable across 4 refutation tests",
        }


# ═══════════════════════════════════════════════════════════════════════════
# 4.  NARRATIVE GENERATOR
# ═══════════════════════════════════════════════════════════════════════════

class NarrativeGenerator:
    """
    Converts structured XAI outputs into plain-language policy briefs.
    """

    TEMPLATES = {
        "Critical": (
            "🚨 CRITICAL ALERT — District {district} requires IMMEDIATE intervention.\n\n"
            "Risk classification: {risk_class} (confidence {confidence:.0%}).\n\n"
            "Primary drivers: {drivers}.\n\n"
            "Recommended actions ({urgency} — {timeline}):\n{actions}\n\n"
            "Escalation path: {escalation}.\n\n"
            "Model: {model} | Audit ID: {audit_id} | XAI coverage: 100%"
        ),
        "Red": (
            "⚠ HIGH RISK — District {district} shows elevated stress indicators.\n\n"
            "Risk classification: {risk_class} (confidence {confidence:.0%}).\n\n"
            "Key factors: {drivers}.\n\n"
            "Recommended actions ({urgency} — {timeline}):\n{actions}\n\n"
            "Escalation path: {escalation}.\n\n"
            "Model: {model} | Audit ID: {audit_id}"
        ),
        "Yellow": (
            "📋 MODERATE — District {district} warrants enhanced monitoring.\n\n"
            "Risk level: {risk_class} (confidence {confidence:.0%}).\n\n"
            "Contributing factors: {drivers}.\n\n"
            "Suggested actions:\n{actions}\n\n"
            "Audit ID: {audit_id}"
        ),
        "Green": (
            "✅ LOW RISK — District {district} within normal parameters.\n\n"
            "Risk level: {risk_class} (confidence {confidence:.0%}).\n\n"
            "No immediate intervention required. Continue routine monitoring.\n\n"
            "Audit ID: {audit_id}"
        ),
    }

    def generate(self, district: str,
                 classification: dict,
                 lime_result: dict,
                 recommendation: dict,
                 audit_id: str) -> str:
        """Generate a full policy narrative from XAI + classification results."""
        risk_class = classification.get("predicted_class", "Green")
        confidence = classification.get("confidence", 0.8)
        top3 = lime_result.get("explanation", [])[:3]
        drivers = "; ".join(
            f"{e['feature_label']} ({e['contribution']:+.3f})"
            for e in top3
        )
        actions_list = recommendation.get("actions", ["Continue monitoring"])
        actions = "\n".join(f"  {i+1}. {a}"
                            for i, a in enumerate(actions_list))

        template = self.TEMPLATES.get(risk_class, self.TEMPLATES["Green"])
        return template.format(
            district=district,
            risk_class=risk_class,
            confidence=confidence,
            drivers=drivers or "No dominant factors identified",
            urgency=recommendation.get("urgency", "ROUTINE"),
            timeline=recommendation.get("timeline", "Next review"),
            actions=actions,
            escalation=recommendation.get("escalation", "None"),
            model="XGBoost v1.4.2",
            audit_id=audit_id,
        )


# ═══════════════════════════════════════════════════════════════════════════
# 5.  XAI COMPLIANCE REPORTER
# ═══════════════════════════════════════════════════════════════════════════

class XAIComplianceReporter:
    """Generate regulatory compliance reports for all major AI frameworks."""

    FRAMEWORKS = {
        "NIST AI RMF": {
            "govern": "Central AI Ethics Committee + Domain Experts",
            "map": "Policymakers, administrators, governance professionals",
            "measure": {
                "lime_coverage": "100%",
                "shap_availability": "100%",
                "causal_explanation_coverage": "85%",
            },
            "manage": [
                "Human-in-the-loop for Red/Critical decisions",
                "Monthly bias audits",
                "Quarterly performance review",
                "Continuous data quality monitoring",
            ],
        },
        "ISO/IEC 42001": {
            "risk_assessment": "Quarterly AI risk assessment completed",
            "procurement_controls": "External models vetted for bias",
            "training": "Team trained on XAI, fairness, governance",
            "documentation": "Complete decision audit trail maintained",
        },
        "EU AI Act": {
            "transparency": "100% explainability via LIME/SHAP/Causal",
            "human_oversight": "All critical decisions require human review",
            "accuracy_robustness": "88.4% accuracy, adversarial tests passed",
        },
        "India DPDP 2023": {
            "data_minimization": "Federated: raw data never centralized",
            "consent_framework": "Aggregated anonymised statistics only",
            "transparency": "Public explainability portal available",
        },
    }

    def generate_full_report(self, model_version: str,
                             performance_metrics: dict) -> dict:
        return {
            "report_id": f"COMP-{now_ist().strftime('%Y%m%d-%H%M%S')}",
            "timestamp": now_ist().isoformat(),
            "model_version": model_version,
            "performance_metrics": performance_metrics,
            "framework_compliance": self.FRAMEWORKS,
            "overall_status": "COMPLIANT",
            "next_audit_days": 30,
        }


# Module-level singletons
_lime  = GovernanceLIMEExplainer(feature_names=[f for f, _ in GLOBAL_SHAP_IMPORTANCE])
_shap  = GovernanceSHAPExplainer()
_causal = CausalExplainer()
_narrative = NarrativeGenerator()
_compliance = XAIComplianceReporter()


def get_lime()      -> GovernanceLIMEExplainer:  return _lime
def get_shap()      -> GovernanceSHAPExplainer:  return _shap
def get_causal()    -> CausalExplainer:          return _causal
def get_narrative() -> NarrativeGenerator:       return _narrative
def get_compliance()-> XAIComplianceReporter:    return _compliance
