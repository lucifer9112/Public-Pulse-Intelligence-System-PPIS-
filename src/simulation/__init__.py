"""
PPIS Policy Simulation Laboratory
===================================
Digital Twin · Agent-Based Model · Monte Carlo · Scenario Comparison

Production: scipy, numpy, mesa (ABM)
"""

import random
import math
from typing import List, Dict, Optional
from src.utils import get_logger, clamp, safe_mean, percentile, now_ist
from src.causal import get_cf_simulator

logger = get_logger("ppis.simulation")

POLICY_TYPES = {
    "minimum_wage":        "Minimum Wage Increase",
    "corporate_tax_cut":   "Corporate Tax Reduction",
    "agricultural_subsidy":"Agricultural Subsidy",
    "healthcare_invest":   "Healthcare Investment",
    "education_spend":     "Education Spending",
    "infrastructure":      "Infrastructure Build-out",
    "msme_relief":         "MSME Relief Package",
}


# ═══════════════════════════════════════════════════════════════════════════
# 1.  DIGITAL TWIN SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════

class DigitalTwinSimulator:
    """
    Simulate socio-economic system dynamics under policy interventions.

    AR(1) state-space model calibrated on district-level panel data.
    Each simulation step represents one month.
    """

    BASELINE = {
        "employment_rate": 0.93,
        "inflation":       1.00,
        "consumption":     0.65,
        "migration_rate":  0.05,
        "social_stability":0.72,
        "gdp_growth":      0.060,
    }

    POLICY_SHOCKS = {
        "minimum_wage": {
            "employment_rate": -0.030,   # per 10% wage increase
            "inflation":        0.015,
            "consumption":      0.080,
            "migration_rate":   0.005,
        },
        "corporate_tax_cut": {
            "employment_rate":  0.020,
            "inflation":        0.005,
            "consumption":      0.025,
            "migration_rate":  -0.003,
        },
        "agricultural_subsidy": {
            "employment_rate":  0.015,
            "inflation":       -0.020,
            "consumption":      0.030,
            "migration_rate":  -0.010,
        },
        "healthcare_invest": {
            "employment_rate":  0.008,
            "inflation":        0.002,
            "consumption":      0.015,
            "social_stability": 0.040,
        },
        "msme_relief": {
            "employment_rate":  0.025,
            "inflation":        0.005,
            "consumption":      0.020,
            "migration_rate":  -0.008,
        },
    }

    def __init__(self, baseline: Optional[dict] = None):
        self.baseline = baseline or dict(self.BASELINE)
        self.simulation_history: List[dict] = []

    def _apply_shock(self, state: dict, policy_type: str,
                     magnitude_pct: float) -> dict:
        """Apply immediate policy shock to state."""
        shocks = self.POLICY_SHOCKS.get(policy_type, {})
        scale  = magnitude_pct / 10.0

        new_state = dict(state)
        for metric, shock_per_10pct in shocks.items():
            if metric in new_state:
                new_state[metric] = clamp(
                    new_state[metric] * (1 + shock_per_10pct * scale),
                    0.0, 5.0,
                )
        return new_state

    def _evolve(self, state: dict, t: int) -> dict:
        """AR(1) mean reversion + stochastic noise."""
        new = {}
        for metric, val in state.items():
            base  = self.baseline[metric]
            noise = random.gauss(0, base * 0.015)
            new[metric] = clamp(0.7 * val + 0.3 * base + noise, 0, 5)
        return new

    def _single_trajectory(self, policy_type: str,
                            magnitude_pct: float,
                            months: int) -> dict:
        state = dict(self.baseline)
        traj  = {m: [] for m in state}
        for t in range(months):
            if t == 1:
                state = self._apply_shock(state, policy_type, magnitude_pct)
            state = self._evolve(state, t)
            for m, v in state.items():
                traj[m].append(round(v, 5))
        return traj

    def simulate(self, policy_type: str,
                 magnitude_pct: float = 20.0,
                 months: int = 12,
                 n_simulations: int = 1000) -> dict:
        """
        Run n_simulations Monte Carlo trajectories.

        Returns:
            {
                'summary': { metric: {median, p25, p75, p5, p95} },
                'deltas_pct': { metric: float },
                'verdict': str,
            }
        """
        logger.info(
            f"Running {n_simulations} simulations for "
            f"policy={policy_type}, magnitude={magnitude_pct}%"
        )

        all_trajs: Dict[str, List[List[float]]] = {
            m: [] for m in self.baseline
        }

        for _ in range(n_simulations):
            traj = self._single_trajectory(policy_type, magnitude_pct, months)
            for m, vals in traj.items():
                all_trajs[m].append(vals)

        summary = {}
        for m, mat in all_trajs.items():
            cols = list(zip(*mat))   # time-step columns
            summary[m] = {
                "median": [round(percentile(list(col), 50), 4) for col in cols],
                "p25":    [round(percentile(list(col), 25), 4) for col in cols],
                "p75":    [round(percentile(list(col), 75), 4) for col in cols],
                "p5":     [round(percentile(list(col),  5), 4) for col in cols],
                "p95":    [round(percentile(list(col), 95), 4) for col in cols],
                "final_median": round(percentile(
                    [traj[-1] for traj in mat], 50), 4),
            }

        deltas = {
            m: round(
                (summary[m]["final_median"] - self.baseline[m])
                / (self.baseline[m] + 1e-9) * 100,
                2,
            )
            for m in summary
        }

        verdict = self._assess_verdict(deltas, policy_type)

        result = {
            "policy_type": policy_type,
            "policy_label": POLICY_TYPES.get(policy_type, policy_type),
            "magnitude_pct": magnitude_pct,
            "months": months,
            "n_simulations": n_simulations,
            "summary": summary,
            "deltas_pct": deltas,
            "verdict": verdict,
            "timestamp": now_ist().isoformat(),
        }
        self.simulation_history.append({
            "id": f"SIM-{len(self.simulation_history)+1:04d}",
            "policy": policy_type,
            "magnitude": magnitude_pct,
            "timestamp": now_ist().isoformat(),
        })
        return result

    def _assess_verdict(self, deltas: dict, policy_type: str) -> str:
        emp   = deltas.get("employment_rate", 0)
        cons  = deltas.get("consumption", 0)
        infl  = deltas.get("inflation", 0)
        net   = cons * 0.4 + emp * 0.4 - infl * 0.2

        if net > 2.0:
            return "FAVOURABLE — Positive net welfare impact expected."
        elif net > 0:
            return "MARGINAL — Small positive net impact; monitor closely."
        elif net > -2.0:
            return "CAUTIOUS — Mixed results; consider targeted mitigations."
        else:
            return "ADVERSE — Net welfare loss projected; reconsider policy."

    def compare_policies(self, policies: List[dict],
                         months: int = 12) -> dict:
        """Compare multiple policy scenarios side by side."""
        comparison = []
        for p in policies:
            result = self.simulate(
                p.get("type", "minimum_wage"),
                p.get("magnitude", 20),
                months,
                n_simulations=500,   # faster for comparison
            )
            comparison.append({
                "label": p.get("label", result["policy_label"]),
                "deltas": result["deltas_pct"],
                "verdict": result["verdict"],
            })
        return {"policies": comparison, "months": months}


# ═══════════════════════════════════════════════════════════════════════════
# 2.  AGENT-BASED MODEL  (simplified)
# ═══════════════════════════════════════════════════════════════════════════

class AgentBasedModel:
    """
    Agent-based simulation of district socio-economic dynamics.

    Agents:
      - Household    : income, expenditure, savings, labour supply
      - Firm         : employment, revenue, default probability
      - Government   : policy levers, budget, transfers

    Production: Mesa ABM framework.
    """

    def __init__(self, n_households: int = 10_000,
                 n_firms: int = 500):
        self.n_households = n_households
        self.n_firms = n_firms
        self._households = self._init_households()
        self._firms       = self._init_firms()

    def _init_households(self) -> List[dict]:
        return [
            {
                "income":      round(random.gauss(25000, 8000), 0),
                "employed":    random.random() > 0.08,
                "consumption": round(random.gauss(0.65, 0.10), 3),
                "savings":     round(random.gauss(0.15, 0.05), 3),
            }
            for _ in range(self.n_households)
        ]

    def _init_firms(self) -> List[dict]:
        return [
            {
                "size":           random.choice(["micro", "small", "medium"]),
                "revenue":        round(random.gauss(1_000_000, 500_000), 0),
                "employees":      random.randint(2, 250),
                "default_risk":   round(random.uniform(0.02, 0.15), 3),
            }
            for _ in range(self.n_firms)
        ]

    def step(self, policy: dict) -> dict:
        """
        Advance simulation one time step with a given policy.

        Returns aggregated macro statistics.
        """
        pol_type = policy.get("type", "minimum_wage")
        mag      = policy.get("magnitude", 0.0) / 100

        # Apply policy effects on agents
        for h in self._households:
            if pol_type == "minimum_wage":
                h["income"]      *= (1 + mag * 0.8)
                h["consumption"] = clamp(
                    h["consumption"] * (1 + mag * 0.4), 0, 1)
                h["employed"]    = h["employed"] and random.random() > mag * 0.15

        for f in self._firms:
            if pol_type == "minimum_wage":
                f["default_risk"] = clamp(
                    f["default_risk"] * (1 + mag * 0.6), 0, 1)

        # Aggregate
        emp_rate   = sum(h["employed"] for h in self._households) / self.n_households
        avg_cons   = safe_mean([h["consumption"] for h in self._households])
        avg_income = safe_mean([h["income"] for h in self._households])
        default_rt = safe_mean([f["default_risk"] for f in self._firms])

        return {
            "employment_rate":    round(emp_rate, 4),
            "avg_consumption":    round(avg_cons, 4),
            "avg_income":         round(avg_income, 2),
            "firm_default_rate":  round(default_rt, 4),
            "timestamp":          now_ist().isoformat(),
        }

    def run(self, policy: dict, steps: int = 12) -> List[dict]:
        """Run multi-step simulation."""
        return [self.step(policy) for _ in range(steps)]


# ═══════════════════════════════════════════════════════════════════════════
# 3.  SCENARIO TESTER
# ═══════════════════════════════════════════════════════════════════════════

class ScenarioTester:
    """
    What-if scenario analysis and stress testing.
    """

    def __init__(self):
        self.twin = DigitalTwinSimulator()
        self.abm  = AgentBasedModel(n_households=1_000, n_firms=50)

    def stress_test(self, scenario: str) -> dict:
        """
        Run a predefined stress scenario.

        Scenarios: 'economic_crisis', 'pandemic', 'drought', 'political_unrest'
        """
        shocks = {
            "economic_crisis": {
                "employment_rate": -0.12,
                "inflation":        0.15,
                "consumption":     -0.10,
                "migration_rate":   0.08,
            },
            "pandemic": {
                "employment_rate": -0.20,
                "healthcare_load":  0.40,
                "consumption":     -0.25,
                "migration_rate":  -0.05,
            },
            "drought": {
                "crop_yield":      -0.35,
                "inflation":        0.12,
                "migration_rate":   0.15,
                "employment_rate": -0.08,
            },
            "political_unrest": {
                "social_stability": -0.30,
                "consumption":      -0.08,
                "employment_rate":  -0.04,
            },
        }

        shock = shocks.get(scenario, {})
        state = dict(self.twin.baseline)
        for m, s in shock.items():
            if m in state:
                state[m] = clamp(state[m] + s, 0, 5)

        return {
            "scenario": scenario,
            "shocked_state": state,
            "severity": round(
                sum(abs(v) for v in shock.values()) / len(shock), 4
            ) if shock else 0,
            "recovery_months_estimate": random.randint(6, 24),
        }

    def run_all_scenarios(self) -> List[dict]:
        return [self.stress_test(s)
                for s in ["economic_crisis", "pandemic", "drought",
                          "political_unrest"]]


# Module-level singletons
_twin     = DigitalTwinSimulator()
_abm      = AgentBasedModel(n_households=2_000, n_firms=100)
_scenario = ScenarioTester()


def get_simulator()      -> DigitalTwinSimulator: return _twin
def get_abm()            -> AgentBasedModel:      return _abm
def get_scenario_tester()-> ScenarioTester:       return _scenario
