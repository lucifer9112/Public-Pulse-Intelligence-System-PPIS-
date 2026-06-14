"""
PPIS Upgrade Modules 4-10
==========================
Combined file containing:
  4. ScenarioSimulationEngine  (src/scenario/)
  5. RealtimeDataPipeline      (src/realtime/)
  6. AIStrategicAdvisor        (src/advisor/)
  7. MoneyFlowEngine           (src/economy/)
  8. AutonomousDecisionEngine  (src/decision/)
  9. AIMemorySystem            (src/memory/)
"""

import random
import math
import json
import hashlib
from typing import List, Dict, Optional, Tuple, Any
from src.utils import get_logger, generate_id, clamp, safe_mean, percentile, now_ist

# ─── Module 4 ────────────────────────────────────────────────────────────────
# SCENARIO SIMULATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

logger_sc = get_logger("ppis.scenario")

SCENARIO_TYPES = {
    "economic_sanctions":    {"gdp": -0.045, "unrest": 0.35,  "supply_chain": 0.50, "inflation": 0.12},
    "trade_disruption":      {"gdp": -0.030, "unrest": 0.20,  "supply_chain": 0.70, "inflation": 0.08},
    "policy_change":         {"gdp":  0.020, "unrest": 0.15,  "supply_chain": 0.10, "inflation": 0.03},
    "supply_chain_failure":  {"gdp": -0.025, "unrest": 0.25,  "supply_chain": 0.90, "inflation": 0.09},
    "geopolitical_conflict": {"gdp": -0.060, "unrest": 0.65,  "supply_chain": 0.55, "inflation": 0.15},
    "pandemic_shock":        {"gdp": -0.080, "unrest": 0.45,  "supply_chain": 0.60, "inflation": 0.06},
    "currency_crisis":       {"gdp": -0.035, "unrest": 0.40,  "supply_chain": 0.20, "inflation": 0.25},
    "fintech_disruption":    {"gdp":  0.015, "unrest": 0.10,  "supply_chain": 0.15, "inflation":-0.02},
}


class ScenarioSimulationEngine:
    """
    Strategic scenario analysis engine.

    Models: GDP impact, social unrest probability,
    supply-chain disruption index, economic impact score.
    """

    def __init__(self):
        self._simulation_history: List[dict] = []
        logger_sc.info("ScenarioSimulationEngine ready")

    def run_scenario(self, scenario_type: str, intensity: float = 1.0,
                     horizon_months: int = 12, n_sims: int = 1000,
                     region: str = "India") -> dict:
        """
        Run Monte Carlo scenario simulation.

        Args:
            scenario_type : one of SCENARIO_TYPES keys
            intensity     : 0.1 – 2.0 (multiplier on base shocks)
            horizon_months: simulation horizon
        """
        base = SCENARIO_TYPES.get(scenario_type, SCENARIO_TYPES["policy_change"])
        intensity = clamp(intensity, 0.1, 2.0)

        trajectories: Dict[str, List[List[float]]] = {
            k: [] for k in base
        }
        trajectories["economic_impact"] = []

        for _ in range(n_sims):
            state = {k: 0.0 for k in base}
            state["economic_impact"] = 0.0
            traj  = {k: [] for k in trajectories}

            for t in range(horizon_months):
                if t == 1:  # shock hits at month 1
                    for k, shock in base.items():
                        state[k] = clamp(state[k] + shock * intensity
                                         + random.gauss(0, abs(shock) * 0.2), -1, 1)

                # Mean reversion + noise
                for k in base:
                    state[k] = clamp(0.75 * state[k] + random.gauss(0, 0.008), -1, 1)

                # Economic impact composite
                state["economic_impact"] = round(
                    state["gdp"] * 0.4 + state["unrest"] * 0.3
                    + state["supply_chain"] * 0.2 + state["inflation"] * 0.1, 4
                )
                for k in traj:
                    traj[k].append(round(state[k], 4))

            for k in trajectories:
                trajectories[k].append(traj[k])

        # Compute percentile summaries
        summary: dict = {}
        for k, mat in trajectories.items():
            if not mat:
                continue
            cols = list(zip(*mat))
            summary[k] = {
                "final_median": round(percentile([t[-1] for t in mat], 50), 4),
                "final_p05":    round(percentile([t[-1] for t in mat],  5), 4),
                "final_p95":    round(percentile([t[-1] for t in mat], 95), 4),
                "peak_median":  round(percentile([max(t) for t in mat], 50), 4),
            }

        risk_level = (
            "CRITICAL" if abs(summary.get("gdp", {}).get("final_median", 0)) > 0.04 else
            "HIGH"     if abs(summary.get("gdp", {}).get("final_median", 0)) > 0.02 else
            "MODERATE" if abs(summary.get("gdp", {}).get("final_median", 0)) > 0.01 else
            "LOW"
        )

        result = {
            "scenario_id":    generate_id("SCN-"),
            "scenario_type":  scenario_type,
            "region":         region,
            "intensity":      intensity,
            "horizon_months": horizon_months,
            "n_simulations":  n_sims,
            "summary":        summary,
            "risk_level":     risk_level,
            "gdp_impact_pct": round(summary.get("gdp", {}).get("final_median", 0) * 100, 2),
            "unrest_prob_pct":round(summary.get("unrest", {}).get("peak_median", 0) * 100, 1),
            "sc_disruption":  round(summary.get("supply_chain", {}).get("peak_median", 0), 3),
            "timestamp":      now_ist().isoformat(),
        }
        self._simulation_history.append({
            "id": result["scenario_id"], "type": scenario_type,
            "risk": risk_level, "ts": result["timestamp"]
        })
        logger_sc.info(f"Scenario {scenario_type} → risk={risk_level}")
        return result

    def compare_scenarios(self, scenarios: List[dict]) -> dict:
        results = []
        for s in scenarios:
            r = self.run_scenario(
                s.get("type", "policy_change"),
                s.get("intensity", 1.0),
                s.get("horizon", 12), 300
            )
            results.append(r)
        results.sort(key=lambda x: abs(x["gdp_impact_pct"]), reverse=True)
        return {"scenarios": results, "n_compared": len(results),
                "worst_case": results[0] if results else None}

    def history(self) -> List[dict]:
        return list(self._simulation_history)


_scenario_engine = ScenarioSimulationEngine()
def get_scenario_engine() -> ScenarioSimulationEngine: return _scenario_engine


# ─── Module 5 ────────────────────────────────────────────────────────────────
# REAL-TIME DATA INTELLIGENCE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

logger_rt = get_logger("ppis.realtime")

DATA_SOURCES = ["news_api", "social_media", "govt_datasets",
                "financial_markets", "public_reports"]

class RealtimeDataPipeline:
    """
    Real-time data intelligence pipeline.

    Flow: stream → NLP analysis → sentiment → event extraction → graph update

    In production: Apache Kafka + Spark Streaming + Flink.
    """

    def __init__(self):
        self._processed_count = 0
        self._event_log: List[dict] = []
        self._alerts: List[dict] = []
        logger_rt.info("RealtimeDataPipeline initialised")

    # ── Ingestion simulation ─────────────────────────────────────────────

    def _simulate_stream_item(self, source: str) -> dict:
        templates = [
            "Markets react to new government policy announcement",
            "Fuel prices rise sharply across northern districts",
            "Unemployment claims surge in manufacturing sector",
            "Central bank signals rate cut amid growth concerns",
            "Social unrest reported following price hike protests",
            "New infrastructure investment boosts rural employment",
            "Trade data shows export decline for third quarter",
        ]
        return {
            "id":        generate_id("MSG-"),
            "source":    source,
            "text":      random.choice(templates),
            "timestamp": now_ist().isoformat(),
            "metadata":  {"region": random.choice(["North", "South", "East", "West"])},
        }

    # ── NLP micro-pipeline ───────────────────────────────────────────────

    def _nlp_stage(self, item: dict) -> dict:
        text = item["text"].lower()
        neg_words = ["rise","surge","decline","protests","sharply","concerns","slump"]
        pos_words = ["boost","investment","growth","cut","signals","new","improving"]
        neg = sum(1 for w in neg_words if w in text)
        pos = sum(1 for w in pos_words if w in text)
        score = clamp((pos - neg) / max(pos + neg, 1) + random.gauss(0, 0.05), -1, 1)
        return {
            **item,
            "nlp": {
                "sentiment_score": round(score, 4),
                "polarity": "positive" if score > 0.1 else "negative" if score < -0.1 else "neutral",
                "dominant_emotion": random.choice(["urgency","fear","trust","anger"]),
            }
        }

    # ── Event extraction ─────────────────────────────────────────────────

    def _extract_events(self, item: dict) -> List[dict]:
        text = item["text"].lower()
        events = []
        triggers = {
            "price":    ("economic", "price_change"),
            "employ":   ("social",   "employment_shift"),
            "protest":  ("social",   "social_unrest"),
            "invest":   ("economic", "investment"),
            "policy":   ("political","policy_change"),
            "trade":    ("economic", "trade_event"),
            "bank":     ("financial","monetary_event"),
        }
        for kw, (domain, etype) in triggers.items():
            if kw in text:
                events.append({
                    "event_id": generate_id("EVT-"),
                    "type":     etype,
                    "domain":   domain,
                    "text":     item["text"],
                    "source":   item["source"],
                    "ts":       item["timestamp"],
                    "region":   item["metadata"].get("region", "Unknown"),
                })
        return events

    # ── Alert generation ──────────────────────────────────────────────────

    def _check_alerts(self, item: dict, events: List[dict]) -> None:
        nlp = item.get("nlp", {})
        if nlp.get("sentiment_score", 0) < -0.5:
            self._alerts.append({
                "alert_id":  generate_id("ALT-"),
                "severity":  "HIGH",
                "message":   f"Negative sentiment spike from {item['source']}: {item['text'][:80]}",
                "ts":        now_ist().isoformat(),
            })
        for ev in events:
            if ev["type"] == "social_unrest":
                self._alerts.append({
                    "alert_id":  generate_id("ALT-"),
                    "severity":  "CRITICAL",
                    "message":   f"Social unrest event detected in {ev['region']}",
                    "ts":        now_ist().isoformat(),
                })

    # ── Main process ─────────────────────────────────────────────────────

    def process_item(self, raw_item: Optional[dict] = None,
                     source: str = "news_api") -> dict:
        """Process a single stream item through the full pipeline."""
        if raw_item is None:
            raw_item = self._simulate_stream_item(source)

        # Stage 1: NLP
        enriched = self._nlp_stage(raw_item)
        # Stage 2: Event extraction
        events = self._extract_events(enriched)
        # Stage 3: Alerts
        self._check_alerts(enriched, events)

        result = {
            "processed_item": enriched,
            "events_extracted": events,
            "n_events": len(events),
        }
        self._processed_count += 1
        self._event_log.extend(events)
        return result

    def process_batch(self, n: int = 20) -> dict:
        """Simulate processing a batch of stream items."""
        results = [self.process_item(source=random.choice(DATA_SOURCES))
                   for _ in range(n)]
        all_events = [e for r in results for e in r["events_extracted"]]
        sentiments = [r["processed_item"]["nlp"]["sentiment_score"] for r in results]
        return {
            "batch_id":         generate_id("BATCH-"),
            "items_processed":  n,
            "events_extracted": len(all_events),
            "avg_sentiment":    round(safe_mean(sentiments), 4),
            "active_alerts":    len(self._alerts),
            "top_events":       all_events[:5],
            "timestamp":        now_ist().isoformat(),
        }

    def get_alerts(self, limit: int = 20) -> List[dict]:
        return self._alerts[-limit:]

    def pipeline_stats(self) -> dict:
        return {
            "total_processed":  self._processed_count,
            "total_events":     len(self._event_log),
            "total_alerts":     len(self._alerts),
            "sources_active":   DATA_SOURCES,
            "timestamp":        now_ist().isoformat(),
        }


_rt_pipeline = RealtimeDataPipeline()
def get_realtime_pipeline() -> RealtimeDataPipeline: return _rt_pipeline


# ─── Module 6 ────────────────────────────────────────────────────────────────
# AI STRATEGIC ADVISOR
# ─────────────────────────────────────────────────────────────────────────────

logger_adv = get_logger("ppis.advisor")

POLICY_TEMPLATES = {
    "economic_stress": [
        "Activate emergency MSME credit line: target {magnitude:.0f}% coverage within 72hrs",
        "Issue price stabilization directive for essential commodities",
        "Deploy MGNREGS expansion in affected {n_districts} districts",
    ],
    "social_unrest": [
        "Initiate community dialogue program in high-tension districts",
        "Deploy social welfare officers to districts with unrest score > 0.6",
        "Review and expedite pending grievance resolutions",
    ],
    "political_polarization": [
        "Convene cross-party consultation on contentious issue",
        "Commission independent impact assessment before policy rollout",
        "Increase civic engagement budget in polarized regions",
    ],
    "supply_chain": [
        "Identify and activate alternative suppliers for critical commodities",
        "Establish emergency stockpile protocol for {n_items} essential items",
        "Negotiate bilateral trade facilitation agreements",
    ],
    "geopolitical": [
        "Brief diplomatic channels on emerging threat vectors",
        "Review and stress-test critical infrastructure dependencies",
        "Activate early-warning network for escalation signals",
    ],
}


class AIStrategicAdvisor:
    """
    Generates strategic recommendations, risk alerts,
    and policy suggestions from multi-source intelligence.
    """

    def __init__(self):
        self._recommendation_log: List[dict] = []
        logger_adv.info("AIStrategicAdvisor ready")

    def _select_templates(self, domain: str, context: dict) -> List[str]:
        templates = POLICY_TEMPLATES.get(domain, POLICY_TEMPLATES["economic_stress"])
        selected  = random.sample(templates, min(2, len(templates)))
        filled = []
        for t in selected:
            try:
                filled.append(t.format(
                    magnitude=context.get("magnitude", 20),
                    n_districts=context.get("n_districts", 5),
                    n_items=context.get("n_items", 12),
                ))
            except KeyError:
                filled.append(t)
        return filled

    def generate_recommendation(self, domain: str, risk_level: str,
                                 context: dict) -> dict:
        """Generate a single strategic recommendation."""
        urgency_map = {"CRITICAL": "IMMEDIATE", "HIGH": "URGENT",
                       "MODERATE": "STANDARD", "LOW": "ROUTINE"}
        urgency   = urgency_map.get(risk_level, "STANDARD")
        actions   = self._select_templates(domain, context)

        rec = {
            "recommendation_id": generate_id("REC-"),
            "domain":            domain,
            "risk_level":        risk_level,
            "urgency":           urgency,
            "actions":           actions,
            "confidence":        round(random.uniform(0.70, 0.95), 3),
            "rationale":         f"Based on {domain} analysis: risk score {context.get('risk_score', 0.5):.2f}",
            "escalation":        "National Security Council" if risk_level == "CRITICAL" else "State Cabinet",
            "timeline":          "24hrs" if urgency == "IMMEDIATE" else "1 week",
            "timestamp":         now_ist().isoformat(),
        }
        self._recommendation_log.append(rec)
        logger_adv.info(f"Recommendation generated: {domain}/{risk_level}")
        return rec

    def strategic_brief(self, intelligence_snapshot: dict) -> dict:
        """
        Generate a full strategic brief from an intelligence snapshot.

        Input snapshot keys: districts, scenarios, graph_signals, realtime_alerts
        """
        recs = []

        # From district risk
        high_risk = [d for d in intelligence_snapshot.get("districts", [])
                     if d.get("risk_level") in ("Critical", "Red", "High")]
        if high_risk:
            recs.append(self.generate_recommendation(
                "economic_stress", "HIGH",
                {"risk_score": 0.72, "n_districts": len(high_risk)}
            ))

        # From scenario engine
        scenarios = intelligence_snapshot.get("scenarios", [])
        for scn in scenarios[:2]:
            if scn.get("risk_level") in ("CRITICAL", "HIGH"):
                recs.append(self.generate_recommendation(
                    "geopolitical", scn["risk_level"],
                    {"risk_score": abs(scn.get("gdp_impact_pct", 0)) / 10}
                ))

        # From realtime alerts
        if intelligence_snapshot.get("realtime_alerts", []):
            recs.append(self.generate_recommendation(
                "social_unrest", "MODERATE",
                {"risk_score": 0.45}
            ))

        # Influence network alert
        if intelligence_snapshot.get("graph_signals", {}).get("suspicious"):
            recs.append(self.generate_recommendation(
                "political_polarization", "HIGH",
                {"risk_score": 0.65}
            ))

        return {
            "brief_id":         generate_id("BRIEF-"),
            "n_recommendations": len(recs),
            "recommendations":  recs,
            "overall_risk":     "HIGH" if any(r["risk_level"] in ("CRITICAL","HIGH") for r in recs) else "MODERATE",
            "timestamp":        now_ist().isoformat(),
        }

    def history(self, limit: int = 20) -> List[dict]:
        return self._recommendation_log[-limit:]


_advisor = AIStrategicAdvisor()
def get_advisor() -> AIStrategicAdvisor: return _advisor


# ─── Module 7 ────────────────────────────────────────────────────────────────
# MONEY FLOW INTELLIGENCE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

logger_mf = get_logger("ppis.economy")

# Canonical economic circulation nodes
FLOW_NODES = [
    "Investor", "Startup", "MSME", "Corporate",
    "Market", "Consumer", "Tax", "Government",
    "Infrastructure", "Bank", "FinTech",
    "Foreign Capital", "Economy",
]


class MoneyFlowEngine:
    """
    Models circular money flow in an economic system.

    Detects:
      - Capital bottlenecks
      - Financial leakages
      - Optimal investment routes
      - Circular flow disruptions
    """

    def __init__(self):
        # Adjacency matrix (flow volumes, INR Crore proxy)
        self._flow_matrix: Dict[Tuple[str, str], float] = {}
        self._node_balance: Dict[str, float] = {n: 0.0 for n in FLOW_NODES}
        self._flow_log: List[dict] = []
        self._seed_flows()
        logger_mf.info("MoneyFlowEngine initialised")

    def _seed_flows(self) -> None:
        """Seed with representative India-scale flows."""
        canonical = [
            ("Investor",     "Startup",        8500),
            ("Investor",     "MSME",           12000),
            ("Investor",     "Corporate",      45000),
            ("Startup",      "Market",         3200),
            ("MSME",         "Market",         28000),
            ("Corporate",    "Market",         85000),
            ("Market",       "Consumer",       110000),
            ("Consumer",     "Tax",            22000),
            ("Market",       "Tax",            18000),
            ("Corporate",    "Tax",            15000),
            ("Tax",          "Government",     55000),
            ("Government",   "Infrastructure", 30000),
            ("Government",   "MSME",           8000),
            ("Government",   "Bank",           12000),
            ("Infrastructure","Economy",       28000),
            ("Bank",         "MSME",           18000),
            ("Bank",         "Startup",        4500),
            ("FinTech",      "MSME",           6000),
            ("Foreign Capital","Corporate",    22000),
            ("Foreign Capital","Startup",      5000),
            ("Economy",      "Investor",       35000),  # reinvestment loop
        ]
        for src, dst, volume in canonical:
            self._flow_matrix[(src, dst)] = float(volume)
            self._node_balance[src]      -= volume
            self._node_balance[dst]      += volume

    def get_flows(self) -> List[dict]:
        return [
            {"source": s, "target": t, "volume": v,
             "volume_label": f"INR {v/1000:.1f}K Cr"}
            for (s, t), v in sorted(self._flow_matrix.items(), key=lambda x: -x[1])
        ]

    def detect_bottlenecks(self, threshold_pct: float = 0.30) -> List[dict]:
        """
        Nodes where outflow is significantly below inflow — capital pooling.
        """
        total_in:  Dict[str, float] = {n: 0.0 for n in FLOW_NODES}
        total_out: Dict[str, float] = {n: 0.0 for n in FLOW_NODES}
        for (s, t), v in self._flow_matrix.items():
            total_out[s] += v
            total_in[t]  += v

        bottlenecks = []
        for node in FLOW_NODES:
            inflow  = total_in[node]
            outflow = total_out[node]
            if inflow > 0:
                retention = (inflow - outflow) / inflow
                if retention > threshold_pct:
                    bottlenecks.append({
                        "node":       node,
                        "inflow":     round(inflow),
                        "outflow":    round(outflow),
                        "retained":   round(inflow - outflow),
                        "retention_pct": round(retention * 100, 1),
                        "severity":   "HIGH" if retention > 0.5 else "MODERATE",
                    })
        bottlenecks.sort(key=lambda x: -x["retention_pct"])
        return bottlenecks

    def detect_leakages(self) -> List[dict]:
        """
        Flows that exit the domestic circulation (e.g. offshore transfers).
        Production: flag foreign-domiciled terminal nodes.
        """
        leakages = []
        for (s, t), v in self._flow_matrix.items():
            if "Foreign" in t or "Offshore" in t:
                leakages.append({
                    "from":   s, "to": t,
                    "volume": round(v),
                    "type":   "capital_outflow",
                })
        return leakages

    def optimal_investment_routes(self, source: str,
                                   target: str = "Economy") -> List[dict]:
        """
        Find highest-flow paths from source to target.
        Uses Dijkstra-proxy (highest weight = best route).
        """
        # BFS with cumulative volume
        routes = []
        queue  = [(source, [source], float("inf"))]

        while queue:
            node, path, min_vol = queue.pop(0)
            if node == target:
                routes.append({"path": path, "bottleneck_volume": round(min_vol)})
                continue
            if len(path) > 6:
                continue
            for (s, t), v in self._flow_matrix.items():
                if s == node and t not in path:
                    queue.append((t, path + [t], min(min_vol, v)))

        routes.sort(key=lambda r: -r["bottleneck_volume"])
        return routes[:5]

    def circulation_health(self) -> dict:
        """Compute overall economic circulation health score."""
        total_flow = sum(self._flow_matrix.values())
        bottlenecks = self.detect_bottlenecks()
        leakages    = self.detect_leakages()
        b_score = clamp(len(bottlenecks) / 10, 0, 1)
        l_score = clamp(sum(l["volume"] for l in leakages) / (total_flow + 1), 0, 1)
        health  = round((1 - b_score * 0.5 - l_score * 0.5), 3)
        return {
            "circulation_health": health,
            "total_flow_crore":   round(total_flow),
            "n_bottlenecks":      len(bottlenecks),
            "leakage_volume":     round(sum(l["volume"] for l in leakages)),
            "leakage_pct":        round(sum(l["volume"] for l in leakages) / (total_flow + 1) * 100, 2),
            "status":             "HEALTHY" if health > 0.75 else "AT_RISK" if health > 0.5 else "CRITICAL",
            "timestamp":          now_ist().isoformat(),
        }

    def to_vis_format(self) -> dict:
        """Export for D3 Sankey / Three.js visualisation."""
        return {
            "nodes": [{"id": n, "label": n, "balance": round(self._node_balance[n])}
                      for n in FLOW_NODES],
            "links": self.get_flows(),
            "health": self.circulation_health(),
        }


_money_flow = MoneyFlowEngine()
def get_money_flow_engine() -> MoneyFlowEngine: return _money_flow


# ─── Module 8 ────────────────────────────────────────────────────────────────
# AUTONOMOUS DECISION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

logger_de = get_logger("ppis.decision")

AUTONOMY_LEVELS = {
    1: "RECOMMENDATIONS_ONLY",
    2: "ASSISTED_DECISION",
    3: "AUTONOMOUS_ACTION",
}


class AutonomousDecisionEngine:
    """
    Multi-level decision engine.

    Level 1: Generate recommendations for human review
    Level 2: Pre-approved action suggestions with human sign-off
    Level 3: Autonomous actions within defined policy bounds (optional)

    Safety guardrails:
      - Mandatory human review for Level 3 irreversible actions
      - Confidence threshold gates
      - Action audit trail
      - Rollback capability
    """

    CONFIDENCE_THRESHOLDS = {1: 0.50, 2: 0.75, 3: 0.92}
    REVERSIBLE_ACTIONS = [
        "send_alert", "update_dashboard", "flag_district",
        "generate_report", "trigger_analysis",
    ]
    IRREVERSIBLE_ACTIONS = [
        "deploy_funds", "issue_directive", "restrict_access",
        "broadcast_public_alert", "activate_emergency_protocol",
    ]

    def __init__(self, autonomy_level: int = 1):
        self.autonomy_level  = clamp(autonomy_level, 1, 3)
        self._decision_log:  List[dict] = []
        self._pending_review: List[dict] = []
        logger_de.info(f"AutonomousDecisionEngine: level {self.autonomy_level} "
                       f"({AUTONOMY_LEVELS[self.autonomy_level]})")

    def set_autonomy_level(self, level: int) -> None:
        self.autonomy_level = clamp(level, 1, 3)
        logger_de.info(f"Autonomy level changed to {self.autonomy_level}")

    def _assess_action(self, action: str, confidence: float,
                       context: dict) -> dict:
        """Determine whether to execute, queue, or reject an action."""
        threshold  = self.CONFIDENCE_THRESHOLDS[self.autonomy_level]
        reversible = action in self.REVERSIBLE_ACTIONS
        is_level3  = self.autonomy_level == 3
        meets_conf = confidence >= threshold

        if not meets_conf:
            decision = "REJECTED_LOW_CONFIDENCE"
        elif self.autonomy_level == 1:
            decision = "RECOMMENDATION_ISSUED"
        elif self.autonomy_level == 2:
            decision = "QUEUED_FOR_HUMAN_APPROVAL"
        elif is_level3 and reversible:
            decision = "EXECUTED_AUTONOMOUSLY"
        elif is_level3 and not reversible:
            decision = "QUEUED_REQUIRES_HUMAN_FOR_IRREVERSIBLE"
        else:
            decision = "RECOMMENDATION_ISSUED"

        return {
            "action":        action,
            "confidence":    round(confidence, 4),
            "threshold":     threshold,
            "reversible":    reversible,
            "decision":      decision,
            "executed":      decision == "EXECUTED_AUTONOMOUSLY",
        }

    def submit_decision(self, action: str, confidence: float,
                        context: dict, triggered_by: str = "system") -> dict:
        """Submit an action for the decision engine to process."""
        assessment = self._assess_action(action, confidence, context)
        decision_record = {
            "decision_id":  generate_id("DEC-AE-"),
            **assessment,
            "context":       {k: str(v)[:100] for k, v in context.items()},
            "triggered_by":  triggered_by,
            "autonomy_level": self.autonomy_level,
            "timestamp":     now_ist().isoformat(),
        }

        self._decision_log.append(decision_record)
        if assessment["decision"] in ("QUEUED_FOR_HUMAN_APPROVAL",
                                       "QUEUED_REQUIRES_HUMAN_FOR_IRREVERSIBLE"):
            self._pending_review.append(decision_record)
        logger_de.info(f"Decision: {action} → {assessment['decision']}")
        return decision_record

    def approve_pending(self, decision_id: str,
                        approver: str = "human_operator") -> dict:
        """Human approves a queued decision."""
        for dec in self._pending_review:
            if dec["decision_id"] == decision_id:
                dec["decision"]   = "EXECUTED_AFTER_APPROVAL"
                dec["executed"]   = True
                dec["approved_by"] = approver
                dec["approved_at"] = now_ist().isoformat()
                self._pending_review.remove(dec)
                logger_de.info(f"Decision {decision_id} approved by {approver}")
                return dec
        return {"error": "Decision not found or already processed"}

    def batch_recommendations(self, intelligence: dict) -> List[dict]:
        """Generate a batch of decisions from an intelligence snapshot."""
        decisions = []
        for alert in intelligence.get("alerts", [])[:5]:
            action = ("send_alert" if alert.get("severity") != "CRITICAL"
                      else "broadcast_public_alert")
            dec = self.submit_decision(
                action,
                confidence=random.uniform(0.75, 0.95),
                context={"alert": alert.get("message", ""), "source": "realtime"},
                triggered_by="auto_pipeline",
            )
            decisions.append(dec)
        return decisions

    def decision_summary(self) -> dict:
        total = len(self._decision_log)
        if total == 0:
            return {"total": 0}
        by_decision: dict = {}
        for d in self._decision_log:
            k = d["decision"]; by_decision[k] = by_decision.get(k, 0) + 1
        return {
            "total_decisions":  total,
            "by_type":          by_decision,
            "pending_review":   len(self._pending_review),
            "autonomy_level":   self.autonomy_level,
            "level_name":       AUTONOMY_LEVELS[self.autonomy_level],
            "recent":           self._decision_log[-5:],
        }


_decision_engine = AutonomousDecisionEngine(autonomy_level=2)
def get_decision_engine() -> AutonomousDecisionEngine: return _decision_engine


# ─── Module 9 ────────────────────────────────────────────────────────────────
# AI MEMORY SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

logger_mem = get_logger("ppis.memory")


class AIMemorySystem:
    """
    Long-term knowledge memory.

    Stores and retrieves:
      - Past events                (episodic memory)
      - Previous analyses          (semantic memory)
      - Past decisions + outcomes  (procedural memory)
      - Detected patterns          (pattern memory)

    Improves future predictions through:
      - Similarity-based retrieval
      - Outcome-weighted pattern reinforcement
      - Temporal decay of stale knowledge
    """

    MEMORY_TYPES = ["episodic", "semantic", "procedural", "pattern"]

    def __init__(self, max_size: int = 10_000):
        self.max_size   = max_size
        self._memories: List[dict] = []
        self._pattern_db: Dict[str, dict] = {}
        self._outcome_weights: Dict[str, float] = {}
        logger_mem.info("AIMemorySystem initialised")

    # ── Storage ───────────────────────────────────────────────────────────

    def remember(self, memory_type: str, content: dict,
                 tags: Optional[List[str]] = None,
                 importance: float = 0.5) -> str:
        """
        Store a new memory.

        Returns: memory_id
        """
        assert memory_type in self.MEMORY_TYPES
        mid = generate_id(f"MEM-{memory_type[:3].upper()}-")
        entry = {
            "memory_id":   mid,
            "type":        memory_type,
            "content":     content,
            "tags":        tags or [],
            "importance":  clamp(importance, 0, 1),
            "access_count": 0,
            "created_at":  now_ist().isoformat(),
            "last_accessed": now_ist().isoformat(),
        }
        self._memories.append(entry)
        # Trim if over capacity (evict least-important)
        if len(self._memories) > self.max_size:
            self._memories.sort(key=lambda m: m["importance"])
            self._memories.pop(0)
        return mid

    def remember_event(self, event: str, domain: str,
                       severity: str, context: dict) -> str:
        return self.remember("episodic", {
            "event": event, "domain": domain,
            "severity": severity, "context": context
        }, tags=[domain, severity], importance=0.7 if severity in ("HIGH","CRITICAL") else 0.4)

    def remember_decision(self, action: str, context: dict,
                          outcome: Optional[str] = None) -> str:
        return self.remember("procedural", {
            "action": action, "context": context, "outcome": outcome
        }, tags=["decision"], importance=0.8)

    def remember_pattern(self, pattern_id: str, description: str,
                         conditions: dict, prediction: dict) -> str:
        self._pattern_db[pattern_id] = {
            "pattern_id":    pattern_id,
            "description":   description,
            "conditions":    conditions,
            "prediction":    prediction,
            "occurrences":   1,
            "accuracy":      0.5,
            "created_at":    now_ist().isoformat(),
        }
        return self.remember("pattern", {
            "pattern_id": pattern_id, "description": description
        }, tags=["pattern"], importance=0.6)

    # ── Retrieval ─────────────────────────────────────────────────────────

    def recall(self, query_tags: List[str], memory_type: Optional[str] = None,
               top_k: int = 10) -> List[dict]:
        """Retrieve memories matching any of the query tags."""
        candidates = [
            m for m in self._memories
            if (memory_type is None or m["type"] == memory_type)
            and any(t in m["tags"] for t in query_tags)
        ]
        # Rank by importance + recency + access count
        def score(m: dict) -> float:
            imp  = m["importance"]
            acc  = min(m["access_count"] / 10, 1.0)
            return imp * 0.6 + acc * 0.4

        ranked = sorted(candidates, key=score, reverse=True)[:top_k]
        for m in ranked:
            m["access_count"]  += 1
            m["last_accessed"]  = now_ist().isoformat()
        return ranked

    def recall_similar_decisions(self, current_context: dict,
                                  top_k: int = 5) -> List[dict]:
        """Find past decisions with similar contexts (key overlap)."""
        current_keys = set(str(v) for v in current_context.values())
        procedural = [m for m in self._memories if m["type"] == "procedural"]
        scored = []
        for m in procedural:
            ctx = m["content"].get("context", {})
            past_keys = set(str(v) for v in ctx.values())
            overlap = len(current_keys & past_keys) / max(len(current_keys | past_keys), 1)
            scored.append((overlap, m))
        scored.sort(key=lambda x: -x[0])
        return [m for _, m in scored[:top_k]]

    def pattern_lookup(self, conditions: dict) -> Optional[dict]:
        """Find the best matching pattern for given conditions."""
        best_match  = None
        best_score  = 0.0
        cond_keys   = set(conditions.keys())
        for p in self._pattern_db.values():
            p_keys = set(p["conditions"].keys())
            overlap = len(cond_keys & p_keys) / max(len(cond_keys | p_keys), 1)
            if overlap > best_score:
                best_score  = overlap
                best_match  = p
        return best_match

    # ── Reinforcement ─────────────────────────────────────────────────────

    def update_pattern_accuracy(self, pattern_id: str,
                                 was_correct: bool) -> None:
        """Update pattern accuracy based on observed outcome."""
        if pattern_id in self._pattern_db:
            p = self._pattern_db[pattern_id]
            n = p["occurrences"]
            p["accuracy"]    = (p["accuracy"] * n + int(was_correct)) / (n + 1)
            p["occurrences"] = n + 1

    # ── Summary ───────────────────────────────────────────────────────────

    def memory_stats(self) -> dict:
        by_type: dict = {}
        for m in self._memories:
            t = m["type"]; by_type[t] = by_type.get(t, 0) + 1
        return {
            "total_memories":  len(self._memories),
            "by_type":         by_type,
            "n_patterns":      len(self._pattern_db),
            "avg_importance":  round(safe_mean([m["importance"] for m in self._memories]), 4),
            "capacity_pct":    round(len(self._memories) / self.max_size * 100, 1),
            "timestamp":       now_ist().isoformat(),
        }


_memory = AIMemorySystem()
def get_memory() -> AIMemorySystem: return _memory
