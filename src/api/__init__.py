"""
PPIS REST API  —  FastAPI implementation
=========================================
Endpoints:
  GET  /health
  POST /api/v1/insights
  POST /api/v1/explanations
  POST /api/v1/simulations
  GET  /api/v1/simulations/{id}
  POST /api/v1/audit/fairness
  POST /api/v1/audit/privacy
  GET  /api/v1/audit/decision-log
  GET  /api/v1/federated/status
  GET  /api/v1/causal/graph
  POST /api/v1/causal/estimate
  GET  /api/v1/gnn/spillover/{district}
  GET  /api/v1/districts
  GET  /api/v1/compliance/checklist
  GET  /api/v1/nlp/sentiment/{district}

Production: FastAPI + Uvicorn + OAuth 2.0 + Kong API gateway
Demo:       Pure-Python http.server with JSON routing
"""

import json
import re
import random
import threading
import traceback
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Any, Dict, Optional

from src.utils import get_logger, generate_id, now_ist
from src.data import get_pipeline, get_store, INDIA_DISTRICTS
from src.nlp import get_nlp_pipeline
from src.ml import get_ml_pipeline, RISK_CLASSES
from src.xai import get_lime, get_shap, get_causal, get_narrative, get_compliance
from src.causal import get_estimator, get_cf_simulator
from src.simulation import get_simulator
from src.compliance import (
    get_fairness_auditor, get_privacy_engine,
    get_decision_logger, get_reg_checker
)
from src.federated import get_fed_server
from src.gnn import get_gnn, get_district_graph

logger = get_logger("ppis.api")

# In-memory simulation results store
_sim_results: Dict[str, dict] = {}


# ═══════════════════════════════════════════════════════════════════════════
# BUSINESS LOGIC HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _build_district_features(district_id: str) -> dict:
    """Build a realistic feature set for a given district."""
    random.seed(hash(district_id) % (2**31))
    return {
        "economic_stress":      round(random.uniform(0.2, 0.85), 3),
        "unemployment_rate":    round(random.uniform(4, 22), 2),
        "inflation_index":      round(random.uniform(95, 140), 1),
        "social_vulnerability": round(random.uniform(0.2, 0.75), 3),
        "crime_index":          round(random.uniform(0.1, 0.65), 3),
        "sentiment_score":      round(random.uniform(-0.7, 0.3), 3),
        "msme_default_rate":    round(random.uniform(2, 20), 2),
        "hospital_occupancy":   round(random.uniform(45, 92), 1),
        "consumption_index":    round(random.uniform(0.45, 0.80), 3),
        "migration_rate":       round(random.uniform(0.02, 0.15), 4),
    }


def _handle_insights(body: dict) -> dict:
    district_id = body.get("district_id", "Hisar")
    pipeline = get_nlp_pipeline()
    ml = get_ml_pipeline()
    store = get_store()

    texts = [get_pipeline().simulate_social_media_message(district_id)["text"]
             for _ in range(20)]
    nlp_results = pipeline.process_batch(texts)

    social = {
        "hospital_occupancy": random.uniform(50, 92),
        "crime_rate_per_100k": random.uniform(100, 600),
        "school_attendance_pct": random.uniform(60, 95),
        "gender_ratio": random.uniform(880, 960),
    }
    econ = get_pipeline().simulate_economic_data(district_id)

    result = ml.run_inference(district_id, nlp_results, social, econ)

    # Log decision
    dec_logger = get_decision_logger()
    audit_id = generate_id("AU-")
    dec_logger.log_decision(
        district_id=district_id,
        risk_level=result["classification"]["predicted_class"],
        features=result["features"],
        explanation_id=audit_id,
    )
    store.insert("district_metrics", {
        "district": district_id,
        "timestamp": now_ist().isoformat(),
        **result["classification"],
    })

    return {
        "district_id": district_id,
        "timestamp": result["timestamp"],
        "risk_level": result["classification"]["predicted_class"],
        "risk_score": result["classification"]["risk_score"],
        "confidence": result["classification"]["confidence"],
        "features": result["features"],
        "anomalies_detected": result["anomalies"]["detected"],
        "anomaly_count": result["anomalies"]["count"],
        "forecast": result["forecast"],
        "nlp_summary": {
            "sentiment": nlp_results.get("sentiment_aggregate", {}),
            "emotions": nlp_results.get("emotion_aggregate", {}),
            "topics": nlp_results.get("topic_distribution", {}),
        },
        "recommendation": result["recommendation"],
        "audit_id": audit_id,
    }


def _handle_explanation(body: dict) -> dict:
    insight_id = body.get("insight_id", generate_id())
    level = body.get("explanation_level", "summary")
    district = body.get("district_id", "Hisar")
    features = _build_district_features(district)
    cls_result = get_ml_pipeline().classifier.predict(features)
    risk = cls_result["predicted_class"]

    lime = get_lime()
    shap = get_shap()
    causal = get_causal()
    narrative_gen = get_narrative()

    lime_result = lime.explain_instance(features, risk, cls_result["confidence"])
    shap_result = shap.explain_instance(features, risk)
    causal_result = causal.explain_causation(district)

    audit_id = generate_id("AU-")
    narrative_text = narrative_gen.generate(
        district=district,
        classification=cls_result,
        lime_result=lime_result,
        recommendation=get_ml_pipeline()._policy_recommendation(risk, features),
        audit_id=audit_id,
    )

    return {
        "insight_id": insight_id,
        "district_id": district,
        "explanation_level": level,
        "lime_explanation": lime_result,
        "shap_explanation": shap_result,
        "causal_explanation": causal_result,
        "global_feature_importance": shap.feature_importance_analysis(),
        "narrative": narrative_text,
        "natural_language_summary": lime.generate_natural_language_explanation(
            lime_result, district
        ),
        "audit_id": audit_id,
        "timestamp": now_ist().isoformat(),
    }


def _handle_simulation(body: dict) -> dict:
    sim_id = generate_id("SIM-")
    policy_type = body.get("intervention_type", "minimum_wage")
    magnitude = float(body.get("change_magnitude", 20))
    months = int(body.get("duration_months", 12))

    simulator = get_simulator()
    result = simulator.simulate(
        policy_type=policy_type,
        magnitude_pct=magnitude,
        months=months,
        n_simulations=1000,
    )
    _sim_results[sim_id] = result

    return {
        "simulation_id": sim_id,
        "status": "completed",
        "policy": body.get("policy_name", policy_type),
        "result": result,
        "check_status_url": f"/api/v1/simulations/{sim_id}",
    }


# ═══════════════════════════════════════════════════════════════════════════
# HTTP REQUEST HANDLER
# ═══════════════════════════════════════════════════════════════════════════

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
}


class PPISRequestHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        logger.info(f"{self.address_string()} {fmt % args}")

    def _send_json(self, data: Any, status: int = 200):
        body = json.dumps(data, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in CORS_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = 200):
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except Exception:
            return {}

    def do_OPTIONS(self):
        self.send_response(204)
        for k, v in CORS_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        qs = parse_qs(parsed.query)

        try:
            # ── Static frontend ──────────────────────────────────────────
            if path in ("", "/"):
                from src.api.frontend import DASHBOARD_HTML
                return self._send_html(DASHBOARD_HTML)

            # ── Health ────────────────────────────────────────────────────
            elif path == "/health":
                return self._send_json({
                    "status": "healthy",
                    "timestamp": now_ist().isoformat(),
                    "version": "1.0.0",
                    "services": {
                        "ml_pipeline": "operational",
                        "data_pipeline": "operational",
                        "xai_engine": "operational",
                        "federated_network": "operational",
                        "causal_engine": "operational",
                    },
                })

            # ── Districts list ────────────────────────────────────────────
            elif path == "/api/v1/districts":
                results = []
                for d in INDIA_DISTRICTS:
                    feats = _build_district_features(d["district"])
                    cls = get_ml_pipeline().classifier.predict(feats)
                    results.append({
                        "district": d["district"],
                        "state": d["state"],
                        "coordinates": d["coordinates"],
                        "risk_level": cls["predicted_class"],
                        "risk_score": cls["risk_score"],
                        "population": d["population"],
                    })
                return self._send_json({"districts": results,
                                         "total": len(results)})

            # ── Simulation results ────────────────────────────────────────
            elif path.startswith("/api/v1/simulations/"):
                sim_id = path.split("/")[-1]
                result = _sim_results.get(sim_id)
                if result is None:
                    return self._send_json(
                        {"error": "Simulation not found"}, 404)
                return self._send_json(result)

            # ── Federated network status ──────────────────────────────────
            elif path == "/api/v1/federated/status":
                return self._send_json(get_fed_server().network_status())

            # ── Federated training round ──────────────────────────────────
            elif path == "/api/v1/federated/run-round":
                result = get_fed_server().run_round()
                return self._send_json(result)

            # ── Causal graph ──────────────────────────────────────────────
            elif path == "/api/v1/causal/graph":
                eng = get_causal()
                return self._send_json(eng.get_causal_graph())

            # ── Global SHAP importance ────────────────────────────────────
            elif path == "/api/v1/xai/global-importance":
                return self._send_json({
                    "feature_importance": get_shap().feature_importance_analysis()
                })

            # ── GNN spillover ─────────────────────────────────────────────
            elif path.startswith("/api/v1/gnn/spillover/"):
                district = path.split("/")[-1].replace("%20", " ")
                gnn = get_gnn()
                graph = get_district_graph()
                result = gnn.predict_spillover(district, graph)
                return self._send_json(result)

            # ── District risk map ─────────────────────────────────────────
            elif path == "/api/v1/gnn/district-risks":
                gnn = get_gnn()
                graph = get_district_graph()
                risks = gnn.predict_all(graph)
                return self._send_json({"district_risks": risks})

            # ── Compliance checklist ──────────────────────────────────────
            elif path == "/api/v1/compliance/checklist":
                return self._send_json(get_reg_checker().check_all())

            # ── Decision log ──────────────────────────────────────────────
            elif path == "/api/v1/audit/decision-log":
                skip  = int(qs.get("skip",  ["0"])[0])
                limit = int(qs.get("limit", ["100"])[0])
                dec   = get_decision_logger()
                return self._send_json({
                    "total_decisions_logged": dec.count(),
                    "decisions": dec.retrieve(skip=skip, limit=limit),
                    "summary": dec.summary(),
                    "pagination": {"skip": skip, "limit": limit},
                })

            # ── Alerts (simulated live) ───────────────────────────────────
            elif path == "/api/v1/alerts":
                alerts = _generate_alerts()
                return self._send_json({"alerts": alerts,
                                         "total": len(alerts)})

            # ── Sentiment for district ────────────────────────────────────
            elif path.startswith("/api/v1/nlp/sentiment/"):
                district = path.split("/")[-1].replace("%20", " ")
                pipeline = get_nlp_pipeline()
                texts = [
                    get_pipeline().simulate_social_media_message(district)["text"]
                    for _ in range(50)
                ]
                result = pipeline.process_batch(texts)
                return self._send_json({
                    "district": district,
                    "analysis": result,
                })

            elif path.startswith("/api/v2/"):
                from src.api.v2 import route_v2_get
                return self._send_json(route_v2_get(path, qs))
            else:
                return self._send_json({"error": "Not found"}, 404)

        except Exception as e:
            logger.error(f"GET {path} error: {e}\n{traceback.format_exc()}")
            return self._send_json({"error": str(e)}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        body = self._read_body()

        try:
            # ── Insights ──────────────────────────────────────────────────
            if path == "/api/v1/insights":
                return self._send_json(_handle_insights(body))

            # ── Explanations ──────────────────────────────────────────────
            elif path == "/api/v1/explanations":
                return self._send_json(_handle_explanation(body))

            # ── Simulations ───────────────────────────────────────────────
            elif path == "/api/v1/simulations":
                return self._send_json(_handle_simulation(body))

            # ── Fairness audit ────────────────────────────────────────────
            elif path == "/api/v1/audit/fairness":
                auditor = get_fairness_auditor()
                report = auditor.generate_fairness_report(
                    model_version=body.get("model_version", "v1.4.2")
                )
                return self._send_json(report)

            # ── Privacy audit ─────────────────────────────────────────────
            elif path == "/api/v1/audit/privacy":
                privacy = get_privacy_engine()
                epsilon = float(body.get("epsilon", 0.8))
                return self._send_json(privacy.generate_privacy_report(epsilon))

            # ── Causal ATE estimation ─────────────────────────────────────
            elif path == "/api/v1/causal/estimate":
                treatment = body.get("treatment", "Inflation")
                outcome = body.get("outcome", "MSME Stress")
                confounders = body.get("confounders", [])
                estimator = get_estimator()
                result = estimator.estimate_ate(treatment, outcome, confounders)
                return self._send_json(result)

            # ── Counterfactual ────────────────────────────────────────────
            elif path == "/api/v1/causal/counterfactual":
                policy = body.get("policy", {"name": "Wage Policy", "change_percent": 20})
                causal = get_causal()
                return self._send_json(causal.counterfactual_scenario(policy))

            # ── Policy comparison ─────────────────────────────────────────
            elif path == "/api/v1/simulations/compare":
                policies = body.get("policies", [])
                simulator = get_simulator()
                return self._send_json(simulator.compare_policies(policies))

            # ── Compliance report ─────────────────────────────────────────
            elif path == "/api/v1/compliance/report":
                reporter = get_compliance()
                perf = {
                    "accuracy": 0.884,
                    "f1_anomaly": 0.871,
                    "mape_forecast": 3.8,
                }
                return self._send_json(
                    reporter.generate_full_report("v1.4.2", perf)
                )

            elif path.startswith("/api/v2/"):
                from src.api.v2 import route_v2_post
                return self._send_json(route_v2_post(path, body))
            else:
                return self._send_json({"error": "Not found"}, 404)

        except Exception as e:
            logger.error(f"POST {path} error: {e}\n{traceback.format_exc()}")
            return self._send_json({"error": str(e)}, 500)


# ═══════════════════════════════════════════════════════════════════════════
# ALERT GENERATOR  (simulates real-time alert stream)
# ═══════════════════════════════════════════════════════════════════════════

def _generate_alerts() -> list:
    templates = [
        {"level": "critical", "district": "Hisar", "state": "Haryana",
         "title": "Economic Stress Spike",
         "desc": "MSME defaults ↑34% · Unemployment stress index 0.82",
         "mins_ago": 8},
        {"level": "critical", "district": "Jhansi", "state": "Uttar Pradesh",
         "title": "Political Polarization Surge",
         "desc": "Sentiment score −0.68 · Echo chamber index rising",
         "mins_ago": 23},
        {"level": "high", "district": "Jodhpur", "state": "Rajasthan",
         "title": "Healthcare Capacity Warning",
         "desc": "Hospital occupancy 89% · Seasonal outbreak pattern",
         "mins_ago": 60},
        {"level": "high", "district": "Agra", "state": "Uttar Pradesh",
         "title": "Commodity Price Spike",
         "desc": "Tomato +67% · Onion +43% · Inflation index 128",
         "mins_ago": 120},
        {"level": "moderate", "district": "Nashik", "state": "Maharashtra",
         "title": "Mild Sentiment Shift",
         "desc": "Negative social media sentiment trending upward",
         "mins_ago": 180},
        {"level": "info", "district": "System", "state": "All",
         "title": "Model Retrain Complete — v1.4.2",
         "desc": "Accuracy improved to 88.4% · Deployed to all nodes",
         "mins_ago": 240},
    ]
    return [
        {**t, "alert_id": generate_id("ALT-"),
         "timestamp": now_ist().isoformat()}
        for t in templates
    ]


# ═══════════════════════════════════════════════════════════════════════════
# SERVER ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def create_server(host: str = "0.0.0.0", port: int = 8000) -> HTTPServer:
    server = HTTPServer((host, port), PPISRequestHandler)
    logger.info(f"PPIS API server starting on http://{host}:{port}")
    return server


def run_server(host: str = "0.0.0.0", port: int = 8000,
               daemon: bool = False):
    server = create_server(host, port)
    if daemon:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        return server, t
    else:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Server shutting down")
            server.server_close()

# ══════════════════════════════════════════════════════════════════════════
# UPGRADE API ENDPOINTS (appended to existing handler)
# ══════════════════════════════════════════════════════════════════════════

def api_auto_learning_status():
    from src.auto_learning import get_auto_learning
    return get_auto_learning().full_system_status()

def api_trigger_evolution(model_name=None):
    from src.auto_learning import get_auto_learning
    import random
    al = get_auto_learning()
    if model_name and model_name in al.retrainers:
        vals = [random.gauss(100,10) for _ in range(300)]
        return al.retrainers[model_name].run_evolution_cycle(vals)
    return al.trigger_evolution_for_degraded()

def api_poison_analyse(values, source="api"):
    from src.security import get_poison_detector
    import random
    det = get_poison_detector()
    if not det.statistical._sorted_train:
        det.fit_clean_baseline([random.gauss(100,10) for _ in range(200)])
    return det.analyse_batch(values or [random.gauss(100,10) for _ in range(50)], source=source)

def api_graph_summary():
    from src.intelligence_graph import get_intelligence_graph
    g = get_intelligence_graph()
    return g.to_vis_format()

def api_graph_hidden_networks():
    from src.intelligence_graph import get_intelligence_graph
    return get_intelligence_graph().detect_hidden_networks()

def api_graph_influence(entity_type=None):
    from src.intelligence_graph import get_intelligence_graph
    return {"influencers": get_intelligence_graph().top_influencers(entity_type, top_k=10)}

def api_graph_flow_trace(entity_id):
    from src.intelligence_graph import get_intelligence_graph
    g = get_intelligence_graph()
    eids = list(g._entities.keys())
    eid = entity_id if entity_id in g._entities else (eids[0] if eids else None)
    if not eid:
        return {"error": "No entities in graph"}
    return g.trace_financial_flows(eid)

def api_run_scenario(scenario_type, intensity=1.0, horizon=12, region="India"):
    from src.upgrade_modules import get_scenario_engine
    return get_scenario_engine().run_scenario(scenario_type, intensity, horizon, 500, region)

def api_compare_scenarios(scenarios):
    from src.upgrade_modules import get_scenario_engine
    return get_scenario_engine().compare_scenarios(scenarios or [
        {"type":"economic_sanctions","intensity":1.2},
        {"type":"trade_disruption","intensity":1.0},
        {"type":"policy_change","intensity":0.8},
    ])

def api_realtime_batch(n=20):
    from src.upgrade_modules import get_realtime_pipeline
    return get_realtime_pipeline().process_batch(n)

def api_realtime_alerts(limit=20):
    from src.upgrade_modules import get_realtime_pipeline
    return {"alerts": get_realtime_pipeline().get_alerts(limit)}

def api_strategic_brief(snapshot=None):
    from src.upgrade_modules import get_advisor
    from src.api import api_districts, api_dashboard_summary
    snap = snapshot or {
        "districts": api_districts()["districts"][:10],
        "scenarios": [],
        "graph_signals": {"suspicious": False},
        "realtime_alerts": api_realtime_alerts(5)["alerts"],
    }
    return get_advisor().strategic_brief(snap)

def api_money_flow():
    from src.upgrade_modules import get_money_flow_engine
    return get_money_flow_engine().to_vis_format()

def api_money_bottlenecks():
    from src.upgrade_modules import get_money_flow_engine
    mf = get_money_flow_engine()
    return {"bottlenecks": mf.detect_bottlenecks(), "leakages": mf.detect_leakages(),
            "optimal_routes": mf.optimal_investment_routes("Investor")}

def api_decision_submit(action, confidence, context):
    from src.upgrade_modules import get_decision_engine
    return get_decision_engine().submit_decision(action, confidence, context or {})

def api_decision_summary():
    from src.upgrade_modules import get_decision_engine
    return get_decision_engine().decision_summary()

def api_memory_stats():
    from src.upgrade_modules import get_memory
    return get_memory().memory_stats()

def api_memory_recall(tags, memory_type=None):
    from src.upgrade_modules import get_memory
    return {"memories": get_memory().recall(tags or ["economic"], memory_type)}

