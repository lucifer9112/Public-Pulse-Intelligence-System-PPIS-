"""
PPIS v2  —  AI Strategic Intelligence Platform  API
=====================================================
All original v1 endpoints PLUS 10 new upgrade module endpoints.

New endpoints:
  GET  /api/v2/status
  POST /api/v2/auto-learning/monitor
  POST /api/v2/auto-learning/evolve
  POST /api/v2/security/scan
  GET  /api/v2/intelligence-graph/summary
  POST /api/v2/intelligence-graph/entity
  POST /api/v2/intelligence-graph/query
  POST /api/v2/scenario/run
  POST /api/v2/scenario/compare
  POST /api/v2/realtime/ingest
  GET  /api/v2/realtime/alerts
  POST /api/v2/advisor/recommend
  POST /api/v2/advisor/brief
  GET  /api/v2/money-flow/health
  GET  /api/v2/money-flow/flows
  POST /api/v2/decision/submit
  GET  /api/v2/decision/summary
  POST /api/v2/memory/remember
  POST /api/v2/memory/recall
  GET  /api/v2/memory/stats
"""
import json
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

from src.utils import get_logger, generate_id, now_ist

# ── v1 imports (original modules) ───────────────────────────────────────────
from src.data import get_pipeline, INDIA_DISTRICTS
from src.nlp import get_nlp_pipeline
from src.ml import get_ml_pipeline, RISK_CLASSES
from src.xai import get_lime, get_shap, get_causal, get_narrative, get_compliance
from src.causal import get_discovery, get_estimator
from src.simulation import get_simulator
from src.compliance import (get_fairness_auditor, get_privacy_engine,
                             get_decision_logger, get_reg_checker)
from src.federated import get_fed_server
from src.gnn import get_gnn, get_district_graph

# ── v2 imports (upgrade modules) ────────────────────────────────────────────
from src.auto_learning import AutoLearningCoordinator, ModelEvaluator
from src.security import DataPoisoningDetector, get_poison_detector
from src.intelligence_graph import IntelligenceGraph, get_intelligence_graph, seed_demo_graph
from src.upgrade_modules import (
    ScenarioSimulationEngine, RealtimeDataPipeline, AIStrategicAdvisor,
    MoneyFlowEngine, AutonomousDecisionEngine, AIMemorySystem,
    get_scenario_engine, get_realtime_pipeline, get_advisor,
    get_money_flow_engine, get_decision_engine, get_memory,
)

logger = get_logger("ppis.api_v2")

# ── Module singletons ────────────────────────────────────────────────────────
_auto_coord   = AutoLearningCoordinator()
_poison_det   = get_poison_detector()
_intel_graph  = get_intelligence_graph()
_scenario_eng = get_scenario_engine()
_rt_pipeline  = get_realtime_pipeline()
_advisor      = get_advisor()
_money_flow   = get_money_flow_engine()
_decision_eng = get_decision_engine()
_memory       = get_memory()

# Seed demo intelligence graph
seed_demo_graph(_intel_graph)

# ── In-memory simulation store (v1 compat) ──────────────────────────────────
_simulations: dict = {}

# ═══════════════════════════════════════════════════════════════════════════
# V2 HANDLERS
# ═══════════════════════════════════════════════════════════════════════════

def v2_status() -> dict:
    """Platform-wide status for v2."""
    fed    = get_fed_server()
    al_st  = _auto_coord.full_system_status()
    mem_st = _memory.memory_stats()
    return {
        "platform":    "PPIS v2 — AI Strategic Intelligence Platform",
        "version":     "2.0.0",
        "timestamp":   now_ist().isoformat(),
        "modules": {
            "v1_core": {
                "ml_pipeline":       "operational",
                "xai_engine":        "operational",
                "causal_engine":     "operational",
                "federated_network": f"{len(fed._clients)} nodes online",
                "compliance":        "operational",
            },
            "v2_upgrade": {
                "auto_learning":     f"monitoring {len(al_st['models_managed'])} models",
                "security":         "poisoning-detection active",
                "intelligence_graph": f"{_intel_graph.summary()['n_entities']} entities",
                "scenario_engine":   "ready",
                "realtime_pipeline": "streaming",
                "advisor":           "strategic-brief enabled",
                "money_flow":        f"health={_money_flow.circulation_health()['status']}",
                "decision_engine":   f"autonomy-level={_decision_eng.autonomy_level}",
                "memory_system":     f"{mem_st['total_memories']} memories stored",
            }
        }
    }


# ── Auto Learning ────────────────────────────────────────────────────────────

def v2_al_monitor() -> dict:
    return _auto_coord.full_system_status()

def v2_al_evolve(body: dict) -> dict:
    results = _auto_coord.trigger_evolution_for_degraded()
    return {
        "evolved_models": results,
        "n_triggered":    len(results),
        "timestamp":      now_ist().isoformat(),
    }


# ── Security ─────────────────────────────────────────────────────────────────

def v2_security_scan(body: dict) -> dict:
    values = body.get("values", [random.gauss(50, 10) for _ in range(50)])
    labels = body.get("labels")
    source = body.get("source", "unknown")
    result = _poison_det.analyse_batch(values, labels, source)
    return result

def v2_security_incident_summary() -> dict:
    return _poison_det.incident_summary()


# ── Intelligence Graph ────────────────────────────────────────────────────────

def v2_graph_summary() -> dict:
    return _intel_graph.summary()

def v2_graph_vis() -> dict:
    return _intel_graph.to_vis_format()

def v2_graph_add_entity(body: dict) -> dict:
    entity_type = body.get("type", "Person")
    name        = body.get("name", "Unknown")
    attributes  = body.get("attributes", {})
    e = _intel_graph.add_entity(entity_type, name, attributes)
    return e.to_dict()

def v2_graph_query(body: dict) -> dict:
    query_type = body.get("query_type", "influencers")
    entity_id  = body.get("entity_id")

    if query_type == "influencers":
        limit  = body.get("limit", 10)
        etype  = body.get("entity_type")
        result = _intel_graph.top_influencers(etype, limit)
        return {"influencers": result, "query": query_type}

    elif query_type == "hidden_networks":
        result = _intel_graph.detect_hidden_networks()
        return {"networks": result, "query": query_type}

    elif query_type == "communities":
        result = _intel_graph.detect_communities()
        return {"communities": result, "query": query_type}

    elif query_type == "financial_flows" and entity_id:
        result = _intel_graph.trace_financial_flows(entity_id)
        return {"flows": result, "source": entity_id, "query": query_type}

    elif query_type == "paths" and entity_id:
        target = body.get("target_id")
        if not target:
            return {"error": "target_id required for paths query"}
        result = _intel_graph.find_paths(entity_id, target)
        return {"paths": result, "query": query_type}

    elif query_type == "indirect_connections" and entity_id:
        depth  = body.get("depth", 3)
        result = _intel_graph.indirect_connections(entity_id, depth)
        return {"connections": result, "query": query_type}

    else:
        return {"error": f"Unknown query_type '{query_type}'",
                "valid": ["influencers","hidden_networks","communities",
                          "financial_flows","paths","indirect_connections"]}


# ── Scenario Engine ──────────────────────────────────────────────────────────

def v2_scenario_run(body: dict) -> dict:
    scenario_type  = body.get("scenario_type", "economic_sanctions")
    intensity      = float(body.get("intensity", 1.0))
    horizon_months = int(body.get("horizon_months", 12))
    n_sims         = int(body.get("n_simulations", 500))
    region         = body.get("region", "India")
    return _scenario_eng.run_scenario(scenario_type, intensity,
                                       horizon_months, n_sims, region)

def v2_scenario_compare(body: dict) -> dict:
    scenarios = body.get("scenarios", [
        {"scenario_type": "economic_sanctions", "intensity": 1.0},
        {"scenario_type": "trade_disruption",   "intensity": 1.0},
    ])
    return _scenario_eng.compare_scenarios(scenarios)


# ── Realtime Pipeline ────────────────────────────────────────────────────────

def v2_realtime_ingest(body: dict) -> dict:
    raw = body.get("item", {})
    # Ensure timestamp exists
    if isinstance(raw, dict) and "timestamp" not in raw:
        raw["timestamp"] = now_ist().isoformat()
    result = _rt_pipeline.process_item(raw)
    return result

def v2_realtime_batch(body: dict) -> dict:
    n = int(body.get("n", 10))
    return _rt_pipeline.process_batch(n)

def v2_realtime_alerts(limit: int = 20) -> dict:
    alerts = _rt_pipeline.get_alerts(limit)
    return {"alerts": alerts, "count": len(alerts),
            "timestamp": now_ist().isoformat()}

def v2_realtime_stats() -> dict:
    return _rt_pipeline.pipeline_stats()


# ── Strategic Advisor ────────────────────────────────────────────────────────

def v2_advisor_recommend(body: dict) -> dict:
    domain     = body.get("domain", "economic")
    risk_level = body.get("risk_level", "High")
    context    = body.get("context", {})
    return _advisor.generate_recommendation(domain, risk_level, context)

def v2_advisor_brief(body: dict) -> dict:
    intel = body.get("intelligence", {})
    if not intel:
        # Build a snapshot from live data
        gnn   = get_gnn()
        graph = get_district_graph()
        preds = gnn.predict_all(graph)
        by_cls = {"Green":0,"Yellow":0,"Red":0,"Critical":0}
        for p in preds:
            by_cls[p["predicted_class"]] = by_cls.get(p["predicted_class"],0)+1
        intel = {
            "districts_monitored":  len(preds),
            "risk_distribution":    by_cls,
            "active_anomalies":     random.randint(10,20),
            "risk_level":           "High",
            "inflation_stress":     round(random.gauss(0.65,0.1),3),
            "sentiment_score":      round(random.gauss(-0.3,0.15),3),
        }
    return _advisor.strategic_brief(intel)

def v2_advisor_history(limit: int = 20) -> dict:
    return {"history": _advisor.history(limit), "count": limit}


# ── Money Flow ───────────────────────────────────────────────────────────────

def v2_money_flow_health() -> dict:
    return _money_flow.circulation_health()

def v2_money_flow_flows() -> dict:
    vis = _money_flow.to_vis_format()
    vis["bottlenecks"] = _money_flow.detect_bottlenecks()
    vis["leakages"]    = _money_flow.detect_leakages()
    return vis

def v2_money_flow_routes(body: dict) -> dict:
    source = body.get("source", "ForeignInvestment")
    target = body.get("target", "RuralHouseholds")
    top_k  = int(body.get("top_k", 5))
    routes = _money_flow.optimal_investment_routes(source, target, top_k)
    return {"source": source, "target": target, "routes": routes}


# ── Decision Engine ───────────────────────────────────────────────────────────

def v2_decision_submit(body: dict) -> dict:
    action     = body.get("action", "Monitor situation")
    confidence = float(body.get("confidence", 0.75))
    context    = body.get("context", {})
    level      = int(body.get("autonomy_level", _decision_eng.autonomy_level))
    _decision_eng.set_autonomy_level(level)
    return _decision_eng.submit_decision(action, confidence, context)

def v2_decision_batch(body: dict) -> dict:
    intel = body.get("intelligence", {})
    recs  = _decision_eng.batch_recommendations(intel)
    return {"recommendations": recs, "count": len(recs),
            "timestamp": now_ist().isoformat()}

def v2_decision_summary() -> dict:
    return _decision_eng.decision_summary()

def v2_decision_approve(body: dict) -> dict:
    decision_id = body.get("decision_id")
    approver    = body.get("approver", "system")
    if not decision_id:
        return {"error": "decision_id required"}
    result = _decision_eng.approve_pending(decision_id, approver)
    return result or {"error": f"Decision {decision_id} not found"}


# ── Memory System ─────────────────────────────────────────────────────────────

def v2_memory_remember(body: dict) -> dict:
    mem_type = body.get("type", "episodic")
    if mem_type == "event":
        mid = _memory.remember_event(
            body.get("event", "Unknown"),
            body.get("domain", "general"),
            body.get("severity", "medium"),
            body.get("context", {}),
        )
    elif mem_type == "decision":
        mid = _memory.remember_decision(
            body.get("action", "Unknown"),
            body.get("context", {}),
            body.get("outcome"),
        )
    elif mem_type == "pattern":
        mid = _memory.remember_pattern(
            body.get("pattern_id", generate_id("PAT-")),
            body.get("description", "Unknown pattern"),
            body.get("conditions", {}),
            body.get("prediction", {}),
        )
    else:
        mid = _memory.remember(
            mem_type,
            body.get("content", {}),
            body.get("tags", []),
            body.get("importance", 0.5),
        )
    return {"memory_id": mid, "stored": True, "timestamp": now_ist().isoformat()}

def v2_memory_recall(body: dict) -> dict:
    tags     = body.get("tags", [])
    mem_type = body.get("memory_type")
    top_k    = int(body.get("top_k", 10))
    results  = _memory.recall(tags, mem_type, top_k)
    return {"memories": results, "count": len(results),
            "query_tags": tags, "timestamp": now_ist().isoformat()}

def v2_memory_stats() -> dict:
    return _memory.memory_stats()


# ── V1 compat helpers (reuse from original api module) ──────────────────────

def _v1_health():
    fed = get_fed_server()
    return {
        "status": "healthy", "version": "2.0.0",
        "timestamp": now_ist().isoformat(),
        "services": {
            "ml_pipeline": "operational", "data_pipeline": "operational",
            "xai_engine": "operational", "causal_engine": "operational",
            "simulation_lab": "operational", "federated_network": "operational",
            "compliance": "operational", "auto_learning": "operational",
            "security": "operational", "intelligence_graph": "operational",
            "scenario_engine": "operational", "advisor": "operational",
            "money_flow": "operational", "decision_engine": "operational",
            "memory_system": "operational",
        },
        "federated_nodes": len(fed._clients),
    }


def _v1_dashboard_summary():
    preds = get_gnn().predict_all(get_district_graph())
    by_cls = {"Green":0,"Yellow":0,"Red":0,"Critical":0}
    for p in preds:
        by_cls[p["predicted_class"]] = by_cls.get(p["predicted_class"],0)+1
    high = sorted([p for p in preds if p["predicted_class"] in ("Red","Critical")],
                  key=lambda x:-x["risk_score"])
    fed = get_fed_server()
    # Enrich with v2 data
    mem_stats = _memory.memory_stats()
    al_status = _auto_coord.full_system_status()
    health    = _money_flow.circulation_health()
    return {
        "timestamp":              now_ist().isoformat(),
        "districts_monitored":    len(preds),
        "risk_distribution":      by_cls,
        "high_risk_districts":    high[:10],
        "active_anomalies":       random.randint(12, 25),
        "prediction_accuracy":    round(random.gauss(0.884, 0.01), 4),
        "avg_decision_latency_hrs": round(random.gauss(1.8, 0.2), 2),
        "federated_nodes_online": len(fed._clients),
        "privacy_epsilon":        fed.dp_engine.epsilon,
        "recent_alerts": [
            {"severity":"critical","district":"Hisar","state":"Haryana",
             "message":"MSME defaults ↑34%","ts":now_ist().isoformat()},
            {"severity":"critical","district":"Jhansi","state":"Uttar Pradesh",
             "message":"Political polarization −0.68","ts":now_ist().isoformat()},
            {"severity":"high","district":"Jodhpur","state":"Rajasthan",
             "message":"Hospital occupancy 89%","ts":now_ist().isoformat()},
        ],
        "compliance_status": get_reg_checker().check_all()["overall_status"],
        # v2 additions
        "v2": {
            "memory_total":     mem_stats["total_memories"],
            "models_monitored": len(al_status["models_managed"]),
            "money_flow_health": health["status"],
            "intel_entities":   _intel_graph.summary()["n_entities"],
            "decision_pending": _decision_eng.decision_summary()["pending_approvals"],
        }
    }


def _v1_insights(district_id, metric_name="economic_stress", time_horizon="last_30_days"):
    pipe = get_pipeline(); ml = get_ml_pipeline()
    dec  = get_decision_logger(); lime = get_lime(); narr = get_narrative()
    texts = [pipe.simulate_social_media_message(district_id)["text"] for _ in range(30)]
    nlp   = get_nlp_pipeline().process_batch(texts)
    social = {"hospital_occupancy":random.gauss(65,15),
              "crime_rate_per_100k":random.gauss(200,80),
              "school_attendance_pct":random.gauss(78,8),
              "gender_ratio":random.gauss(940,30)}
    econ  = pipe.simulate_economic_data(district_id)
    ins   = ml.run_inference(district_id, nlp, social, econ)
    exp_id = generate_id("EXP-")
    dec.log_decision(district_id=district_id,
                     risk_level=ins["classification"]["predicted_class"],
                     features=ins["features"], explanation_id=exp_id)
    lime_r = lime.explain_instance(ins["features"],
                                   ins["classification"]["predicted_class"],
                                   ins["classification"]["confidence"])
    narrative = narr.generate(district_id, ins["classification"], lime_r,
                              ins["recommendation"], exp_id)

    # Enrich with v2 advisor recommendation
    domain = "economic" if econ["inflation_index"] > 110 else "social"
    adv_rec = _advisor.generate_recommendation(
        domain, ins["classification"]["predicted_class"],
        {"district": district_id, **ins["features"]}
    )
    # Store in memory
    _memory.remember_event(
        f"District_{district_id}_Insight", "governance",
        ins["classification"]["predicted_class"],
        {"district": district_id, "risk_score": ins["classification"]["risk_score"]}
    )

    di = next((d for d in INDIA_DISTRICTS if d["district"]==district_id),
              {"district":district_id,"state":"Unknown"})
    return {
        "district_id": district_id, "state": di["state"],
        "timestamp": now_ist().isoformat(),
        "time_horizon": time_horizon, "metric_name": metric_name,
        "classification": ins["classification"], "features": ins["features"],
        "anomalies": ins["anomalies"], "forecast": ins["forecast"],
        "recommendation": ins["recommendation"], "lime_explanation": lime_r,
        "narrative": narrative, "explanation_id": exp_id,
        "nlp_summary": nlp,
        "strategic_advice": adv_rec,  # v2 enrichment
    }


# ═══════════════════════════════════════════════════════════════════════════
# HTTP HANDLER
# ═══════════════════════════════════════════════════════════════════════════

class PPIS_V2_Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        logger.info(f"{self.address_string()} {fmt % args}")

    def _json(self, data, status=200):
        body = json.dumps(data, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type,Authorization")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, mime):
        try:
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)
        except FileNotFoundError:
            self._json({"error": "Not found"}, 404)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n == 0: return {}
        try: return json.loads(self.rfile.read(n))
        except: return {}

    def do_OPTIONS(self):
        self.send_response(204)
        for h,v in [("Access-Control-Allow-Origin","*"),
                    ("Access-Control-Allow-Methods","GET,POST,OPTIONS"),
                    ("Access-Control-Allow-Headers","Content-Type,Authorization")]:
            self.send_header(h,v)
        self.end_headers()

    def do_GET(self):
        p   = urlparse(self.path)
        path = p.path.rstrip("/")
        qs   = parse_qs(p.query)

        # ── Static ──
        if path in ("", "/"):
            self._file("static/index_v2.html", "text/html"); return
        if path == "/v1" or path == "/dashboard":
            self._file("static/index.html", "text/html"); return
        if path.startswith("/static/"):
            fpath = path[1:]
            mime  = ("text/css" if path.endswith(".css") else
                     "application/javascript" if path.endswith(".js") else "text/plain")
            self._file(fpath, mime); return

        # ── V1 routes ──
        if path == "/health":
            self._json(_v1_health()); return
        if path == "/api/v1/dashboard/summary":
            self._json(_v1_dashboard_summary()); return
        if path == "/api/v1/federated/status":
            self._json(get_fed_server().get_status()); return
        if path == "/api/v1/federated/nodes":
            self._json({"nodes": get_fed_server().get_node_performance(),
                        "timestamp": now_ist().isoformat()}); return
        if path == "/api/v1/causal/graph":
            disc = get_discovery()
            if not disc.causal_graph: disc.discover_causal_structure([])
            self._json(disc.causal_graph); return
        if path == "/api/v1/districts":
            preds = get_gnn().predict_all(get_district_graph())
            pm = {p["district"]:p for p in preds}
            out = []
            for d in INDIA_DISTRICTS:
                p = pm.get(d["district"],{})
                out.append({"district":d["district"],"state":d["state"],
                            "coordinates":d["coordinates"],"population":d["population"],
                            "risk_level":p.get("predicted_class","Green"),
                            "risk_score":p.get("risk_score",0.2),
                            "economic_stress":round(random.gauss(0.5,0.2),3),
                            "social_stress":round(random.gauss(0.45,0.18),3),
                            "political_stress":round(random.gauss(0.42,0.20),3),
                            "n_anomalies":random.randint(0,8)})
            out.sort(key=lambda x:-x["risk_score"])
            self._json({"districts":out,"total":len(out)}); return
        if path == "/api/v1/audit/decision-log":
            skip=int(qs.get("skip",["0"])[0]); limit=int(qs.get("limit",["100"])[0])
            d = get_decision_logger()
            self._json({"total_decisions_logged":d.count(),
                        "decisions":d.retrieve(skip,limit),
                        "summary":d.summary(),"pagination":{"skip":skip,"limit":limit}}); return
        if path == "/api/v1/compliance/report":
            self._json({
                "regulatory_checklist": get_reg_checker().check_all(),
                "privacy_status": get_privacy_engine().generate_privacy_report(),
                "xai_report": get_compliance().generate_full_report(
                    "v2.0.0", {"accuracy":0.884,"f1_score":0.871,"mape":4.2}),
                "timestamp": now_ist().isoformat()
            }); return

        # ── V2 routes ──
        if path == "/api/v2/status":
            self._json(v2_status()); return
        if path == "/api/v2/auto-learning/monitor":
            self._json(v2_al_monitor()); return
        if path == "/api/v2/security/incidents":
            self._json(v2_security_incident_summary()); return
        if path == "/api/v2/intelligence-graph/summary":
            self._json(v2_graph_summary()); return
        if path == "/api/v2/intelligence-graph/vis":
            self._json(v2_graph_vis()); return
        if path == "/api/v2/realtime/alerts":
            limit = int(qs.get("limit",["20"])[0])
            self._json(v2_realtime_alerts(limit)); return
        if path == "/api/v2/realtime/stats":
            self._json(v2_realtime_stats()); return
        if path == "/api/v2/money-flow/health":
            self._json(v2_money_flow_health()); return
        if path == "/api/v2/money-flow/flows":
            self._json(v2_money_flow_flows()); return
        if path == "/api/v2/decision/summary":
            self._json(v2_decision_summary()); return
        if path == "/api/v2/memory/stats":
            self._json(v2_memory_stats()); return
        if path == "/api/v2/advisor/history":
            limit = int(qs.get("limit",["20"])[0])
            self._json(v2_advisor_history(limit)); return
        if path.startswith("/api/v1/simulations/"):
            sid = path.split("/")[-1]
            self._json(_simulations.get(sid, {"error":"not found"}) ); return
        if path.startswith("/api/v1/gnn/spillover/"):
            district = path.split("/")[-1]
            self._json(get_gnn().predict_spillover(district, get_district_graph(), 0.2)); return

        self._json({"error": "Not found", "path": path}, 404)

    def do_POST(self):
        p    = urlparse(self.path)
        path = p.path.rstrip("/")
        b    = self._body()

        # ── V1 POST ──
        if path == "/api/v1/insights":
            self._json(_v1_insights(b.get("district_id","Mumbai"),
                b.get("metric_name","economic_stress"),
                b.get("time_horizon","last_30_days"))); return

        if path == "/api/v1/simulations":
            from src.simulation import get_simulator
            sid = generate_id("SIM-")
            result = get_simulator().simulate(
                policy_type=b.get("intervention_type","minimum_wage"),
                magnitude_pct=float(b.get("change_magnitude",20)),
                months=int(b.get("duration_months",12)),
                n_simulations=500)
            result.update({"simulation_id":sid,
                           "policy_name":b.get("policy_name","Policy"),
                           "affected_sectors":b.get("affected_sectors",["all"])})
            _simulations[sid] = {"status":"complete","result":result}
            self._json({"simulation_id":sid,"status":"complete","result":result}); return

        if path == "/api/v1/audit/fairness":
            r = get_fairness_auditor().generate_fairness_report(
                b.get("model_version","v2.0.0"))
            self._json({"audit_id":r["audit_id"],"fairness_report":r,
                        "overall_status":r["overall_fairness_assessment"]}); return

        if path == "/api/v1/audit/privacy":
            self._json(get_privacy_engine().generate_privacy_report(
                float(b.get("epsilon",0.8)))); return

        if path == "/api/v1/explanations":
            level = b.get("explanation_level","summary")
            feats = {f:random.uniform(0.1,0.9) for f in
                     ["unemployment_stress_index","inflation_stress_index",
                      "political_sentiment","healthcare_occupancy","msme_default_rate"]}
            if level == "summary":
                r = get_lime().explain_instance(feats,"Red",0.82)
            elif level == "detailed":
                r = {"type":"shap","global_importance":get_shap().feature_importance_analysis(),
                     "instance":get_shap().explain_instance(feats,"Red")}
            else:
                c = get_causal()
                r = {"type":"causal","graph":c.get_causal_graph(),
                     "effects":c.explain_causation("D001")}
            self._json(r); return

        if path == "/api/v1/causal/ate":
            self._json(get_estimator().estimate_ate(
                b.get("treatment","Inflation"),
                b.get("outcome","MSME Stress"),
                b.get("confounders"))); return

        # ── V2 POST ──
        if path == "/api/v2/auto-learning/evolve":
            self._json(v2_al_evolve(b)); return
        if path == "/api/v2/security/scan":
            self._json(v2_security_scan(b)); return
        if path == "/api/v2/intelligence-graph/entity":
            self._json(v2_graph_add_entity(b)); return
        if path == "/api/v2/intelligence-graph/query":
            self._json(v2_graph_query(b)); return
        if path == "/api/v2/scenario/run":
            self._json(v2_scenario_run(b)); return
        if path == "/api/v2/scenario/compare":
            self._json(v2_scenario_compare(b)); return
        if path == "/api/v2/realtime/ingest":
            self._json(v2_realtime_ingest(b)); return
        if path == "/api/v2/realtime/batch":
            self._json(v2_realtime_batch(b)); return
        if path == "/api/v2/advisor/recommend":
            self._json(v2_advisor_recommend(b)); return
        if path == "/api/v2/advisor/brief":
            self._json(v2_advisor_brief(b)); return
        if path == "/api/v2/money-flow/routes":
            self._json(v2_money_flow_routes(b)); return
        if path == "/api/v2/decision/submit":
            self._json(v2_decision_submit(b)); return
        if path == "/api/v2/decision/batch":
            self._json(v2_decision_batch(b)); return
        if path == "/api/v2/decision/approve":
            self._json(v2_decision_approve(b)); return
        if path == "/api/v2/memory/remember":
            self._json(v2_memory_remember(b)); return
        if path == "/api/v2/memory/recall":
            self._json(v2_memory_recall(b)); return

        self._json({"error": "Not found", "path": path}, 404)


# ═══════════════════════════════════════════════════════════════════════════
# SERVER FACTORY
# ═══════════════════════════════════════════════════════════════════════════

def create_app_v2(host="0.0.0.0", port=8000) -> HTTPServer:
    server = HTTPServer((host, port), PPIS_V2_Handler)
    logger.info(f"PPIS v2 API server at http://{host}:{port}")
    return server

def run_server_v2(host="0.0.0.0", port=8000):
    s = create_app_v2(host, port)
    try: s.serve_forever()
    except KeyboardInterrupt: s.server_close()
