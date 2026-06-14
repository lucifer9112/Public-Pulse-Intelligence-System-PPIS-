"""
PPIS v2 API — All new module endpoints for the upgraded platform.

New routes (all prefixed /api/v2/):
  GET  /api/v2/auto-learning/status
  POST /api/v2/auto-learning/evolve
  POST /api/v2/auto-learning/validate-batch

  POST /api/v2/security/scan
  GET  /api/v2/security/incidents
  POST /api/v2/security/fit-baseline

  GET  /api/v2/graph/summary
  POST /api/v2/graph/entities
  POST /api/v2/graph/relations
  GET  /api/v2/graph/communities
  GET  /api/v2/graph/influencers
  POST /api/v2/graph/financial-flows
  GET  /api/v2/graph/visualisation

  POST /api/v2/scenario/run
  POST /api/v2/scenario/compare

  GET  /api/v2/realtime/batch
  GET  /api/v2/realtime/alerts
  GET  /api/v2/realtime/stats

  POST /api/v2/advisor/recommend
  POST /api/v2/advisor/brief

  GET  /api/v2/money-flow/summary
  GET  /api/v2/money-flow/visualisation
  POST /api/v2/money-flow/routes

  GET  /api/v2/decision/summary
  POST /api/v2/decision/submit
  POST /api/v2/decision/approve/{id}
  POST /api/v2/decision/batch

  POST /api/v2/memory/remember
  POST /api/v2/memory/recall
  GET  /api/v2/memory/stats
  GET  /api/v2/memory/patterns

  GET  /api/v2/platform/health
  GET  /api/v2/platform/metrics
"""

import json, random
from urllib.parse import urlparse, parse_qs
from src.utils import get_logger, generate_id, now_ist, clamp
from src.intelligence_graph import get_intelligence_graph, seed_demo_graph
from src.upgrade_modules import (
    get_scenario_engine, get_realtime_pipeline, get_advisor,
    get_money_flow_engine, get_decision_engine, get_memory,
)
from src.auto_learning import AutoLearningCoordinator
from src.security import DataPoisoningDetector, get_poison_detector

logger = get_logger("ppis.api.v2")

# ── Singletons ────────────────────────────────────────────────────────────────
_coord   = AutoLearningCoordinator()
_det     = get_poison_detector()
_graph   = get_intelligence_graph()
_sc_eng  = get_scenario_engine()
_rt_pipe = get_realtime_pipeline()
_advisor = get_advisor()
_mf      = get_money_flow_engine()
_dec_eng = get_decision_engine()
_mem     = get_memory()

# Seed the demo graph once
seed_demo_graph(_graph)


# ═══════════════════════════════════════════════════════════════════════════
# 1.  SELF-EVOLVING AI  /api/v2/auto-learning/
# ═══════════════════════════════════════════════════════════════════════════

def v2_al_status():
    status  = _coord.full_system_status()
    monitor = _coord.monitor_all()
    statuses = monitor.get("model_statuses", {})
    degraded = [n for n,s in statuses.items() if isinstance(s,dict) and s.get("is_degraded")]
    return {
        "models_managed":  status["models_managed"],
        "models_monitored": len(statuses),
        "degraded_models": degraded,
        "monitor_details": statuses,
        "timestamp": now_ist().isoformat(),
    }


def v2_al_evolve(body: dict):
    results = _coord.trigger_evolution_for_degraded()
    return {
        "evolutions_triggered": len(results),
        "results": results,
        "timestamp": now_ist().isoformat(),
    }


def v2_al_validate(body: dict):
    from src.auto_learning import DataValidator
    dv = DataValidator()
    features = body.get("features", [random.gauss(100, 10) for _ in range(100)])
    labels   = body.get("labels", [random.randint(0, 3) for _ in range(len(features))])
    dv.fit_baseline(features[:50])
    report = dv.validate_batch(features, labels)
    return report


# ═══════════════════════════════════════════════════════════════════════════
# 2.  SECURITY  /api/v2/security/
# ═══════════════════════════════════════════════════════════════════════════

def v2_sec_scan(body: dict):
    values = body.get("values", [random.gauss(100, 10) for _ in range(50)])
    result = _det.analyse_batch(values, source=body.get("source", "api"))
    return result


def v2_sec_incidents():
    return _det.incident_summary()


def v2_sec_fit(body: dict):
    values = body.get("clean_values", [float(i) for i in range(200)])
    _det.fit_clean_baseline(values)
    return {"status": "baseline_fitted", "n_samples": len(values),
            "timestamp": now_ist().isoformat()}


# ═══════════════════════════════════════════════════════════════════════════
# 3.  INTELLIGENCE GRAPH  /api/v2/graph/
# ═══════════════════════════════════════════════════════════════════════════

def v2_graph_summary():
    s   = _graph.summary()
    nw  = _graph.detect_hidden_networks()
    top = _graph.top_influencers(top_k=5)
    return {
        "n_entities":   s["n_entities"],
        "n_relations":  s["n_relations"],
        "entities_by_type": s["entities_by_type"],
        "density":      s["density"],
        "hidden_networks": nw,
        "top_influencers": top,
        "timestamp": now_ist().isoformat(),
    }


def v2_graph_add_entity(body: dict):
    e = _graph.add_entity(
        entity_type = body.get("entity_type", "Person"),
        name        = body.get("name", "Unknown"),
        attributes  = body.get("attributes", {}),
    )
    return e.to_dict()


def v2_graph_add_relation(body: dict):
    from src.intelligence_graph import Relation
    r = _graph.add_relation(
        source_id     = body["source_id"],
        target_id     = body["target_id"],
        relation_type = body.get("relation_type", "related_to"),
        weight        = float(body.get("weight", 0.8)),
        attributes    = body.get("attributes", {}),
    )
    return r.to_dict()


def v2_graph_communities():
    comm = _graph.detect_communities()
    return {"communities": comm, "count": len(comm),
            "timestamp": now_ist().isoformat()}


def v2_graph_influencers(qs: dict):
    top_k     = int(qs.get("top_k", ["10"])[0])
    etype     = qs.get("entity_type", [None])[0]
    influencers = _graph.top_influencers(entity_type=etype, top_k=top_k)
    return {"influencers": influencers, "count": len(influencers),
            "timestamp": now_ist().isoformat()}


def v2_graph_financial_flows(body: dict):
    entity_id = body.get("entity_id")
    if not entity_id:
        # Return first company entity
        for eid, e in _graph._entities.items():
            if e.type == "Company":
                entity_id = eid
                break
    if not entity_id:
        return {"error": "No entity_id provided and no Company found"}
    flows = _graph.trace_financial_flows(entity_id, max_depth=4)
    return flows


def v2_graph_visualisation():
    return _graph.to_vis_format()


# ═══════════════════════════════════════════════════════════════════════════
# 4.  SCENARIO SIMULATION  /api/v2/scenario/
# ═══════════════════════════════════════════════════════════════════════════

def v2_scenario_run(body: dict):
    return _sc_eng.run_scenario(
        scenario_type  = body.get("scenario_type", "economic_sanctions"),
        intensity      = float(body.get("intensity", 1.0)),
        horizon_months = int(body.get("horizon_months", 12)),
        n_sims         = int(body.get("n_simulations", 500)),
        region         = body.get("region", "India"),
    )


def v2_scenario_compare(body: dict):
    scenarios = body.get("scenarios", [
        {"type": "economic_sanctions"},
        {"type": "trade_disruption"},
        {"type": "geopolitical_conflict"},
    ])
    return _sc_eng.compare_scenarios(scenarios)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  REALTIME PIPELINE  /api/v2/realtime/
# ═══════════════════════════════════════════════════════════════════════════

def v2_realtime_batch(qs: dict):
    n = int(qs.get("n", ["10"])[0])
    return _rt_pipe.process_batch(n=n)


def v2_realtime_alerts(qs: dict):
    limit = int(qs.get("limit", ["20"])[0])
    return {"alerts": _rt_pipe.get_alerts(limit=limit),
            "timestamp": now_ist().isoformat()}


def v2_realtime_stats():
    return _rt_pipe.pipeline_stats()


# ═══════════════════════════════════════════════════════════════════════════
# 6.  AI STRATEGIC ADVISOR  /api/v2/advisor/
# ═══════════════════════════════════════════════════════════════════════════

def v2_advisor_recommend(body: dict):
    domain     = body.get("domain", "economic")
    risk_level = body.get("risk_level", "Red")
    context    = body.get("context", {})
    return _advisor.generate_recommendation(domain, risk_level, context)


def v2_advisor_brief(body: dict):
    snapshot = body.get("intelligence_snapshot", {
        "risk_level": "Critical",
        "active_anomalies": 17,
        "districts_at_risk": 7,
        "top_threat": "Economic stress cascade",
    })
    return _advisor.strategic_brief(snapshot)


# ═══════════════════════════════════════════════════════════════════════════
# 7.  MONEY FLOW ENGINE  /api/v2/money-flow/
# ═══════════════════════════════════════════════════════════════════════════

def v2_mf_summary():
    health  = _mf.circulation_health()
    bottlen = _mf.detect_bottlenecks()
    leakage = _mf.detect_leakages()
    return {
        "circulation_health": health,
        "bottlenecks": bottlen,
        "leakages":    leakage,
        "timestamp":   now_ist().isoformat(),
    }


def v2_mf_visualisation():
    return _mf.to_vis_format()


def v2_mf_routes(body: dict):
    source  = body.get("source", "ForeignInvestor")
    top_k   = int(body.get("top_k", 5))
    return {"routes": _mf.optimal_investment_routes(source),
            "source": source, "timestamp": now_ist().isoformat()}


# ═══════════════════════════════════════════════════════════════════════════
# 8.  AUTONOMOUS DECISION ENGINE  /api/v2/decision/
# ═══════════════════════════════════════════════════════════════════════════

def v2_dec_summary():
    return _dec_eng.decision_summary()


def v2_dec_submit(body: dict):
    action     = body.get("action", "Monitor situation")
    confidence = float(body.get("confidence", 0.8))
    context    = body.get("context", {})
    return _dec_eng.submit_decision(action, confidence, context)


def v2_dec_approve(decision_id: str, body: dict):
    reviewer = body.get("reviewer", "System")
    return _dec_eng.approve_pending(decision_id, reviewer)


def v2_dec_batch(body: dict):
    intelligence = body.get("intelligence", {
        "risk_level": "Red",
        "risk_score": 0.65,
        "districts_at_risk": ["Hisar", "Jhansi"],
    })
    return {"recommendations": _dec_eng.batch_recommendations(intelligence),
            "timestamp": now_ist().isoformat()}


# ═══════════════════════════════════════════════════════════════════════════
# 9.  AI MEMORY SYSTEM  /api/v2/memory/
# ═══════════════════════════════════════════════════════════════════════════

def v2_mem_remember(body: dict):
    raw_type = body.get("memory_type", "episodic")
    # Map friendly names to valid types
    type_map = {"event":"episodic","decision":"procedural","pattern":"pattern","fact":"semantic"}
    mem_type = type_map.get(raw_type, raw_type if raw_type in ["episodic","semantic","procedural","pattern"] else "episodic")
    content  = body.get("content", {})
    tags     = body.get("tags", [])
    _mem.remember(mem_type, content, tags=tags)
    return {"status": "stored", "memory_type": mem_type,
            "timestamp": now_ist().isoformat()}


def v2_mem_recall(body: dict):
    tags     = body.get("tags", [])
    mem_type = body.get("memory_type")
    limit    = int(body.get("limit", 20))
    results  = _mem.recall(tags, memory_type=mem_type, top_k=min(limit, 50))
    return {"results": results, "count": len(results),
            "timestamp": now_ist().isoformat()}


def v2_mem_stats():
    return _mem.memory_stats()


def v2_mem_patterns():
    stats = _mem.memory_stats()
    return {"patterns": stats.get("top_patterns", []),
            "total_memories": stats.get("total", 0),
            "timestamp": now_ist().isoformat()}


# ═══════════════════════════════════════════════════════════════════════════
# PLATFORM HEALTH  /api/v2/platform/
# ═══════════════════════════════════════════════════════════════════════════

def v2_platform_health():
    return {
        "status": "healthy",
        "version": "2.0.0",
        "modules": {
            "self_evolving_ai":     "operational",
            "security_layer":       "operational",
            "intelligence_graph":   "operational",
            "scenario_simulation":  "operational",
            "realtime_pipeline":    "operational",
            "strategic_advisor":    "operational",
            "money_flow_engine":    "operational",
            "decision_engine":      "operational",
            "memory_system":        "operational",
        },
        "graph_entities": _graph.summary()["n_entities"],
        "memory_items":   _mem.memory_stats().get("total", 0),
        "timestamp":      now_ist().isoformat(),
    }


def v2_platform_metrics():
    graph_s  = _graph.summary()
    mem_s    = _mem.memory_stats()
    dec_s    = _dec_eng.decision_summary()
    rt_s     = _rt_pipe.pipeline_stats()
    sec_s    = _det.incident_summary()
    coord_s  = _coord.full_system_status()
    return {
        "intelligence_graph": {
            "entities":  graph_s["n_entities"],
            "relations": graph_s["n_relations"],
            "density":   graph_s["density"],
        },
        "memory":       {"total_memories": mem_s.get("total", 0)},
        "decisions":    {"total": dec_s.get("total_decisions", 0),
                         "pending": dec_s.get("pending", 0)},
        "realtime":     {"messages_processed": rt_s.get("messages_processed", 0),
                         "alerts_fired": rt_s.get("alerts_fired", 0)},
        "security":     {"total_incidents": sec_s.get("total_incidents", 0),
                         "high_threats": sec_s.get("by_threat_level", {}).get("HIGH", 0)},
        "auto_learning":{"models_managed": len(coord_s.get("models_managed", []))},
        "timestamp":    now_ist().isoformat(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# ROUTER  — call from main API handler
# ═══════════════════════════════════════════════════════════════════════════

def route_v2_get(path: str, qs: dict) -> dict:
    """Route a GET request to the correct v2 handler."""
    if path == "/api/v2/platform/health":      return v2_platform_health()
    if path == "/api/v2/platform/metrics":     return v2_platform_metrics()
    if path == "/api/v2/auto-learning/status": return v2_al_status()
    if path == "/api/v2/security/incidents":   return v2_sec_incidents()
    if path == "/api/v2/graph/summary":        return v2_graph_summary()
    if path == "/api/v2/graph/communities":    return v2_graph_communities()
    if path == "/api/v2/graph/influencers":    return v2_graph_influencers(qs)
    if path == "/api/v2/graph/visualisation":  return v2_graph_visualisation()
    if path == "/api/v2/realtime/batch":       return v2_realtime_batch(qs)
    if path == "/api/v2/realtime/alerts":      return v2_realtime_alerts(qs)
    if path == "/api/v2/realtime/stats":       return v2_realtime_stats()
    if path == "/api/v2/money-flow/summary":   return v2_mf_summary()
    if path == "/api/v2/money-flow/vis":       return v2_mf_visualisation()
    if path == "/api/v2/decision/summary":     return v2_dec_summary()
    if path == "/api/v2/memory/stats":         return v2_mem_stats()
    if path == "/api/v2/memory/patterns":      return v2_mem_patterns()
    # Decision approve
    if "/api/v2/decision/approve/" in path:
        dec_id = path.split("/")[-1]
        return v2_dec_approve(dec_id, {})
    return {"error": "Not found", "path": path}


def route_v2_post(path: str, body: dict) -> dict:
    """Route a POST request to the correct v2 handler."""
    if path == "/api/v2/auto-learning/evolve":     return v2_al_evolve(body)
    if path == "/api/v2/auto-learning/validate":   return v2_al_validate(body)
    if path == "/api/v2/security/scan":            return v2_sec_scan(body)
    if path == "/api/v2/security/fit-baseline":    return v2_sec_fit(body)
    if path == "/api/v2/graph/entities":           return v2_graph_add_entity(body)
    if path == "/api/v2/graph/relations":          return v2_graph_add_relation(body)
    if path == "/api/v2/graph/financial-flows":    return v2_graph_financial_flows(body)
    if path == "/api/v2/scenario/run":             return v2_scenario_run(body)
    if path == "/api/v2/scenario/compare":         return v2_scenario_compare(body)
    if path == "/api/v2/advisor/recommend":        return v2_advisor_recommend(body)
    if path == "/api/v2/advisor/brief":            return v2_advisor_brief(body)
    if path == "/api/v2/money-flow/routes":        return v2_mf_routes(body)
    if path == "/api/v2/decision/submit":          return v2_dec_submit(body)
    if path == "/api/v2/decision/batch":           return v2_dec_batch(body)
    if path == "/api/v2/memory/remember":          return v2_mem_remember(body)
    if path == "/api/v2/memory/recall":            return v2_mem_recall(body)
    # Decision approve via POST
    if "/api/v2/decision/approve/" in path:
        dec_id = path.split("/")[-1]
        return v2_dec_approve(dec_id, body)
    return {"error": "Not found", "path": path}


# ═══════════════════════════════════════════════════════════════════════════
# AUTOGLUON ENDPOINTS  /api/v2/autogluon/
# ═══════════════════════════════════════════════════════════════════════════

def _get_ag_pipeline():
    from src.auto_learning.autogluon_trainer import get_autogluon_pipeline
    return get_autogluon_pipeline()

def _get_ag_bridge():
    from src.auto_learning.autogluon_trainer import get_evolution_bridge
    return get_evolution_bridge()


def v2_ag_status():
    """AutoGluon availability + pipeline status."""
    from src.auto_learning.autogluon_trainer import AUTOGLUON_AVAILABLE
    p = _get_ag_pipeline()
    return {
        "autogluon_installed": AUTOGLUON_AVAILABLE,
        "backend": "autogluon" if AUTOGLUON_AVAILABLE else "fallback_simulation",
        "install_cmd": "pip install autogluon.tabular autogluon.timeseries",
        "supported_tasks": ["multiclass", "regression", "binary", "timeseries"],
        "supported_presets": ["medium_quality", "good_quality", "high_quality", "best_quality"],
        "models_trained": p.classif_trainer._is_trained or p.regress_trainer._is_trained,
        "timestamp": now_ist().isoformat(),
    }


def v2_ag_train(body: dict):
    """
    Full AutoGluon pipeline train.
    Body: { n_train_samples, n_test_samples, time_limit, preset,
            train_timeseries (bool) }
    """
    p = _get_ag_pipeline()
    result = p.run(
        n_train_samples  = int(body.get("n_train_samples", 1000)),
        n_test_samples   = int(body.get("n_test_samples",  200)),
        n_ts_districts   = int(body.get("n_ts_districts",  15)),
        n_ts_timesteps   = int(body.get("n_ts_timesteps",  60)),
        train_tabular    = bool(body.get("train_tabular",    True)),
        train_timeseries = bool(body.get("train_timeseries", False)),
    )
    return {
        "run_id":    result["run_id"],
        "backend":   result["backend"],
        "summary":   result["summary"],
        "timestamp": result.get("completed_at", now_ist().isoformat()),
    }


def v2_ag_leaderboard():
    """All AutoGluon model leaderboards."""
    p = _get_ag_pipeline()
    if not p.classif_trainer._is_trained:
        return {"error": "No models trained yet. POST /api/v2/autogluon/train first."}
    return {
        "leaderboards":          p.get_leaderboards(),
        "feature_importance":    p.get_feature_importance(),
        "timestamp":             now_ist().isoformat(),
    }


def v2_ag_predict(body: dict):
    """
    Predict risk for a district feature vector.
    Body: { features: {unemployment_stress_index: 0.7, ...} }
    """
    p = _get_ag_pipeline()
    if not p.classif_trainer._is_trained:
        # Auto-train with small dataset
        p.run(n_train_samples=500, n_test_samples=100, train_timeseries=False)
    features = body.get("features", {})
    if not features:
        # Use demo values
        features = {
            "unemployment_stress_index": round(random.uniform(0.3, 0.9), 3),
            "inflation_stress_index":    round(random.uniform(0.3, 0.8), 3),
            "political_sentiment":       round(random.uniform(-0.7, 0.3), 3),
            "healthcare_occupancy":      round(random.uniform(0.4, 0.9), 3),
            "msme_default_rate":         round(random.uniform(0.2, 0.7), 3),
            "crime_complaint_volume":    round(random.uniform(0.1, 0.6), 3),
            "migration_flow":            round(random.uniform(0.1, 0.6), 3),
            "social_disparity_coeff":    round(random.uniform(0.2, 0.7), 3),
            "education_attendance":      round(random.uniform(0.5, 0.9), 3),
            "consumption_drop_signal":   round(random.uniform(0.2, 0.7), 3),
            "echo_chamber_index":        round(random.uniform(0.1, 0.6), 3),
            "crisis_cascade_risk":       round(random.uniform(0.2, 0.8), 3),
        }
    return p.predict_district(features)


def v2_ag_forecast(body: dict):
    """
    Time-series forecast for a list of districts.
    Body: { item_ids: ["Hisar", "Mumbai", ...], prediction_length: 30 }
    """
    from src.auto_learning.autogluon_trainer import AutoGluonTimeSeriesTrainer, GovernanceDataGenerator
    ts_trainer = AutoGluonTimeSeriesTrainer(
        prediction_length = int(body.get("prediction_length", 30)),
        time_limit        = int(body.get("time_limit", 30)),
    )
    gen = GovernanceDataGenerator()
    ts_df = gen.generate_timeseries(
        n_districts = 15,
        n_timesteps = 60,
    )
    ts_trainer.train(ts_df)
    item_ids = body.get("item_ids", list(ts_df["item_id"].unique())[:5])
    forecasts = ts_trainer.forecast(ts_df, item_ids=item_ids)
    return {
        "prediction_length": ts_trainer.prediction_length,
        "forecasts": {
            district: {
                "forecast":  data["forecast"],
                "lower_95":  data["lower_95"],
                "upper_95":  data["upper_95"],
                "trend":     "rising" if data["forecast"][-1] > data["forecast"][0] else "falling",
            }
            for district, data in forecasts.items()
        },
        "model_used": ts_trainer._train_results.get("best_model", "—"),
        "backend":    ts_trainer._train_results.get("backend", "—"),
        "timestamp":  now_ist().isoformat(),
    }


def v2_ag_evolve(body: dict):
    """Check model health and evolve degraded models with AutoGluon."""
    bridge = _get_ag_bridge()
    result = bridge.check_and_evolve()
    result["history"] = bridge.evolution_history()
    return result


def v2_ag_generate_data(body: dict):
    """Generate synthetic governance training data."""
    from src.auto_learning.autogluon_trainer import GovernanceDataGenerator
    gen     = GovernanceDataGenerator()
    n       = int(body.get("n_samples", 100))
    ds_type = body.get("dataset_type", "tabular")
    if ds_type == "timeseries":
        df = gen.generate_timeseries(
            n_districts = int(body.get("n_districts", 10)),
            n_timesteps = int(body.get("n_timesteps", 60)),
        )
    else:
        df = gen.generate_tabular(n_samples=n)
    sample = df.head(5).to_dict(orient="records")
    return {
        "dataset_type":     ds_type,
        "n_rows":           len(df),
        "n_columns":        len(df.columns),
        "columns":          list(df.columns),
        "sample_5_rows":    sample,
        "label_distribution": df["risk_label"].value_counts().to_dict() if "risk_label" in df.columns else {},
        "timestamp":        now_ist().isoformat(),
    }


# ── Register AutoGluon routes in router ─────────────────────────────────────

_AG_GET_ROUTES = {
    "/api/v2/autogluon/status":      v2_ag_status,
    "/api/v2/autogluon/leaderboard": v2_ag_leaderboard,
}

_AG_POST_ROUTES = {
    "/api/v2/autogluon/train":         v2_ag_train,
    "/api/v2/autogluon/predict":       v2_ag_predict,
    "/api/v2/autogluon/forecast":      v2_ag_forecast,
    "/api/v2/autogluon/evolve":        v2_ag_evolve,
    "/api/v2/autogluon/generate-data": v2_ag_generate_data,
}


# Patch existing routers
_orig_get  = route_v2_get
_orig_post = route_v2_post

def route_v2_get(path: str, qs: dict) -> dict:
    if path in _AG_GET_ROUTES:
        return _AG_GET_ROUTES[path]()
    return _orig_get(path, qs)

def route_v2_post(path: str, body: dict) -> dict:
    if path in _AG_POST_ROUTES:
        return _AG_POST_ROUTES[path](body)
    return _orig_post(path, body)
