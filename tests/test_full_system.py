"""
PPIS Test Suite
================
Unit tests for all system modules.

Run: pytest tests/ -v --tb=short
     pytest tests/ -v --cov=src
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import math


# ═══════════════════════════════════════════════════════════════════════════
# 1. UTILS
# ═══════════════════════════════════════════════════════════════════════════

def test_utils_haversine():
    from src.utils import haversine_distance
    d = haversine_distance((28.6, 77.2), (19.0, 72.8))  # Delhi → Mumbai
    assert 1100 < d < 1500, f"Expected ~1150-1450km, got {d:.0f}"

def test_utils_normalize():
    from src.utils import normalize
    assert normalize(5, 0, 10) == 0.5
    assert normalize(0, 0, 10) == 0.0
    assert normalize(10, 0, 10) == 1.0

def test_utils_clamp():
    from src.utils import clamp
    assert clamp(-1, 0, 1) == 0
    assert clamp(2, 0, 1) == 1
    assert clamp(0.5, 0, 1) == 0.5

def test_utils_percentile():
    from src.utils import percentile
    data = list(range(101))
    assert percentile(data, 50) == 50.0
    assert percentile(data, 0)  == 0.0
    assert percentile(data, 100) == 100.0

def test_utils_cache():
    from src.utils import InMemoryCache
    c = InMemoryCache(default_ttl=60)
    c.set("k", "v")
    assert c.get("k") == "v"
    c.delete("k")
    assert c.get("k") is None

def test_utils_audit_log():
    from src.utils import audit_log
    entry = audit_log("test_event", {"key": "value"})
    assert "audit_id" in entry
    assert entry["event"] == "test_event"


# ═══════════════════════════════════════════════════════════════════════════
# 2. DATA PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def test_data_quality_completeness():
    from src.data import DataQualityEngine
    dq = DataQualityEngine()
    records = [{"a": 1, "b": None}, {"a": 2, "b": 3}]
    result = dq.validate_completeness(records)
    assert result["a"] == 1.0
    assert result["b"] == 0.5

def test_data_quality_duplicates():
    from src.data import DataQualityEngine
    dq = DataQualityEngine()
    records = [{"id": 1, "v": "x"}, {"id": 1, "v": "x"}, {"id": 2, "v": "y"}]
    dups = dq.detect_duplicates(records, ["id"])
    assert len(dups) == 1

def test_data_quality_imputation():
    from src.data import DataQualityEngine
    dq = DataQualityEngine()
    records = [{"v": 1.0}, {"v": 3.0}, {"v": None}]
    cleaned = dq.handle_missing_values(records)
    assert cleaned[2]["v"] is not None

def test_data_quality_report():
    from src.data import DataQualityEngine
    dq = DataQualityEngine()
    records = [{"inflation_index": 110, "unemployment_rate": 8} for _ in range(10)]
    report = dq.generate_quality_report(records)
    assert "overall_quality_score" in report
    assert 0 <= report["overall_quality_score"] <= 100

def test_text_normalizer():
    from src.data import MultilingualTextNormalizer
    n = MultilingualTextNormalizer()
    cleaned = n.normalize("Hello @user check http://example.com #trending")
    assert "@user" not in cleaned
    assert "http" not in cleaned

def test_geographic_normalizer():
    from src.data import GeographicNormalizer
    g = GeographicNormalizer()
    result = g.standardize_location("Hisar, Haryana")
    assert result["confidence"] > 0

def test_geo_neighbors():
    from src.data import GeographicNormalizer
    g = GeographicNormalizer()
    neighbors = g.get_neighboring_districts("Mumbai", threshold_km=500)
    assert isinstance(neighbors, list)

def test_ingestion_pipeline():
    from src.data import get_pipeline
    p = get_pipeline()
    msg = p.simulate_social_media_message("Hisar")
    assert "text" in msg
    assert "timestamp" in msg

def test_economic_data():
    from src.data import get_pipeline
    p = get_pipeline()
    eco = p.simulate_economic_data("Agra")
    assert "inflation_index" in eco
    assert "unemployment_rate" in eco
    assert "commodity_prices" in eco

def test_hospital_batch():
    from src.data import get_pipeline
    p = get_pipeline()
    batch = p.simulate_hospital_batch(n=20)
    assert len(batch) == 20
    assert "district" in batch[0]


# ═══════════════════════════════════════════════════════════════════════════
# 3. NLP
# ═══════════════════════════════════════════════════════════════════════════

def test_sentiment_single():
    from src.nlp import MultilingualSentimentAnalyzer
    s = MultilingualSentimentAnalyzer()
    result = s.analyze("Government launches new employment scheme")
    assert -1 <= result["sentiment_score"] <= 1
    assert result["polarity"] in ("positive", "negative", "neutral")
    assert 0 <= result["confidence"] <= 1

def test_sentiment_batch():
    from src.nlp import MultilingualSentimentAnalyzer
    s = MultilingualSentimentAnalyzer()
    results = s.batch_analyze(["Good", "Bad", "Neutral text here"])
    assert len(results) == 3

def test_sentiment_aggregate():
    from src.nlp import MultilingualSentimentAnalyzer
    s = MultilingualSentimentAnalyzer()
    analyses = s.batch_analyze(["Excellent", "Terrible", "Okay"] * 10)
    agg = s.aggregate_district_sentiment(analyses)
    assert "mean_sentiment_score" in agg
    assert "polarization_index" in agg

def test_emotion_classify():
    from src.nlp import EmotionClassifier
    ec = EmotionClassifier()
    result = ec.classify("People are very angry about rising prices")
    assert "emotions" in result
    assert "dominant_emotion" in result
    assert result["dominant_emotion"] in ["anger","fear","trust","urgency","sarcasm","sadness","anticipation","joy"]

def test_topic_modeling():
    from src.nlp import TopicModeler
    tm = TopicModeler()
    topics = tm.infer_topics("Hospital capacity issue, patients suffering", top_k=3)
    assert len(topics) <= 3
    if topics:
        assert "label" in topics[0]
        assert "relevance" in topics[0]

def test_nlp_pipeline_batch():
    from src.nlp import get_nlp_pipeline
    from src.data import get_pipeline
    dp = get_pipeline()
    nlp = get_nlp_pipeline()
    texts = [dp.simulate_social_media_message("Jaipur")["text"] for _ in range(10)]
    result = nlp.process_batch(texts)
    assert result["total_documents"] == 10
    assert "sentiment_aggregate" in result
    assert "emotion_aggregate" in result
    assert "topic_distribution" in result

def test_echo_chamber_index():
    from src.nlp import get_nlp_pipeline
    nlp = get_nlp_pipeline()
    uniform_pos = [0.8] * 20
    uniform_neg = [-0.8] * 20
    mixed = [0.8 if i%2==0 else -0.8 for i in range(20)]
    assert nlp.compute_echo_chamber_index(uniform_pos) > 0.5
    assert nlp.compute_echo_chamber_index(uniform_neg) > 0.5


# ═══════════════════════════════════════════════════════════════════════════
# 4. ML LAYER
# ═══════════════════════════════════════════════════════════════════════════

def test_temporal_features():
    from src.ml import create_temporal_features
    vals = list(range(50))
    feats = create_temporal_features(vals)
    assert len(feats["values"]) == 50
    assert len(feats["lag_7"]) == 50
    assert feats["lag_7"][6] is None
    assert feats["lag_7"][7] == 0

def test_forecaster_fit_predict():
    from src.ml import GovernanceTimeSeriesForecaster
    f = GovernanceTimeSeriesForecaster("test_metric")
    hist = [100 + random.gauss(0, 5) for _ in range(60)]
    f.fit(hist)
    result = f.forecast(horizon_days=30)
    assert len(result["forecast_value"]) == 30
    assert len(result["forecast_lower_95"]) == 30
    assert result["model"] == "ar2_prophet_ensemble"

def test_forecaster_evaluate():
    from src.ml import GovernanceTimeSeriesForecaster
    f = GovernanceTimeSeriesForecaster("eval_test")
    f.fit([100 + random.gauss(0,5) for _ in range(60)])
    actual = [100.0] * 10
    pred   = [101.0] * 10
    metrics = f.evaluate(actual, pred)
    assert "mape" in metrics
    assert metrics["mae"] == 1.0

def test_anomaly_detector():
    from src.ml import MultiMethodAnomalyDetector
    det = MultiMethodAnomalyDetector()
    normal = [random.gauss(100, 5) for _ in range(100)]
    det.fit(normal)
    test_vals = [100, 101, 99, 200, 98]  # 200 should be anomaly
    result = det.detect(test_vals)
    assert len(result["is_anomaly"]) == 5
    assert result["is_anomaly"][3]  # 200 is anomalous

def test_risk_classifier():
    from src.ml import GovernanceMetricClassifier
    clf = GovernanceMetricClassifier()
    # High-risk features
    high_risk = {
        "economic_stress": 0.85,
        "unemployment_rate": 20,
        "inflation_index": 135,
        "social_vulnerability": 0.78,
        "crime_index": 0.70,
        "sentiment_score": -0.72,
    }
    result = clf.predict(high_risk)
    assert result["predicted_class"] in ["Red", "Critical"]
    assert 0 <= result["risk_score"] <= 1
    assert result["predicted_class"] in ["Green","Yellow","Red","Critical"]

def test_risk_classifier_low():
    from src.ml import GovernanceMetricClassifier
    clf = GovernanceMetricClassifier()
    low_risk = {
        "economic_stress": 0.10,
        "unemployment_rate": 3,
        "inflation_index": 98,
        "social_vulnerability": 0.15,
        "crime_index": 0.10,
        "sentiment_score": 0.50,
    }
    result = clf.predict(low_risk)
    assert result["predicted_class"] in ["Green", "Yellow"]

def test_ml_pipeline_inference():
    from src.ml import get_ml_pipeline
    from src.data import get_pipeline as dp
    from src.nlp import get_nlp_pipeline
    nlp = get_nlp_pipeline()
    data = dp()
    texts = [data.simulate_social_media_message("Lucknow")["text"] for _ in range(10)]
    nlp_r = nlp.process_batch(texts)
    social = {"hospital_occupancy":65,"crime_rate_per_100k":250,"school_attendance_pct":80,"gender_ratio":930}
    eco = data.simulate_economic_data("Lucknow")
    result = get_ml_pipeline().run_inference("Lucknow", nlp_r, social, eco)
    assert "classification" in result
    assert "anomalies" in result
    assert "forecast" in result
    assert "recommendation" in result


# ═══════════════════════════════════════════════════════════════════════════
# 5. XAI
# ═══════════════════════════════════════════════════════════════════════════

def test_lime_explain():
    from src.xai import get_lime
    lime = get_lime()
    features = {"economic_stress": 0.8, "unemployment_rate": 0.7, "inflation": 0.6}
    result = lime.explain_instance(features, "Red", 0.85)
    assert result["type"] == "lime"
    assert len(result["explanation"]) > 0
    assert result["predicted_class"] == "Red"

def test_lime_narrative():
    from src.xai import get_lime
    lime = get_lime()
    features = {"economic_stress": 0.8, "unemployment_rate": 0.7}
    lime_r = lime.explain_instance(features, "Critical", 0.90)
    text = lime.generate_natural_language_explanation(lime_r, "Hisar")
    assert "Hisar" in text
    assert "Critical" in text

def test_shap_global():
    from src.xai import get_shap
    shap = get_shap()
    importance = shap.feature_importance_analysis()
    assert len(importance) > 0
    assert importance[0]["shap_importance"] >= importance[-1]["shap_importance"]

def test_shap_instance():
    from src.xai import get_shap
    shap = get_shap()
    features = {"economic_stress": 0.75, "unemployment_rate": 0.6}
    result = shap.explain_instance(features, "Red")
    assert result["type"] == "shap"
    assert "contributions" in result

def test_causal_graph():
    from src.xai import get_causal
    causal = get_causal()
    graph = causal.get_causal_graph()
    assert "nodes" in graph
    assert "edges" in graph
    assert len(graph["nodes"]) > 0

def test_causal_counterfactual():
    from src.xai import get_causal
    causal = get_causal()
    result = causal.counterfactual_scenario(
        {"name": "Wage Policy", "change_percent": 20}
    )
    assert "counterfactual_effects" in result
    assert "confidence" in result

def test_narrative_generation():
    from src.xai import get_narrative
    from src.ml import get_ml_pipeline
    features = {"economic_stress": 0.8, "unemployment_rate": 0.7}
    ml = get_ml_pipeline()
    cls = ml.classifier.predict(features)
    narrative = get_narrative()
    from src.xai import get_lime
    lime_r = get_lime().explain_instance(features, cls["predicted_class"], cls["confidence"])
    rec = ml._policy_recommendation(cls["predicted_class"], features)
    text = narrative.generate("TestDistrict", cls, lime_r, rec, "AU-TEST-001")
    assert "TestDistrict" in text


# ═══════════════════════════════════════════════════════════════════════════
# 6. CAUSAL
# ═══════════════════════════════════════════════════════════════════════════

def test_causal_discovery():
    from src.causal import get_discovery
    disc = get_discovery()
    graph = disc.discover_causal_structure(
        ["Inflation", "MSME Stress", "Unemployment"]
    )
    assert "nodes" in graph and "edges" in graph
    assert graph["n_nodes"] > 0

def test_ate_estimation():
    from src.causal import get_estimator
    est = get_estimator()
    result = est.estimate_ate("Inflation", "MSME Stress")
    assert "ate" in result
    assert result["ci_lower"] <= result["ate"] <= result["ci_upper"]

def test_cf_simulation():
    from src.causal import get_cf_simulator
    sim = get_cf_simulator()
    result = sim.simulate("minimum_wage", 20, months=6, n_sims=100)
    assert "trajectories" in result
    assert "deltas_vs_baseline_pct" in result
    for m in ["employment", "consumption", "inflation", "migration"]:
        assert m in result["trajectories"]
        assert len(result["trajectories"][m]["median"]) == 6

def test_sensitivity_analysis():
    from src.causal import get_estimator
    est = get_estimator()
    result = est.sensitivity_analysis("Inflation", "MSME Stress")
    assert "e_value" in result
    assert "robustness" in result


# ═══════════════════════════════════════════════════════════════════════════
# 7. GNN
# ═══════════════════════════════════════════════════════════════════════════

def test_graph_builder():
    from src.gnn import get_district_graph
    graph = get_district_graph()
    assert graph["n_nodes"] > 0
    assert graph["n_edges"] >= 0
    assert len(graph["nodes"]) == graph["n_nodes"]

def test_gnn_predict():
    from src.gnn import get_gnn, get_district_graph
    gnn = get_gnn()
    graph = get_district_graph()
    results = gnn.predict_all(graph)
    assert len(results) == graph["n_nodes"]
    for r in results:
        assert r["predicted_class"] in ["Green","Yellow","Red","Critical"]
        assert 0 <= r["risk_score"] <= 1

def test_spillover():
    from src.gnn import get_gnn, get_district_graph
    gnn = get_gnn()
    graph = get_district_graph()
    result = gnn.predict_spillover("Mumbai", graph, policy_change=0.2)
    assert "source_district" in result
    assert "spillovers" in result


# ═══════════════════════════════════════════════════════════════════════════
# 8. SIMULATION
# ═══════════════════════════════════════════════════════════════════════════

def test_digital_twin():
    from src.simulation import get_simulator
    sim = get_simulator()
    result = sim.simulate("minimum_wage", 20, months=6, n_simulations=200)
    assert "summary" in result
    assert "deltas_pct" in result
    assert "verdict" in result
    for m in ["employment_rate", "consumption", "inflation", "migration_rate"]:
        assert m in result["summary"]
        assert len(result["summary"][m]["median"]) == 6

def test_policy_comparison():
    from src.simulation import get_simulator
    sim = get_simulator()
    policies = [
        {"type": "minimum_wage", "magnitude": 20, "label": "Wage"},
        {"type": "msme_relief", "magnitude": 15, "label": "MSME"},
    ]
    result = sim.compare_policies(policies, months=6)
    assert len(result["policies"]) == 2

def test_abm_step():
    from src.simulation import get_abm
    abm = get_abm()
    result = abm.step({"type": "minimum_wage", "magnitude": 20})
    assert 0 <= result["employment_rate"] <= 1
    assert result["firm_default_rate"] >= 0

def test_stress_test():
    from src.simulation import get_scenario_tester
    tester = get_scenario_tester()
    result = tester.stress_test("economic_crisis")
    assert "shocked_state" in result
    assert result["severity"] > 0


# ═══════════════════════════════════════════════════════════════════════════
# 9. COMPLIANCE
# ═══════════════════════════════════════════════════════════════════════════

def test_demographic_parity():
    from src.compliance import get_fairness_auditor
    auditor = get_fairness_auditor()
    result = auditor.audit_demographic_parity()
    assert "gender" in result
    assert "is_fair" in result["gender"]
    assert "disparity" in result["gender"]

def test_equalized_odds():
    from src.compliance import get_fairness_auditor
    auditor = get_fairness_auditor()
    result = auditor.audit_equalized_odds()
    assert "gender" in result
    assert "fpr_disparity" in result["gender"]

def test_fairness_report():
    from src.compliance import get_fairness_auditor
    auditor = get_fairness_auditor()
    report = auditor.generate_fairness_report()
    assert "overall_fairness_assessment" in report
    assert "audit_id" in report

def test_privacy_report():
    from src.compliance import get_privacy_engine
    pe = get_privacy_engine()
    result = pe.membership_inference_test()
    assert result["privacy_risk"] in ["LOW", "MEDIUM", "HIGH"]
    dp = pe.differential_privacy_check(epsilon=0.8)
    assert dp["privacy_level"] == "Strong (ε<1)"

def test_decision_logger():
    from src.compliance import get_decision_logger
    logger = get_decision_logger()
    entry = logger.log_decision(
        "TestDistrict", "Red", {"feature": 0.8}, "EXP-001"
    )
    assert "decision_id" in entry
    assert logger.count() >= 1
    decisions = logger.retrieve()
    assert len(decisions) >= 1

def test_reg_checklist():
    from src.compliance import get_reg_checker
    result = get_reg_checker().check_all()
    assert "checklist" in result
    assert "overall_status" in result
    assert len(result["checklist"]) > 0


# ═══════════════════════════════════════════════════════════════════════════
# 10. FEDERATED LEARNING
# ═══════════════════════════════════════════════════════════════════════════

def test_dp_engine():
    from src.federated import DPEngine
    dp = DPEngine(eps=0.8)
    grads = [0.5, -0.3, 0.2, 0.1]
    noisy = dp.privatize(grads)
    assert len(noisy) == len(grads)
    report = dp.report()
    assert "epsilon" in report
    assert report["epsilon"] == 0.8

def test_federated_client_train():
    from src.federated import FederatedClient, _rw
    client = FederatedClient("Maharashtra")
    gw = _rw(64)
    update = client.train(gw)
    assert update["state_name"] == "Maharashtra"
    assert len(update["private_gradients"]) == 64
    assert 0 < update["local_accuracy"] <= 1

def test_federated_server_round():
    from src.federated import FederatedAggregationServer, FederatedClient
    server = FederatedAggregationServer()
    for state in ["Maharashtra", "Gujarat", "Rajasthan"]:
        server.register(FederatedClient(state))
    result = server.run_round()
    assert result["round"] == 1
    assert result["n_clients"] >= 1
    assert 0 < result["global_accuracy"] <= 1

def test_federated_network_status():
    from src.federated import get_fed_server
    fed = get_fed_server()
    status = fed.network_status()
    assert status["total_nodes"] == 28
    # Run one round to get accuracy
    fed.run_round()
    status2 = fed.network_status()
    assert status2["server_round"] >= 1


if __name__ == "__main__":
    # Run manually if pytest not available
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for test in tests:
        try:
            test()
            print(f"  ✓ {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  ✗ {test.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {passed+failed} tests")
