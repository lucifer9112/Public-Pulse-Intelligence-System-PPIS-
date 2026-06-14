"""PPIS Test Suite — run: python3 tests/test_all.py"""
import sys, os, math, random, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestUtils(unittest.TestCase):
    def test_haversine(self):
        from src.utils import haversine_distance
        d = haversine_distance((19.076,72.878),(18.52,73.856))
        self.assertAlmostEqual(d, 120, delta=30)
    def test_normalize(self):
        from src.utils import normalize
        self.assertAlmostEqual(normalize(50,0,100), 0.5)
    def test_clamp(self):
        from src.utils import clamp
        self.assertEqual(clamp(-5,0,10), 0); self.assertEqual(clamp(15,0,10), 10)
    def test_cache(self):
        from src.utils import InMemoryCache
        c = InMemoryCache(); c.set("k",42); self.assertEqual(c.get("k"),42)
    def test_generate_id(self):
        from src.utils import generate_id
        self.assertNotEqual(generate_id("X-"), generate_id("X-"))

class TestDataQuality(unittest.TestCase):
    def setUp(self):
        from src.data import DataQualityEngine
        self.e = DataQualityEngine()
        self.recs = [{"id":i,"inflation_index":100+i,"unemployment_rate":7.0,"gender":"male"} for i in range(50)]
    def test_completeness(self):
        s = self.e.validate_completeness(self.recs)
        self.assertGreater(s.get("id",0), 0.9)
    def test_duplicates(self):
        d = self.e.detect_duplicates(self.recs[:5]+self.recs[:3], ["id"])
        self.assertGreaterEqual(len(d), 3)
    def test_ranges(self):
        bad = [{"inflation_index":999}]
        v = self.e.validate_ranges(bad); self.assertIn("inflation_index",v)
    def test_impute(self):
        m = [{"x":i if i%5 else None} for i in range(20)]
        c = self.e.handle_missing_values(m)
        self.assertTrue(all(r["x"] is not None for r in c))
    def test_report(self):
        r = self.e.generate_quality_report(self.recs)
        self.assertIn("overall_quality_score", r)

class TestNLP(unittest.TestCase):
    def setUp(self):
        from src.nlp import MultilingualSentimentAnalyzer, EmotionClassifier, TopicModeler
        self.sa = MultilingualSentimentAnalyzer()
        self.ec = EmotionClassifier()
        self.tm = TopicModeler()
    def test_sentiment_score_range(self):
        r = self.sa.analyze("Government is doing great work")
        self.assertGreaterEqual(r["sentiment_score"], -1.0)
        self.assertLessEqual(r["sentiment_score"],  1.0)
    def test_negative_text(self):
        r = self.sa.analyze("corruption unemployment failure scam crisis")
        self.assertEqual(r["polarity"], "negative")
    def test_batch_len(self):
        self.assertEqual(len(self.sa.batch_analyze(["a","b","c"])), 3)
    def test_emotion_keys(self):
        r = self.ec.classify("I am very angry about this"); self.assertIn("dominant_emotion", r)
    def test_topic_economic(self):
        t = self.tm.infer_topics("inflation price unemployment msme loan")
        self.assertTrue(any(x["topic_id"]=="T01" for x in t))

class TestML(unittest.TestCase):
    def setUp(self):
        from src.ml import GovernanceTimeSeriesForecaster, MultiMethodAnomalyDetector, GovernanceMetricClassifier
        self.fc = GovernanceTimeSeriesForecaster("idx")
        self.fc.fit([100+random.gauss(0,5) for _ in range(90)])
        self.ad = MultiMethodAnomalyDetector()
        self.ad.fit([random.gauss(100,5) for _ in range(100)])
        self.clf = GovernanceMetricClassifier()
    def test_forecast_length(self):
        r = self.fc.forecast(30); self.assertEqual(len(r["forecast_value"]),30)
    def test_ci_ordered(self):
        r = self.fc.forecast(10)
        for lo,mid,hi in zip(r["forecast_lower_95"],r["forecast_value"],r["forecast_upper_95"]):
            self.assertLessEqual(lo,mid); self.assertLessEqual(mid,hi)
    def test_anomaly_obvious(self):
        r = self.ad.detect([100.0]*9+[999.0])
        self.assertGreater(r["total_anomalies"],0)
    def test_classify_high_risk(self):
        f = {"economic_stress":0.9,"unemployment_rate":28,"inflation_index":140,
             "social_vulnerability":0.85,"crime_index":0.8,"sentiment_score":-0.7}
        r = self.clf.predict(f); self.assertIn(r["predicted_class"],["Red","Critical"])

class TestXAI(unittest.TestCase):
    def setUp(self):
        from src.xai import GovernanceLIMEExplainer, GovernanceSHAPExplainer, CausalExplainer
        self.lime = GovernanceLIMEExplainer(["unemployment","inflation","sentiment"])
        self.shap = GovernanceSHAPExplainer()
        self.causal = CausalExplainer()
    def test_lime_type(self):
        r = self.lime.explain_instance({"unemployment":0.8,"inflation":0.7},"Red",0.85)
        self.assertEqual(r["type"],"lime")
    def test_shap_sorted(self):
        imp = self.shap.feature_importance_analysis()
        s = [x["shap_importance"] for x in imp]
        self.assertEqual(s, sorted(s,reverse=True))
    def test_causal_graph(self):
        g = self.causal.get_causal_graph()
        self.assertGreater(len(g["nodes"]),0); self.assertGreater(len(g["edges"]),0)

class TestCausal(unittest.TestCase):
    def setUp(self):
        from src.causal import CausalDiscoveryEngine, CausalEffectEstimator
        self.disc = CausalDiscoveryEngine()
        self.est  = CausalEffectEstimator()
    def test_discovery(self):
        g = self.disc.discover_causal_structure([],"pc")
        self.assertIn("nodes",g); self.assertIn("edges",g)
    def test_known_ate(self):
        r = self.est.estimate_ate("Inflation","MSME Stress")
        self.assertAlmostEqual(r["ate"],0.38,places=1)
    def test_ci_ordered(self):
        r = self.est.estimate_ate("MSME Stress","Unemployment")
        self.assertLessEqual(r["ci_lower"],r["ate"]); self.assertGreaterEqual(r["ci_upper"],r["ate"])

class TestSimulation(unittest.TestCase):
    def setUp(self):
        from src.simulation import DigitalTwinSimulator
        self.twin = DigitalTwinSimulator()
    def test_simulate_structure(self):
        r = self.twin.simulate("minimum_wage",20,months=6,n_simulations=100)
        self.assertIn("summary",r); self.assertIn("deltas_pct",r); self.assertIn("verdict",r)
    def test_compare_policies(self):
        c = self.twin.compare_policies([{"type":"minimum_wage","magnitude":20},
                                        {"type":"agricultural_subsidy","magnitude":15}],months=3)
        self.assertEqual(len(c["policies"]),2)

class TestCompliance(unittest.TestCase):
    def setUp(self):
        from src.compliance import BiasAndFairnessAuditor, PrivacyAuditEngine, DecisionLogger
        self.fa = BiasAndFairnessAuditor()
        self.pe = PrivacyAuditEngine()
        self.dl = DecisionLogger()
    def test_demographic_parity_attrs(self):
        r = self.fa.audit_demographic_parity()
        for a in ["gender","region","caste","age_group"]: self.assertIn(a,r)
    def test_equalized_odds(self):
        r = self.fa.audit_equalized_odds()
        for v in r.values(): self.assertIn("fpr_by_group",v)
    def test_privacy_low_risk(self):
        r = self.pe.membership_inference_test()
        self.assertEqual(r["privacy_risk"],"LOW")
    def test_dp_strong(self):
        r = self.pe.differential_privacy_check(0.8)
        self.assertIn("Strong",r["privacy_level"])
    def test_decision_log(self):
        self.dl.log_decision("Mumbai","Red",{"x":0.8},"EXP-1")
        self.assertEqual(self.dl.count(),1)
        self.assertEqual(self.dl.retrieve()[0]["district_id"],"Mumbai")

class TestFederated(unittest.TestCase):
    def setUp(self):
        from src.federated import FederatedClient, FederatedAggregationServer, DPEngine
        self.dp     = DPEngine(eps=1.0)
        self.client = FederatedClient("Maharashtra")
        self.server = FederatedAggregationServer(min_c=1)
        from src.federated import FederatedClient as FC
        self.server.register(FC("Gujarat"))
        self.server.register(FC("Haryana"))
    def test_local_train(self):
        r = self.client.train([0.1]*50)
        self.assertIn("private_gradients", r)
        self.assertEqual(len(r["private_gradients"]), 50)
    def test_gradient_noisy(self):
        r1 = self.client.train([0.0]*50)
        r2 = self.client.train([0.0]*50)
        self.assertNotEqual(r1["private_gradients"], r2["private_gradients"])
    def test_run_round(self):
        r = self.server.run_round()
        self.assertIn("global_accuracy", r)
        self.assertGreater(r["global_accuracy"], 0)
    def test_dp_privatize(self):
        large = [10.0]*20
        noised = self.dp.privatize(large)
        self.assertEqual(len(noised), len(large))
        self.assertNotEqual(noised, large)

class TestGNN(unittest.TestCase):
    def setUp(self):
        from src.gnn import DistrictGraphBuilder, PolicyNetworkGNN
        self.builder = DistrictGraphBuilder(500.0)
        self.graph   = self.builder.build()
        self.gnn     = PolicyNetworkGNN()
    def test_graph_has_nodes(self):
        self.assertGreater(self.graph["n_nodes"],0)
    def test_predict_all(self):
        r = self.gnn.predict_all(self.graph)
        self.assertEqual(len(r),self.graph["n_nodes"])
    def test_predict_node_sums_to_one(self):
        p = self.gnn.predict_node([0.5]*8,[[0.4]*8])
        self.assertAlmostEqual(sum(p),1.0,places=2)
    def test_spillover(self):
        r = self.gnn.predict_spillover("Mumbai",self.graph,0.2)
        self.assertIn("spillovers",r)

if __name__ == "__main__":
    unittest.main(verbosity=2)
