"""
PPIS — Main Entry Point
=======================
Usage:
  python main.py                    # Start API server (default port 8000)
  python main.py --port 9000        # Custom port
  python main.py --demo             # Run system demo / smoke test
  python main.py --fed-rounds 5     # Run 5 federated training rounds
  python main.py --test             # Run test suite
"""

import sys
import argparse


def run_demo():
    """Quick smoke-test of the entire PPIS pipeline."""
    print("\n" + "="*60)
    print(" PPIS — Public Pulse Intelligence System")
    print(" System Demo & Smoke Test")
    print("="*60)

    # ── Data Pipeline ───────────────────────────────────────────────
    print("\n[1/8] Data Pipeline...")
    from src.data import get_pipeline
    pipeline = get_pipeline()
    record = pipeline.simulate_social_media_message("Hisar")
    eco = pipeline.simulate_economic_data("Hisar")
    print(f"  ✓ Social media message: '{record['text'][:60]}...'")
    print(f"  ✓ Economic data: inflation={eco['inflation_index']:.1f}, "
          f"unemployment={eco['unemployment_rate']:.1f}%")

    # ── NLP Pipeline ────────────────────────────────────────────────
    print("\n[2/8] NLP Pipeline (Multilingual Sentiment + Emotion + Topics)...")
    from src.nlp import get_nlp_pipeline
    nlp = get_nlp_pipeline()
    texts = [pipeline.simulate_social_media_message("Hisar")["text"] for _ in range(20)]
    result = nlp.process_batch(texts)
    sa = result["sentiment_aggregate"]
    print(f"  ✓ Processed {result['total_documents']} documents")
    print(f"  ✓ Sentiment: mean={sa['mean_sentiment_score']:.3f}, "
          f"pos={sa['positive_pct']:.1f}%, neg={sa['negative_pct']:.1f}%")

    # ── ML Pipeline ─────────────────────────────────────────────────
    print("\n[3/8] ML Pipeline (Feature Engineering + Classification + Anomaly)...")
    from src.ml import get_ml_pipeline
    ml = get_ml_pipeline()
    social = {"hospital_occupancy": 78, "crime_rate_per_100k": 320,
              "school_attendance_pct": 72, "gender_ratio": 912}
    insight = ml.run_inference("Hisar", result, social, eco)
    cls = insight["classification"]
    print(f"  ✓ Risk class: {cls['predicted_class']} "
          f"(score={cls['risk_score']:.3f}, conf={cls['confidence']:.3f})")
    print(f"  ✓ Anomalies detected: {insight['anomalies']['count']}")
    print(f"  ✓ Forecast MAPE estimate: {insight['forecast']['mape_estimate']:.1f}%")

    # ── XAI ─────────────────────────────────────────────────────────
    print("\n[4/8] Explainability (LIME + SHAP + Causal)...")
    from src.xai import get_lime, get_shap, get_causal, get_narrative
    lime = get_lime()
    shap = get_shap()
    causal = get_causal()
    lime_r = lime.explain_instance(insight["features"], cls["predicted_class"],
                                    cls["confidence"])
    shap_r = shap.feature_importance_analysis()
    causal_r = causal.get_causal_graph()
    print(f"  ✓ LIME: {len(lime_r['explanation'])} features, "
          f"fidelity={lime_r['fidelity_score']:.3f}")
    print(f"  ✓ SHAP: top feature = {shap_r[0]['feature']} "
          f"({shap_r[0]['shap_importance']:.3f})")
    print(f"  ✓ Causal DAG: {causal_r['nodes'][:3]}... "
          f"({len(causal_r['edges'])} edges)")

    # ── Causal Inference ────────────────────────────────────────────
    print("\n[5/8] Causal Inference Engine (ATE estimation)...")
    from src.causal import get_estimator, get_cf_simulator
    est = get_estimator()
    ate_r = est.estimate_ate("Inflation", "MSME Stress", ["GDP", "Trade"])
    cf_r = get_cf_simulator().simulate("minimum_wage", 20, months=12, n_sims=200)
    print(f"  ✓ ATE(Inflation→MSME): {ate_r['ate']:.3f} "
          f"(95% CI: [{ate_r['ci_lower']:.3f}, {ate_r['ci_upper']:.3f}])")
    print(f"  ✓ Monte Carlo verdict: {cf_r['verdict'][:60]}")

    # ── GNN ─────────────────────────────────────────────────────────
    print("\n[6/8] Graph Neural Network (District Spillover)...")
    from src.gnn import get_gnn, get_district_graph
    graph = get_district_graph()
    gnn = get_gnn()
    spillover = gnn.predict_spillover("Hisar", graph)
    print(f"  ✓ District graph: {graph['n_nodes']} nodes, "
          f"{graph['n_edges']} edges")
    print(f"  ✓ Spillover from Hisar: affects "
          f"{spillover['n_affected_neighbors']} neighbors")

    # ── Policy Simulation ────────────────────────────────────────────
    print("\n[7/8] Policy Simulation Laboratory...")
    from src.simulation import get_simulator
    sim = get_simulator()
    sim_r = sim.simulate("minimum_wage", 20, months=12, n_simulations=500)
    deltas = sim_r["deltas_pct"]
    print(f"  ✓ Minimum wage +20%:")
    print(f"    Employment: {deltas['employment_rate']:+.2f}%  "
          f"Consumption: {deltas['consumption']:+.2f}%  "
          f"Inflation: {deltas['inflation']:+.2f}%")
    print(f"  ✓ Verdict: {sim_r['verdict']}")

    # ── Federated Learning ───────────────────────────────────────────
    print("\n[8/8] Federated Learning Network (1 training round)...")
    from src.federated import get_fed_server
    fed = get_fed_server()
    status = fed.network_status()
    round_r = fed.run_round()
    print(f"  ✓ Network: {status['total_nodes']} state nodes online")
    print(f"  ✓ Round {round_r['round']}: "
          f"clients={round_r['n_clients']}, "
          f"accuracy={round_r['global_accuracy']:.4f}")

    print("\n" + "="*60)
    print(" ✅  All PPIS systems operational")
    print("="*60 + "\n")


def run_tests():
    """Run the test suite."""
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        capture_output=False
    )
    sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="PPIS — Public Pulse Intelligence System")
    parser.add_argument("--host", default="0.0.0.0", help="API server host")
    parser.add_argument("--port", type=int, default=8000, help="API server port")
    parser.add_argument("--demo", action="store_true", help="Run system demo")
    parser.add_argument("--fed-rounds", type=int, default=0, metavar="N",
                        help="Run N federated training rounds and exit")
    parser.add_argument("--test", action="store_true", help="Run test suite")
    args = parser.parse_args()

    if args.test:
        run_tests()
        return

    if args.demo:
        run_demo()
        return

    if args.fed_rounds > 0:
        from src.federated import get_fed_server
        fed = get_fed_server()
        print(f"Running {args.fed_rounds} federated training rounds...")
        results = fed.run_n_rounds(args.fed_rounds)
        for r in results:
            print(f"  Round {r['round']:3d}: "
                  f"clients={r['n_clients']:2d}  "
                  f"accuracy={r['global_accuracy']:.4f}  "
                  f"loss={r['avg_loss']:.4f}")
        status = fed.network_status()
        print(f"\nFinal global accuracy: {status['global_accuracy']:.4f}")
        return

    # Default: start API server
    from src.api import run_server
    print(f"\n PPIS API Server")
    print(f" Listening on http://{args.host}:{args.port}")
    print(f" Dashboard: http://localhost:{args.port}/")
    print(f" Health:    http://localhost:{args.port}/health")
    print(f" Districts: http://localhost:{args.port}/api/v1/districts\n")
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
