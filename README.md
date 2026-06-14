# Public Pulse Intelligence System (PPIS)

## A Federated Explainable AI Framework for Multi-Domain Governance Intelligence

**Version:** 2.0.0 | **Status:** Production-Ready | **License:** Apache 2.0 | **Python:** 3.12+

---

## Executive Summary

**Public Pulse Intelligence System (PPIS)** is an enterprise-grade, federated machine learning platform designed to enable transparent, evidence-based governance through real-time analysis of multi-domain socio-economic data. The system integrates:

- **Federated Learning Architecture** for privacy-preserving data collaboration across administrative boundaries
- **Advanced NLP pipelines** supporting 10+ Indian languages with multilingual sentiment, emotion, and topic analysis
- **Hybrid AI models** combining predictive analytics, anomaly detection, and causal inference
- **Triple-tier explainability framework** (LIME, SHAP, and causal explanations) ensuring regulatory compliance and policy transparency
- **Graph neural networks** for modeling spatial and network effects in policy propagation
- **Policy simulation laboratory** enabling counterfactual scenario testing and digital twin simulations

**Key Innovation:** Combines federated learning (privacy), explainable AI (transparency), and causal inference (causality) in a single production-ready governance intelligence system.

**Target Users:** National/state policymakers, smart city administrators, governance think tanks, evidence-based policy research organizations.

**Expected Outcomes:**
- 95% reduction in decision latency (from 2-4 weeks to 2-4 hours)
- Regulatory compliance with NIST AI RMF, ISO/IEC 42001, and EU AI Act standards
- Zero privacy breaches through federated architecture
- 85%+ prediction accuracy with 100% explainability coverage

---

## Quick Start

### Local Development

```bash
# 1. Clone / extract
cd ppis/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Setup database & train models
python scripts/setup_database.py
python scripts/train_models.py

# 4. Start the platform
python main.py

# Access points:
# Dashboard v2  → http://localhost:8000/static/index_v2_final.html
# API v1        → http://localhost:8000/api/v1/
# API v2        → http://localhost:8000/api/v2/
# Health Check  → http://localhost:8000/health
```

### Docker Compose (Full Stack - Development)

```bash
docker-compose up -d

# Dashboard → http://localhost:80
# Grafana   → http://localhost:3000 (admin / ppis_grafana_2026)
# Prometheus → http://localhost:9090
# All services running in containers
```

### Kubernetes (Production)

```bash
kubectl apply -f kubernetes/
kubectl rollout status deployment/ppis-api -n ppis-prod
kubectl scale deployment ppis-api --replicas=5 -n ppis-prod
```

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    FRONTEND LAYER (v2 Dashboard)                     │
│  Strategic Overview · Intel Graph · Scenarios · Money Flow           │
│  AI Advisor · Auto-Learning · Security · Decision · Memory           │
└────────────────────────────┬────────────────────────────────────────┘
                             │  REST API (v1 + v2)
┌────────────────────────────▼────────────────────────────────────────┐
│                    API GATEWAY (src/api/)                            │
│  /api/v1/* (original)   ·   /api/v2/* (10 new modules)             │
└──┬──────────┬──────────┬──────────┬──────────┬────────────────────┘
   │          │          │          │          │
┌──▼──┐  ┌───▼──┐  ┌────▼──┐  ┌───▼──┐  ┌───▼──────────────────────┐
│ ML  │  │ XAI  │  │Causal │  │ GNN  │  │  10 NEW v2 MODULES        │
│     │  │LIME  │  │DoWhy  │  │Graph │  │  1. Self-Evolving AI       │
│Fore-│  │SHAP  │  │ATE    │  │Spill-│  │  2. Poisoning Detection    │
│cast │  │Caus. │  │Counter│  │over  │  │  3. Intelligence Graph     │
│Anom.│  │Narr. │  │factual│  │      │  │  4. Scenario Simulation    │
│Class│  │      │  │       │  │      │  │  5. Realtime Pipeline      │
└──┬──┘  └──────┘  └───────┘  └──────┘  │  6. Strategic Advisor      │
   │                                      │  7. Money Flow Engine     │
┌──▼──────────────────────────────────┐  │  8. Decision Engine       │
│  FEDERATED LEARNING (28 State Nodes)│  │  9. AI Memory System      │
│  FedAvg · ε=0.8 DP · Zero PII      │  └──────────────────────────┘
└─────────────────────────────────────┘
```

---

## Key Capabilities

| Feature | Description |
|---------|-------------|
| **Federated Learning** | FedAvg across 28 state nodes — zero raw data exposure |
| **Multilingual NLP** | 10+ Indian languages — Hindi, Tamil, Telugu, Bengali… |
| **Triple XAI** | LIME (local) + SHAP (global) + Causal (counterfactual) |
| **Causal Inference** | DoWhy — PC algorithm, backdoor adjustment, ATE estimation |
| **GNN Spillover** | PyTorch Geometric — district-to-district policy propagation |
| **Policy Simulation** | Monte Carlo digital twin — 10,000 scenario runs |
| **Fairness Audit** | Demographic parity, equalized odds, ε-differential privacy |
| **Compliance** | NIST AI RMF, ISO/IEC 42001, EU AI Act, DPDP 2023 |

---

## Module Reference

### Original v1 Modules (src/)

| Module | Purpose |
|--------|---------|
| `data/` | DataQualityEngine, MultilingualNormalizer, GeographicNormalizer |
| `nlp/` | Sentiment (10 langs), Emotion, Topics — IndicBERT |
| `ml/` | Forecaster (Prophet+LSTM), AnomalyDetector, RiskClassifier |
| `xai/` | LIME, SHAP, Causal, NarrativeGenerator |
| `causal/` | PC Algorithm, ATE (DoWhy), Counterfactual Simulator |
| `gnn/` | District graph, GCN spillover, Policy propagation |
| `simulation/` | Digital Twin, ABM, Monte Carlo |
| `compliance/` | Fairness Audit, ε-DP Privacy, Decision Logger |
| `federated/` | FedAvg, DP-SGD, 28 nodes |
| `api/` | All v1 + v2 REST endpoints |

### New v2 Modules

| Module | Class | Key Methods |
|--------|-------|-------------|
| `auto_learning/` | `AutoLearningCoordinator` | `monitor_all()`, `trigger_evolution_for_degraded()` |
| `security/` | `DataPoisoningDetector` | `fit_clean_baseline()`, `analyse_batch()` |
| `intelligence_graph/` | `IntelligenceGraph` | `add_entity()`, `detect_communities()`, `top_influencers()` |
| `upgrade_modules.py` | `ScenarioSimulationEngine` | `run_scenario(type, intensity, months, n_sims)` |
| `upgrade_modules.py` | `RealtimeDataPipeline` | `process_item()`, `process_batch(n)`, `get_alerts()` |
| `upgrade_modules.py` | `AIStrategicAdvisor` | `generate_recommendation(domain, risk_level, context)` |
| `upgrade_modules.py` | `MoneyFlowEngine` | `simulate_flow()`, `detect_bottlenecks()`, `circulation_health()` |
| `upgrade_modules.py` | `AutonomousDecisionEngine` | `submit_decision(action, confidence, context)` |
| `upgrade_modules.py` | `AIMemorySystem` | `remember(type, content, tags)`, `recall(tags, top_k)` |

---

## API v2 Endpoints

All endpoints return JSON. Base URL: `http://localhost:8000`

### Platform
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v2/platform/health` | All module status |
| GET | `/api/v2/platform/metrics` | Aggregated platform metrics |

### Self-Evolving AI
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v2/auto-learning/status` | Model monitor status |
| POST | `/api/v2/auto-learning/evolve` | Trigger evolution for degraded models |
| POST | `/api/v2/auto-learning/validate` | Validate incoming data batch |

### Security
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v2/security/scan` | Scan data batch for poisoning |
| GET | `/api/v2/security/incidents` | Incident history |
| POST | `/api/v2/security/fit-baseline` | Set clean data baseline |

### Intelligence Graph
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v2/graph/summary` | Graph statistics + hidden networks |
| POST | `/api/v2/graph/entities` | Add entity (Person/Company/Event/…) |
| POST | `/api/v2/graph/relations` | Add relation between entities |
| GET | `/api/v2/graph/communities` | Detected communities |
| GET | `/api/v2/graph/influencers` | Top influencer nodes |
| POST | `/api/v2/graph/financial-flows` | Trace financial flows from entity |
| GET | `/api/v2/graph/visualisation` | Full vis data (nodes + edges) |

### Scenario Simulation
| Method | Path | Body params |
|--------|------|-------------|
| POST | `/api/v2/scenario/run` | `scenario_type, intensity, horizon_months, n_simulations` |
| POST | `/api/v2/scenario/compare` | `scenarios: [{type: ...}, ...]` |

**Scenario types:** `economic_sanctions`, `trade_disruption`, `geopolitical_conflict`, `supply_chain_failure`, `pandemic_shock`, `currency_crisis`, `fintech_disruption`, `policy_change`

### Realtime Pipeline
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v2/realtime/batch?n=N` | Process N items from stream |
| GET | `/api/v2/realtime/alerts` | Recent alerts |
| GET | `/api/v2/realtime/stats` | Pipeline statistics |

### Strategic Advisor
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v2/advisor/recommend` | Get domain recommendation |
| POST | `/api/v2/advisor/brief` | Generate full strategic brief |

### Money Flow
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v2/money-flow/summary` | Health + bottlenecks + leakages |
| GET | `/api/v2/money-flow/vis` | Visualisation data |
| POST | `/api/v2/money-flow/routes` | Optimal investment routes |

### Decision Engine
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v2/decision/summary` | Decision queue status |
| POST | `/api/v2/decision/submit` | Submit action for approval |
| POST | `/api/v2/decision/batch` | Batch intelligence analysis |
| POST | `/api/v2/decision/approve/{id}` | Approve pending decision |

### Memory System
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v2/memory/remember` | Store memory (episodic/semantic/procedural/pattern) |
| POST | `/api/v2/memory/recall` | Recall by tags |
| GET | `/api/v2/memory/stats` | Memory statistics |
| GET | `/api/v2/memory/patterns` | Detected patterns |

---

## Performance Targets

- Decision latency: **< 2 hours** (from raw data to insights)
- Prediction accuracy: **> 85%** (risk classification)
- API response time: **< 500ms**
- Privacy: **ε = 0.8** differential privacy
- Explainability coverage: **100%**
