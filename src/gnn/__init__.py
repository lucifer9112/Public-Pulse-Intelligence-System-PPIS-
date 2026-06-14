"""
PPIS Graph Neural Network Layer
================================
Spatial Spillover · District Policy Network · Temporal GNN

Production: PyTorch Geometric (torch-geometric 2.5)
Demo: full graph data structures + adjacency computations
      without requiring GPU/CUDA.
"""

import random
import math
from typing import List, Dict, Optional, Tuple
from src.utils import get_logger, haversine_distance, clamp, safe_mean, now_ist
from src.data import INDIA_DISTRICTS

logger = get_logger("ppis.gnn")


# ═══════════════════════════════════════════════════════════════════════════
# 1.  DISTRICT GRAPH BUILDER
# ═══════════════════════════════════════════════════════════════════════════

class DistrictGraphBuilder:
    """
    Build the India district policy network.

    Nodes  : Districts (with socio-economic feature vectors)
    Edges  : Districts within distance_threshold_km
    Weights: Migration / trade flow volumes
    """

    def __init__(self, distance_threshold_km: float = 100.0):
        self.threshold = distance_threshold_km
        self.districts = INDIA_DISTRICTS
        self.graph: Optional[dict] = None

    def build(self, node_features: Optional[Dict[str, List[float]]] = None) -> dict:
        """
        Build the district adjacency graph.

        Returns:
            {
                'nodes': [...],
                'edges': [...],
                'adjacency_matrix': [[...]],
                'node_features': {...},
            }
        """
        nodes = []
        for d in self.districts:
            features = node_features.get(d["district"], []) if node_features else []
            if not features:
                # Simulate normalised feature vector
                features = [
                    clamp(random.gauss(0.5, 0.15), 0, 1),  # population (norm)
                    clamp(random.gauss(0.55, 0.12), 0, 1), # gdp_per_capita
                    clamp(random.gauss(0.08, 0.03), 0, 1), # unemployment_rate
                    clamp(random.gauss(0.70, 0.10), 0, 1), # education_level
                    clamp(random.gauss(0.65, 0.10), 0, 1), # health_index
                    clamp(random.gauss(0.60, 0.12), 0, 1), # infrastructure_score
                    clamp(random.gauss(0.20, 0.08), 0, 1), # poverty_rate
                    clamp(random.gauss(0.75, 0.10), 0, 1), # literacy_rate
                ]
            nodes.append({
                "id": d["district"],
                "state": d["state"],
                "coordinates": d["coordinates"],
                "population": d["population"],
                "features": [round(f, 4) for f in features],
            })

        # Build edges from geographic proximity
        edges = []
        n = len(nodes)
        adj = [[0.0] * n for _ in range(n)]

        for i in range(n):
            for j in range(i + 1, n):
                dist = haversine_distance(
                    nodes[i]["coordinates"],
                    nodes[j]["coordinates"],
                )
                if dist <= self.threshold:
                    # Edge weight: inverse distance (normalized migration proxy)
                    weight = round(1.0 / (1 + dist / 100), 4)
                    edges.append({
                        "source": nodes[i]["id"],
                        "target": nodes[j]["id"],
                        "source_idx": i,
                        "target_idx": j,
                        "distance_km": round(dist, 1),
                        "weight": weight,
                        "edge_type": "geographic_proximity",
                    })
                    edges.append({
                        "source": nodes[j]["id"],
                        "target": nodes[i]["id"],
                        "source_idx": j,
                        "target_idx": i,
                        "distance_km": round(dist, 1),
                        "weight": weight,
                        "edge_type": "geographic_proximity",
                    })
                    adj[i][j] = weight
                    adj[j][i] = weight

        self.graph = {
            "nodes": nodes,
            "edges": edges,
            "adjacency_matrix": adj,
            "n_nodes": n,
            "n_edges": len(edges) // 2,
            "threshold_km": self.threshold,
            "timestamp": now_ist().isoformat(),
        }

        logger.info(
            f"District graph built: {n} nodes, "
            f"{self.graph['n_edges']} edges "
            f"(threshold {self.threshold} km)"
        )
        return self.graph

    def get_neighbors(self, district_name: str) -> List[dict]:
        """Return neighbor districts with edge metadata."""
        if not self.graph:
            self.build()
        return [
            e for e in self.graph["edges"]
            if e["source"] == district_name
        ]

    def get_node_index(self, district_name: str) -> Optional[int]:
        if not self.graph:
            self.build()
        for i, n in enumerate(self.graph["nodes"]):
            if n["id"] == district_name:
                return i
        return None


# ═══════════════════════════════════════════════════════════════════════════
# 2.  GNN — MOCK INFERENCE  (simulates PyTorch Geometric output)
# ═══════════════════════════════════════════════════════════════════════════

class PolicyNetworkGNN:
    """
    Simulate a 2-layer Graph Convolutional Network.

    Architecture (production):
        GCNConv(8, 64) → ReLU → Dropout(0.5)
        GCNConv(64, 32) → ReLU → Dropout(0.5)
        Linear(32, 10) → Softmax

    Output: per-node risk class probabilities after message passing
    (i.e., each district's prediction is informed by its neighbors).
    """

    def __init__(self, n_features: int = 8, hidden: int = 64,
                 out: int = 32, n_classes: int = 4):
        self.n_features = n_features
        self.hidden = hidden
        self.out = out
        self.n_classes = n_classes
        self._is_trained = False
        logger.info("PolicyNetworkGNN initialised "
                    f"(features={n_features}, hidden={hidden}, "
                    f"classes={n_classes})")

    def _message_passing(self, features: List[float],
                          neighbor_features: List[List[float]]) -> List[float]:
        """
        Simulate one round of graph convolution:
        new_features = mean(self_features + neighbor_features)
        """
        all_feats = [features] + neighbor_features
        aggregated = [
            safe_mean([f[i] for f in all_feats if i < len(f)])
            for i in range(len(features))
        ]
        # Simulated non-linear transformation
        return [clamp(x * random.uniform(0.85, 1.15), 0, 1)
                for x in aggregated]

    def predict_node(self, node_features: List[float],
                     neighbor_features: List[List[float]]) -> List[float]:
        """
        Return class probabilities for a single node after 2-layer GCN.
        """
        # Layer 1 message passing
        h1 = self._message_passing(node_features, neighbor_features)
        # Layer 2
        h2 = self._message_passing(h1, [n[:len(h1)] for n in neighbor_features])

        # Linear → softmax simulation
        risk_score = safe_mean(h2)
        raw = [
            1 / (1 + abs(risk_score - t))
            for t in [0.2, 0.45, 0.65, 0.85]
        ]
        total = sum(raw)
        return [round(r / total, 4) for r in raw]

    def predict_all(self, graph: dict) -> List[dict]:
        """Run GNN inference on all district nodes."""
        nodes   = graph["nodes"]
        adj     = graph["adjacency_matrix"]
        results = []

        for i, node in enumerate(nodes):
            neighbor_idx = [j for j, w in enumerate(adj[i]) if w > 0]
            neighbor_feats = [nodes[j]["features"] for j in neighbor_idx]
            probs = self.predict_node(node["features"], neighbor_feats)
            predicted_cls = probs.index(max(probs))
            classes = ["Green", "Yellow", "Red", "Critical"]
            results.append({
                "district": node["id"],
                "state": node["state"],
                "class_probabilities": {
                    classes[k]: probs[k] for k in range(4)
                },
                "predicted_class": classes[predicted_cls],
                "risk_score": round(
                    sum(k * p for k, p in enumerate(probs)) / 3, 4
                ),
                "n_neighbors": len(neighbor_idx),
            })

        self._is_trained = True
        return results

    def predict_spillover(self, policy_district: str,
                          graph: dict, policy_change: float = 0.2) -> dict:
        """
        Predict how a policy change in one district
        propagates to its neighbors over time.

        Returns:
            {
                'source_district': str,
                'immediate_effect': float,
                'spillovers': [{district, effect, lag_days}]
            }
        """
        nodes = {n["id"]: n for n in graph["nodes"]}
        adj   = graph["adjacency_matrix"]
        idx   = next(
            (i for i, n in enumerate(graph["nodes"])
             if n["id"] == policy_district),
            None,
        )
        if idx is None:
            return {"error": f"District '{policy_district}' not found"}

        neighbor_edges = [
            e for e in graph["edges"] if e["source"] == policy_district
        ]

        spillovers = []
        for edge in neighbor_edges[:8]:  # top 8 neighbors
            effect = policy_change * edge["weight"] * random.uniform(0.4, 0.9)
            lag_days = max(1, int(edge["distance_km"] / 20))  # ~20 km/day propagation
            spillovers.append({
                "district": edge["target"],
                "spillover_effect": round(effect, 4),
                "lag_days": lag_days,
                "distance_km": edge["distance_km"],
                "propagation_channel": random.choice(
                    ["migration", "trade", "commodity_price", "political"]
                ),
            })

        spillovers.sort(key=lambda x: -x["spillover_effect"])

        return {
            "source_district": policy_district,
            "policy_change": policy_change,
            "immediate_effect": round(policy_change, 4),
            "n_affected_neighbors": len(spillovers),
            "spillovers": spillovers,
            "cascade_risk": round(
                safe_mean([s["spillover_effect"] for s in spillovers]), 4
            ),
            "timestamp": now_ist().isoformat(),
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3.  POLICY NETWORK ANALYSER
# ═══════════════════════════════════════════════════════════════════════════

class PolicyNetworkAnalyser:
    """
    Analyse structural properties of the policy network graph.
    """

    def __init__(self, graph: dict):
        self.graph = graph

    def degree_distribution(self) -> List[dict]:
        """Return node degree statistics."""
        adj = self.graph["adjacency_matrix"]
        degrees = [
            {
                "district": self.graph["nodes"][i]["id"],
                "degree": sum(1 for w in row if w > 0),
            }
            for i, row in enumerate(adj)
        ]
        return sorted(degrees, key=lambda x: -x["degree"])

    def identify_hubs(self, top_k: int = 5) -> List[dict]:
        """Return the top-k highest-degree districts (network hubs)."""
        return self.degree_distribution()[:top_k]

    def clustering_coefficient(self) -> Dict[str, float]:
        """Compute local clustering coefficient for each node."""
        adj = self.graph["adjacency_matrix"]
        n   = len(adj)
        coeffs = {}

        for i, node in enumerate(self.graph["nodes"]):
            neighbors = [j for j, w in enumerate(adj[i]) if w > 0]
            k = len(neighbors)
            if k < 2:
                coeffs[node["id"]] = 0.0
                continue
            links = sum(
                1 for a in neighbors for b in neighbors
                if a != b and adj[a][b] > 0
            )
            coeffs[node["id"]] = round(links / (k * (k - 1)), 4)

        return coeffs

    def network_summary(self) -> dict:
        """Return a summary of network statistics."""
        degrees = [d["degree"] for d in self.degree_distribution()]
        return {
            "n_nodes": self.graph["n_nodes"],
            "n_edges": self.graph["n_edges"],
            "avg_degree": round(safe_mean(degrees), 2),
            "max_degree": max(degrees) if degrees else 0,
            "density": round(
                self.graph["n_edges"] /
                max(1, self.graph["n_nodes"] * (self.graph["n_nodes"] - 1) / 2),
                4,
            ),
            "top_hubs": self.identify_hubs(3),
        }


# ═══════════════════════════════════════════════════════════════════════════
# Module-level singletons
# ═══════════════════════════════════════════════════════════════════════════

_builder = DistrictGraphBuilder(distance_threshold_km=300.0)
_graph   = _builder.build()
_gnn     = PolicyNetworkGNN()


def get_graph_builder() -> DistrictGraphBuilder: return _builder
def get_district_graph() -> dict:                 return _graph
def get_gnn()           -> PolicyNetworkGNN:     return _gnn
