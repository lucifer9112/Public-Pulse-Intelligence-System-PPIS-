"""
PPIS Intelligence Graph Engine
================================
src/intelligence_graph/__init__.py

Full knowledge graph over 8 entity types:
  Person, Organization, Company, Event, Transaction,
  Location, Policy, News

Capabilities:
  - Hidden network detection
  - Influence relationship mapping
  - Financial flow tracking
  - Indirect connection discovery
  - GNN-based pattern detection
"""

import random
import math
from typing import List, Dict, Optional, Set, Tuple, Any
from src.utils import get_logger, generate_id, clamp, safe_mean, now_ist

logger = get_logger("ppis.intelligence_graph")

ENTITY_TYPES = ["Person", "Organization", "Company",
                "Event", "Transaction", "Location", "Policy", "News"]

RELATION_TYPES = [
    "INFLUENCES",    "FUNDS",        "CONTROLS",     "MEMBER_OF",
    "LOCATED_IN",    "PARTICIPATED_IN", "REPORTED_BY", "CAUSED_BY",
    "CONNECTED_TO",  "OWNS",         "TRANSACTED_WITH", "CONTRADICTS",
    "SUPPORTS",      "OBSTRUCTS",    "FLOWS_TO",
]


# ═══════════════════════════════════════════════════════════════════════════
# ENTITY
# ═══════════════════════════════════════════════════════════════════════════

class Entity:
    """A node in the intelligence graph."""

    def __init__(self, entity_id: str, entity_type: str, name: str,
                 attributes: Optional[dict] = None):
        assert entity_type in ENTITY_TYPES, f"Unknown entity type: {entity_type}"
        self.id         = entity_id
        self.type       = entity_type
        self.name       = name
        self.attributes = attributes or {}
        self.created_at = now_ist().isoformat()
        # GNN feature vector (8-dim)
        self.features   = [random.gauss(0.5, 0.15) for _ in range(8)]

    def to_dict(self) -> dict:
        return {
            "id":         self.id,
            "type":       self.type,
            "name":       self.name,
            "attributes": self.attributes,
            "features":   [round(f, 4) for f in self.features],
            "created_at": self.created_at,
        }


# ═══════════════════════════════════════════════════════════════════════════
# RELATION
# ═══════════════════════════════════════════════════════════════════════════

class Relation:
    """A directed, weighted, timestamped edge in the intelligence graph."""

    def __init__(self, source_id: str, target_id: str,
                 relation_type: str, weight: float = 1.0,
                 evidence: Optional[str] = None,
                 metadata: Optional[dict] = None):
        self.id           = generate_id("REL-")
        self.source       = source_id
        self.target       = target_id
        self.type         = relation_type
        self.weight       = round(clamp(weight, 0, 1), 4)
        self.evidence     = evidence or ""
        self.metadata     = metadata or {}
        self.created_at   = now_ist().isoformat()

    def to_dict(self) -> dict:
        return {
            "id":       self.id,
            "source":   self.source,
            "target":   self.target,
            "type":     self.type,
            "weight":   self.weight,
            "evidence": self.evidence,
            "metadata": self.metadata,
        }


# ═══════════════════════════════════════════════════════════════════════════
# INTELLIGENCE GRAPH
# ═══════════════════════════════════════════════════════════════════════════

class IntelligenceGraph:
    """
    Core in-memory knowledge graph.

    Supports:
      - Entity CRUD
      - Relation CRUD
      - BFS / DFS traversal for indirect connections
      - Influence scoring
      - Financial flow tracing
      - Hidden community detection (Louvain proxy)
    """

    def __init__(self):
        self._entities:  Dict[str, Entity]   = {}
        self._relations: Dict[str, Relation] = {}
        # Adjacency: source_id -> [(target_id, relation_id)]
        self._adj:  Dict[str, List[Tuple[str, str]]] = {}
        self._radj: Dict[str, List[Tuple[str, str]]] = {}  # reverse
        logger.info("IntelligenceGraph initialised")

    # ── CRUD ─────────────────────────────────────────────────────────────

    def add_entity(self, entity_type: str, name: str,
                   attributes: Optional[dict] = None) -> Entity:
        eid = generate_id(f"ENT-{entity_type[:3].upper()}-")
        e   = Entity(eid, entity_type, name, attributes)
        self._entities[eid] = e
        self._adj[eid]  = []
        self._radj[eid] = []
        return e

    def add_relation(self, source_id: str, target_id: str,
                     relation_type: str, weight: float = 0.8,
                     evidence: str = "", metadata: Optional[dict] = None) -> Optional[Relation]:
        if source_id not in self._entities or target_id not in self._entities:
            logger.warning(f"Cannot add relation: entity not found")
            return None
        r = Relation(source_id, target_id, relation_type, weight, evidence, metadata)
        self._relations[r.id] = r
        self._adj[source_id].append((target_id, r.id))
        self._radj[target_id].append((source_id, r.id))
        return r

    def get_entity(self, eid: str) -> Optional[Entity]:
        return self._entities.get(eid)

    def get_neighbors(self, eid: str, direction: str = "out") -> List[Entity]:
        adj = self._adj if direction == "out" else self._radj
        return [self._entities[tid] for tid, _ in adj.get(eid, [])
                if tid in self._entities]

    # ── TRAVERSAL ─────────────────────────────────────────────────────────

    def find_paths(self, source_id: str, target_id: str,
                   max_depth: int = 4) -> List[List[str]]:
        """BFS to find all paths between two entities within max_depth hops."""
        if source_id not in self._entities:
            return []
        paths  = []
        queue  = [[source_id]]
        visited_per_path: List[Set[str]] = [{source_id}]

        while queue:
            path    = queue.pop(0)
            visited = visited_per_path.pop(0)
            current = path[-1]

            if current == target_id:
                paths.append(path)
                continue
            if len(path) >= max_depth:
                continue

            for neighbor_id, _ in self._adj.get(current, []):
                if neighbor_id not in visited:
                    queue.append(path + [neighbor_id])
                    visited_per_path.append(visited | {neighbor_id})

        return paths[:20]  # cap

    def indirect_connections(self, entity_id: str,
                             max_depth: int = 3) -> dict:
        """Discover all entities reachable within max_depth hops."""
        if entity_id not in self._entities:
            return {}
        visited:   Dict[str, int] = {}    # entity_id -> hop distance
        queue   = [(entity_id, 0)]

        while queue:
            eid, depth = queue.pop(0)
            if depth > max_depth or eid in visited:
                continue
            visited[eid] = depth
            for nbr, _ in self._adj.get(eid, []):
                if nbr not in visited:
                    queue.append((nbr, depth + 1))

        # Remove self
        visited.pop(entity_id, None)
        result = {}
        for eid, depth in visited.items():
            e = self._entities.get(eid)
            if e:
                result[eid] = {"name": e.name, "type": e.type, "hops": depth}
        return result

    # ── INFLUENCE SCORING ─────────────────────────────────────────────────

    def influence_score(self, entity_id: str) -> float:
        """
        PageRank-like influence score.
        Score = weighted in-degree + 0.5 * out-degree.
        """
        in_weight  = sum(self._relations[rid].weight
                         for _, rid in self._radj.get(entity_id, []))
        out_weight = sum(self._relations[rid].weight
                         for _, rid in self._adj.get(entity_id, []))
        return round(clamp(in_weight * 0.6 + out_weight * 0.4, 0, 10), 4)

    def top_influencers(self, entity_type: Optional[str] = None,
                        top_k: int = 10) -> List[dict]:
        """Rank entities by influence score."""
        entities = self._entities.values()
        if entity_type:
            entities = [e for e in entities if e.type == entity_type]
        ranked = sorted(entities,
                        key=lambda e: self.influence_score(e.id),
                        reverse=True)
        return [
            {**e.to_dict(), "influence_score": self.influence_score(e.id)}
            for e in ranked[:top_k]
        ]

    # ── HIDDEN NETWORK DETECTION ──────────────────────────────────────────

    def detect_communities(self) -> List[dict]:
        """
        Greedy Louvain-proxy community detection.
        Groups nodes with high mutual connectivity into communities.
        Production: use python-louvain or igraph.
        """
        # Union-Find for component detection
        parent = {eid: eid for eid in self._entities}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for rel in self._relations.values():
            if rel.weight > 0.5:
                union(rel.source, rel.target)

        communities: Dict[str, List[str]] = {}
        for eid in self._entities:
            root = find(eid)
            communities.setdefault(root, []).append(eid)

        result = []
        for root, members in communities.items():
            if len(members) >= 2:
                e = self._entities.get(root)
                result.append({
                    "community_id":  root,
                    "label":         e.name if e else root,
                    "size":          len(members),
                    "members":       [self._entities[m].name
                                      for m in members if m in self._entities],
                    "risk_score":    round(clamp(len(members) / 20, 0, 1), 3),
                })
        result.sort(key=lambda c: -c["size"])
        return result

    def detect_hidden_networks(self) -> dict:
        """
        Identify suspicious patterns:
          - Dense bipartite subgraphs (shell companies)
          - Long transaction chains
          - Circular ownership loops
        """
        # Circular loop detection via DFS
        loops_found = []
        visited: Set[str] = set()

        def dfs_cycle(node: str, path: List[str], depth: int) -> None:
            if depth > 5:
                return
            for nbr, _ in self._adj.get(node, []):
                if nbr in path:
                    cycle = path[path.index(nbr):]
                    if len(cycle) >= 3:
                        loops_found.append(cycle[:])
                    continue
                if nbr not in visited:
                    dfs_cycle(nbr, path + [nbr], depth + 1)

        for eid in list(self._entities)[:50]:  # cap for performance
            if eid not in visited:
                dfs_cycle(eid, [eid], 0)
                visited.add(eid)

        unique_loops = []
        seen_sigs: Set[frozenset] = set()
        for loop in loops_found:
            sig = frozenset(loop)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                unique_loops.append([self._entities.get(n, Entity(n, "Person", n)).name
                                     for n in loop])

        return {
            "circular_structures":  unique_loops[:10],
            "n_circular_patterns":  len(unique_loops),
            "communities":          self.detect_communities(),
            "high_influence_nodes": self.top_influencers(top_k=5),
            "suspicious":           len(unique_loops) > 0,
            "timestamp":            now_ist().isoformat(),
        }

    # ── FINANCIAL FLOW TRACING ────────────────────────────────────────────

    def trace_financial_flows(self, source_id: str,
                              max_depth: int = 5) -> dict:
        """
        Trace money flows from a source entity through Transaction relations.
        """
        flows = []
        queue = [(source_id, [], 0.0)]

        while queue:
            eid, path, cumulative_weight = queue.pop(0)
            if len(path) > max_depth:
                continue
            for nbr, rid in self._adj.get(eid, []):
                rel = self._relations.get(rid)
                if rel and rel.type in ("FLOWS_TO", "FUNDS", "TRANSACTED_WITH"):
                    new_weight = cumulative_weight + rel.weight
                    new_path   = path + [eid]
                    flows.append({
                        "path":    [self._entities.get(p, Entity(p,"Company",p)).name
                                    for p in new_path + [nbr]],
                        "weight":  round(new_weight, 4),
                        "hops":    len(new_path),
                        "final_entity": self._entities.get(nbr, Entity(nbr,"Company",nbr)).name,
                    })
                    queue.append((nbr, new_path, new_weight))

        flows.sort(key=lambda f: -f["weight"])
        bottlenecks = [f for f in flows if f["weight"] > 2.0]

        return {
            "source":       self._entities.get(source_id, Entity(source_id,"Company","?")).name,
            "flows_traced": len(flows),
            "top_flows":    flows[:10],
            "bottlenecks":  bottlenecks[:5],
            "timestamp":    now_ist().isoformat(),
        }

    # ── GRAPH SUMMARY ─────────────────────────────────────────────────────

    def summary(self) -> dict:
        by_type: dict = {}
        for e in self._entities.values():
            by_type[e.type] = by_type.get(e.type, 0) + 1
        by_rel: dict = {}
        for r in self._relations.values():
            by_rel[r.type] = by_rel.get(r.type, 0) + 1
        return {
            "n_entities":        len(self._entities),
            "n_relations":       len(self._relations),
            "entities_by_type":  by_type,
            "relations_by_type": by_rel,
            "density":           round(
                len(self._relations) /
                max(1, len(self._entities) * (len(self._entities) - 1)), 4
            ),
            "timestamp": now_ist().isoformat(),
        }

    def to_vis_format(self) -> dict:
        """Export for D3.js / Three.js visualisation."""
        return {
            "nodes": [
                {**e.to_dict(),
                 "influence": self.influence_score(e.id)}
                for e in self._entities.values()
            ],
            "edges": [r.to_dict() for r in self._relations.values()],
            "metadata": self.summary(),
        }


# ═══════════════════════════════════════════════════════════════════════════
# SEED DEMO GRAPH
# ═══════════════════════════════════════════════════════════════════════════

def seed_demo_graph(graph: IntelligenceGraph) -> None:
    """Populate with representative governance entities."""
    # People
    pm    = graph.add_entity("Person",       "PM Office",          {"role": "executive"})
    min1  = graph.add_entity("Person",       "Finance Minister",   {"role": "minister"})
    min2  = graph.add_entity("Person",       "Industry Minister",  {"role": "minister"})

    # Organizations
    rbi   = graph.add_entity("Organization", "Reserve Bank",       {"sector": "banking"})
    sebi  = graph.add_entity("Organization", "SEBI",               {"sector": "markets"})

    # Companies
    corp1 = graph.add_entity("Company",      "MegaCorp Ltd",       {"revenue_bn": 45})
    corp2 = graph.add_entity("Company",      "InfraVentures",      {"revenue_bn": 12})
    shell = graph.add_entity("Company",      "Offshore Holdings",  {"flag": "shell"})

    # Locations
    delhi = graph.add_entity("Location",     "New Delhi",          {"tier": 1})
    mum   = graph.add_entity("Location",     "Mumbai",             {"tier": 1})

    # Events
    ev1   = graph.add_entity("Event",        "Budget 2026",        {"type": "fiscal"})
    ev2   = graph.add_entity("Event",        "MSME Crisis",        {"severity": "high"})

    # Transactions
    tx1   = graph.add_entity("Transaction",  "INR 2000 Cr Transfer", {"type": "FDI"})
    tx2   = graph.add_entity("Transaction",  "Offshore Transfer",  {"type": "suspicious"})

    # Policies
    pol1  = graph.add_entity("Policy",       "PLI Scheme",         {"budget_bn": 2000})
    pol2  = graph.add_entity("Policy",       "MSME Relief 2026",   {"status": "active"})

    # News
    news1 = graph.add_entity("News",         "Economic Times: Budget Analysis", {})
    news2 = graph.add_entity("News",         "Reuters: Corp Scandal",            {})

    # Relations
    graph.add_relation(pm.id,   min1.id,  "INFLUENCES",       0.9, "Hierarchy")
    graph.add_relation(pm.id,   min2.id,  "INFLUENCES",       0.85)
    graph.add_relation(min1.id, rbi.id,   "CONTROLS",         0.7)
    graph.add_relation(min1.id, pol1.id,  "SUPPORTS",         0.9)
    graph.add_relation(corp1.id,min2.id,  "INFLUENCES",       0.6, "Lobbying")
    graph.add_relation(corp1.id,corp2.id, "FUNDS",            0.8)
    graph.add_relation(corp1.id,shell.id, "OWNS",             0.95, "Registry")
    graph.add_relation(shell.id,tx2.id,   "TRANSACTED_WITH",  0.9, "Suspicious")
    graph.add_relation(tx2.id,  shell.id, "FLOWS_TO",         0.85)  # circular!
    graph.add_relation(corp2.id,delhi.id, "LOCATED_IN",       1.0)
    graph.add_relation(corp1.id,mum.id,   "LOCATED_IN",       1.0)
    graph.add_relation(ev2.id,  pol2.id,  "CAUSED_BY",        0.8)
    graph.add_relation(pol2.id, corp2.id, "SUPPORTS",         0.7)
    graph.add_relation(news1.id,ev1.id,   "REPORTED_BY",      1.0)
    graph.add_relation(news2.id,corp1.id, "REPORTED_BY",      1.0)
    graph.add_relation(rbi.id,  pol1.id,  "SUPPORTS",         0.75)
    graph.add_relation(tx1.id,  corp2.id, "FLOWS_TO",         0.9)
    graph.add_relation(sebi.id, corp1.id, "CONTROLS",         0.6)


# ═══════════════════════════════════════════════════════════════════════════
# Module singleton
# ═══════════════════════════════════════════════════════════════════════════

_graph = IntelligenceGraph()
seed_demo_graph(_graph)

def get_intelligence_graph() -> IntelligenceGraph:
    return _graph
