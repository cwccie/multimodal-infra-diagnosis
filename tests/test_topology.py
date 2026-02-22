"""Tests for topology analysis."""

from multimodal_infra_diagnosis.topology import (
    build_graph,
    compute_blast_radius,
    compute_centrality_scores,
    compute_pagerank,
    compute_topology_features,
    detect_topology_anomalies,
)
from multimodal_infra_diagnosis.types import Modality, TopologyEdge


def _simple_edges() -> list[TopologyEdge]:
    """Create a simple A -> B -> C dependency chain."""
    return [
        TopologyEdge(source="A", target="B"),
        TopologyEdge(source="B", target="C"),
    ]


def test_build_graph() -> None:
    """Graph should contain all nodes and edges."""
    graph = build_graph(_simple_edges())
    assert len(graph.nodes) == 3
    assert len(graph.edges) == 2
    assert graph.has_edge("A", "B")


def test_blast_radius_leaf() -> None:
    """Leaf node failure should have empty blast radius."""
    graph = build_graph(_simple_edges())
    # A depends on B, B depends on C. If C fails, B is affected, then A.
    blast = compute_blast_radius(graph, "A")
    # A is the top-level consumer; nothing depends on A
    assert blast == []


def test_blast_radius_root() -> None:
    """Root dependency failure should propagate to all dependents."""
    graph = build_graph(_simple_edges())
    # C is the root dependency. B depends on C, A depends on B.
    blast = compute_blast_radius(graph, "C")
    assert "B" in blast
    assert "A" in blast


def test_blast_radius_missing_node() -> None:
    """Non-existent node should return empty blast radius."""
    graph = build_graph(_simple_edges())
    assert compute_blast_radius(graph, "missing") == []


def test_centrality_scores() -> None:
    """Centrality should be computed for all nodes."""
    graph = build_graph(_simple_edges())
    scores = compute_centrality_scores(graph)
    assert "A" in scores
    assert "B" in scores
    assert "C" in scores


def test_pagerank() -> None:
    """PageRank should produce scores summing to ~1.0."""
    graph = build_graph(_simple_edges())
    pr = compute_pagerank(graph)
    assert len(pr) == 3
    total = sum(pr.values())
    assert abs(total - 1.0) < 0.01


def test_detect_topology_anomalies() -> None:
    """Should produce anomaly signals for services with blast radius."""
    edges = _simple_edges()
    anomalies = detect_topology_anomalies(edges, ["C"])
    assert len(anomalies) > 0
    assert all(a.modality == Modality.TOPOLOGY for a in anomalies)
    assert anomalies[0].service == "C"
    assert anomalies[0].evidence["blast_count"] == 2


def test_compute_topology_features() -> None:
    """Topology features should include degree and centrality."""
    features = compute_topology_features(_simple_edges(), ["A", "B", "C"])
    assert "topo_in_degree" in features["A"]
    assert "topo_pagerank" in features["B"]
    assert features["C"]["topo_blast_radius"] == 2.0
