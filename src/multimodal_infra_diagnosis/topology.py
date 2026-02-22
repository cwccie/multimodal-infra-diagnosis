"""Topology-only impact analysis using graph traversal."""

from __future__ import annotations

import networkx as nx

from .types import AnomalySignal, Modality, TopologyEdge


def build_graph(edges: list[TopologyEdge]) -> nx.DiGraph:
    """Build a directed graph from topology edges.

    Args:
        edges: List of topology edges representing service dependencies.

    Returns:
        A NetworkX directed graph.
    """
    graph = nx.DiGraph()
    for edge in edges:
        graph.add_edge(
            edge.source,
            edge.target,
            weight=edge.weight,
            edge_type=edge.edge_type,
        )
    return graph


def compute_blast_radius(
    graph: nx.DiGraph,
    failed_service: str,
) -> list[str]:
    """Compute the blast radius of a service failure.

    Uses BFS on the reversed graph to find all services that transitively
    depend on the failed service (i.e., downstream consumers).

    Args:
        graph: The service dependency graph.
        failed_service: The name of the failed service.

    Returns:
        Sorted list of affected service names (excluding the failed service).
    """
    if failed_service not in graph:
        return []

    # Reverse graph: if A depends_on B, then B's failure affects A
    reversed_graph = graph.reverse()
    if failed_service not in reversed_graph:
        return []

    reachable = nx.descendants(reversed_graph, failed_service)
    return sorted(reachable - {failed_service})


def compute_centrality_scores(graph: nx.DiGraph) -> dict[str, float]:
    """Compute betweenness centrality for all nodes.

    Higher centrality means the service is on more dependency paths,
    making it a more critical point of failure.

    Args:
        graph: The service dependency graph.

    Returns:
        Dictionary mapping service names to centrality scores.
    """
    if len(graph) == 0:
        return {}
    return nx.betweenness_centrality(graph, weight="weight")


def compute_pagerank(graph: nx.DiGraph) -> dict[str, float]:
    """Compute PageRank for the service topology.

    Services with higher PageRank are depended upon by more services
    (or by more important services), indicating criticality.

    Args:
        graph: The service dependency graph.

    Returns:
        Dictionary mapping service names to PageRank scores.
    """
    if len(graph) == 0:
        return {}
    return nx.pagerank(graph, weight="weight")


def detect_topology_anomalies(
    edges: list[TopologyEdge],
    anomalous_services: list[str],
) -> list[AnomalySignal]:
    """Analyze topology to identify impact of anomalous services.

    For each service already flagged as anomalous by other modalities,
    computes the blast radius and criticality score. Services with
    large blast radii or high centrality produce higher anomaly scores.

    Args:
        edges: List of topology edges.
        anomalous_services: Services already flagged by other modalities.

    Returns:
        List of topology-derived anomaly signals.
    """
    graph = build_graph(edges)
    centrality = compute_centrality_scores(graph)
    anomalies: list[AnomalySignal] = []

    for service in anomalous_services:
        blast = compute_blast_radius(graph, service)
        cent_score = centrality.get(service, 0.0)
        total_nodes = max(len(graph.nodes), 1)
        blast_ratio = len(blast) / total_nodes

        score = 0.5 * blast_ratio + 0.5 * cent_score
        if score > 0.01 or blast:
            anomalies.append(
                AnomalySignal(
                    modality=Modality.TOPOLOGY,
                    service=service,
                    timestamp=0.0,
                    score=score,
                    description=(
                        f"Topology impact for {service}: "
                        f"blast_radius={len(blast)} services, "
                        f"centrality={cent_score:.3f}"
                    ),
                    evidence={
                        "blast_radius": blast,
                        "blast_count": len(blast),
                        "centrality": cent_score,
                        "blast_ratio": blast_ratio,
                    },
                )
            )

    return anomalies


def compute_topology_features(
    edges: list[TopologyEdge],
    services: list[str],
) -> dict[str, dict[str, float]]:
    """Compute topology-based features per service.

    Extracts in-degree, out-degree, centrality, PageRank, and
    blast radius size for each service.

    Args:
        edges: List of topology edges.
        services: List of service names.

    Returns:
        Dictionary mapping service names to feature dictionaries.
    """
    graph = build_graph(edges)
    centrality = compute_centrality_scores(graph)
    pagerank = compute_pagerank(graph)

    features: dict[str, dict[str, float]] = {}
    for service in services:
        blast = compute_blast_radius(graph, service)
        features[service] = {
            "topo_in_degree": float(graph.in_degree(service)) if service in graph else 0.0,
            "topo_out_degree": float(graph.out_degree(service)) if service in graph else 0.0,
            "topo_centrality": centrality.get(service, 0.0),
            "topo_pagerank": pagerank.get(service, 0.0),
            "topo_blast_radius": float(len(blast)),
        }

    return features
