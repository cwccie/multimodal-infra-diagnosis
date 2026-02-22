"""Diagnosis pipeline: Detect -> Correlate -> Diagnose -> Recommend."""

from __future__ import annotations

from .fusion import fuse
from .logs import compute_log_features, match_error_patterns
from .metrics import compute_metric_features, compute_zscore_anomalies
from .topology import (
    build_graph,
    compute_blast_radius,
    compute_topology_features,
    detect_topology_anomalies,
)
from .types import (
    AnomalySignal,
    Diagnosis,
    FusionStrategy,
    IncidentScenario,
)

REMEDIATION_MAP: dict[str, list[str]] = {
    "connection_refused": [
        "Check service health and restart if necessary",
        "Verify network connectivity between services",
        "Check firewall rules and security groups",
    ],
    "timeout": [
        "Investigate upstream dependency health",
        "Consider increasing timeout thresholds",
        "Check for resource contention on the target service",
    ],
    "oom": [
        "Investigate memory leak with heap profiling",
        "Increase memory limits or add horizontal scaling",
        "Review recent deployments for memory regression",
    ],
    "disk_full": [
        "Expand disk volume or add storage",
        "Purge old logs and temporary files",
        "Enable disk usage alerts at 80% threshold",
    ],
    "cpu_saturation": [
        "Scale horizontally or vertically",
        "Profile hot code paths for optimization",
        "Check for runaway queries or processes",
    ],
    "cert_error": [
        "Renew the expired certificate immediately",
        "Implement automated certificate rotation",
        "Check certificate chain validity",
    ],
    "dns_failure": [
        "Check DNS server health and configuration",
        "Verify service discovery registration",
        "Consider adding DNS caching or fallback resolvers",
    ],
    "circuit_breaker": [
        "Investigate the downstream service causing circuit opens",
        "Tune circuit breaker thresholds",
        "Add fallback or degraded-mode behavior",
    ],
    "rate_limit": [
        "Implement request queuing with backoff",
        "Negotiate higher rate limits with the provider",
        "Add caching to reduce upstream call volume",
    ],
    "deadlock": [
        "Review transaction isolation levels",
        "Add lock ordering constraints",
        "Implement retry logic with exponential backoff",
    ],
    "panic": [
        "Review crash dumps and stack traces",
        "Roll back recent deployments",
        "Add input validation and error boundaries",
    ],
    "segfault": [
        "Analyze core dumps for root cause",
        "Check for unsafe memory operations",
        "Update runtime and dependencies",
    ],
}


def _get_recommendations(evidence: list[AnomalySignal]) -> list[str]:
    """Extract recommendations based on detected patterns in evidence."""
    recommendations: list[str] = []
    seen_patterns: set[str] = set()

    for signal in evidence:
        pattern = signal.evidence.get("pattern", "")
        if pattern and pattern not in seen_patterns:
            seen_patterns.add(pattern)
            recs = REMEDIATION_MAP.get(pattern, [])
            recommendations.extend(recs)

    if not recommendations:
        recommendations = [
            "Investigate root cause service logs for detailed error context",
            "Check recent deployment history for changes",
            "Review resource utilization trends for capacity planning",
        ]

    return recommendations


def run_single_modality_metrics(
    scenario: IncidentScenario,
) -> list[AnomalySignal]:
    """Run metrics-only anomaly detection.

    Args:
        scenario: The incident scenario to analyze.

    Returns:
        List of anomaly signals from metrics only.
    """
    return compute_zscore_anomalies(scenario.metrics)


def run_single_modality_logs(
    scenario: IncidentScenario,
) -> list[AnomalySignal]:
    """Run log-only pattern matching.

    Args:
        scenario: The incident scenario to analyze.

    Returns:
        List of anomaly signals from logs only.
    """
    return match_error_patterns(scenario.logs)


def run_single_modality_topology(
    scenario: IncidentScenario,
    anomalous_services: list[str],
) -> list[AnomalySignal]:
    """Run topology-only impact analysis.

    Args:
        scenario: The incident scenario to analyze.
        anomalous_services: Services flagged by other modalities.

    Returns:
        List of topology anomaly signals.
    """
    return detect_topology_anomalies(scenario.topology_edges, anomalous_services)


def diagnose(
    scenario: IncidentScenario,
    strategy: FusionStrategy = FusionStrategy.ATTENTION,
) -> Diagnosis:
    """Run the full diagnosis pipeline on a scenario.

    Pipeline stages:
    1. Detect: Run single-modality detectors on metrics, logs, and topology.
    2. Correlate: Fuse signals using the specified strategy.
    3. Diagnose: Identify root cause as highest-scoring service.
    4. Recommend: Generate remediation suggestions.

    Args:
        scenario: The incident scenario to diagnose.
        strategy: Fusion strategy to use for combining signals.

    Returns:
        A Diagnosis object with root cause, affected services, and recommendations.
    """
    # Stage 1: Detect
    metric_anomalies = compute_zscore_anomalies(scenario.metrics)
    log_anomalies = match_error_patterns(scenario.logs)

    # Collect anomalous services from metrics and logs for topology analysis
    anomalous_services = list(set(
        [a.service for a in metric_anomalies]
        + [a.service for a in log_anomalies]
    ))
    topo_anomalies = detect_topology_anomalies(
        scenario.topology_edges, anomalous_services
    )

    # Compute features for early fusion
    metric_features = compute_metric_features(scenario.metrics, scenario.services)
    log_features = compute_log_features(scenario.logs, scenario.services)
    topo_features = compute_topology_features(scenario.topology_edges, scenario.services)

    # Stage 2: Correlate via fusion
    fused_scores = fuse(
        strategy=strategy,
        metric_anomalies=metric_anomalies,
        log_anomalies=log_anomalies,
        topo_anomalies=topo_anomalies,
        services=scenario.services,
        metric_features=metric_features,
        log_features=log_features,
        topo_features=topo_features,
    )

    # Stage 3: Diagnose -- root cause is highest-scoring service
    if not fused_scores:
        return Diagnosis(
            root_cause_service="unknown",
            root_cause_description="No anomalies detected",
            confidence=0.0,
            affected_services=[],
            evidence=[],
            recommendations=["No anomalies found; verify monitoring coverage"],
        )

    ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    root_cause_service = ranked[0][0]
    root_cause_score = ranked[0][1]

    # Confidence: normalized score relative to max possible
    max_possible = max(fused_scores.values()) if fused_scores else 1.0
    confidence = min(root_cause_score / max(max_possible, 1e-10), 1.0)

    # Affected services via topology blast radius
    graph = build_graph(scenario.topology_edges)
    affected = compute_blast_radius(graph, root_cause_service)

    # Gather evidence for root cause
    all_anomalies = metric_anomalies + log_anomalies + topo_anomalies
    evidence = [a for a in all_anomalies if a.service == root_cause_service]

    # Build description from evidence
    descriptions = [a.description for a in evidence[:3]]
    root_description = "; ".join(descriptions) if descriptions else f"Anomaly detected on {root_cause_service}"

    # Stage 4: Recommend
    recommendations = _get_recommendations(evidence)

    return Diagnosis(
        root_cause_service=root_cause_service,
        root_cause_description=root_description,
        confidence=confidence,
        affected_services=affected,
        evidence=evidence,
        recommendations=recommendations,
    )
