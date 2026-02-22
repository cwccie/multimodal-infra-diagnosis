"""Evaluation framework for comparing single vs multi-modal diagnosis."""

from __future__ import annotations

from dataclasses import dataclass

from .pipeline import diagnose, run_single_modality_logs, run_single_modality_metrics
from .topology import build_graph, compute_blast_radius
from .types import FusionStrategy, IncidentScenario


@dataclass
class EvaluationResult:
    """Result of evaluating diagnosis accuracy on a scenario."""

    scenario_name: str
    strategy: str
    root_cause_correct: bool
    predicted_root_cause: str
    actual_root_cause: str
    affected_precision: float
    affected_recall: float
    affected_f1: float
    confidence: float
    evidence_count: int
    recommendation_count: int


def _compute_precision_recall_f1(
    predicted: set[str],
    actual: set[str],
) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 for set membership."""
    if not predicted and not actual:
        return 1.0, 1.0, 1.0
    if not predicted:
        return 0.0, 0.0, 0.0
    if not actual:
        return 0.0, 0.0, 0.0

    tp = len(predicted & actual)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(actual) if actual else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_single_modality_metrics(
    scenario: IncidentScenario,
) -> EvaluationResult:
    """Evaluate metrics-only diagnosis.

    Uses the service with the most metric anomalies as the predicted root cause.

    Args:
        scenario: The incident scenario to evaluate.

    Returns:
        Evaluation result for metrics-only approach.
    """
    anomalies = run_single_modality_metrics(scenario)

    # Predict root cause as service with highest anomaly score
    service_scores: dict[str, float] = {}
    for a in anomalies:
        service_scores[a.service] = service_scores.get(a.service, 0.0) + a.score

    if service_scores:
        predicted_root = max(service_scores, key=service_scores.get)  # type: ignore[arg-type]
    else:
        predicted_root = "unknown"

    # Predicted affected: services with any anomaly
    predicted_affected = set(service_scores.keys()) - {predicted_root}
    actual_affected = set(scenario.ground_truth_affected)

    precision, recall, f1 = _compute_precision_recall_f1(predicted_affected, actual_affected)

    return EvaluationResult(
        scenario_name=scenario.name,
        strategy="metrics_only",
        root_cause_correct=(predicted_root == scenario.ground_truth_root_cause),
        predicted_root_cause=predicted_root,
        actual_root_cause=scenario.ground_truth_root_cause,
        affected_precision=precision,
        affected_recall=recall,
        affected_f1=f1,
        confidence=max(service_scores.values()) if service_scores else 0.0,
        evidence_count=len(anomalies),
        recommendation_count=0,
    )


def evaluate_single_modality_logs(
    scenario: IncidentScenario,
) -> EvaluationResult:
    """Evaluate log-only diagnosis.

    Uses the service with the most log pattern matches as the predicted root cause.

    Args:
        scenario: The incident scenario to evaluate.

    Returns:
        Evaluation result for logs-only approach.
    """
    anomalies = run_single_modality_logs(scenario)

    service_scores: dict[str, float] = {}
    for a in anomalies:
        service_scores[a.service] = service_scores.get(a.service, 0.0) + a.score

    if service_scores:
        predicted_root = max(service_scores, key=service_scores.get)  # type: ignore[arg-type]
    else:
        predicted_root = "unknown"

    predicted_affected = set(service_scores.keys()) - {predicted_root}
    actual_affected = set(scenario.ground_truth_affected)

    precision, recall, f1 = _compute_precision_recall_f1(predicted_affected, actual_affected)

    return EvaluationResult(
        scenario_name=scenario.name,
        strategy="logs_only",
        root_cause_correct=(predicted_root == scenario.ground_truth_root_cause),
        predicted_root_cause=predicted_root,
        actual_root_cause=scenario.ground_truth_root_cause,
        affected_precision=precision,
        affected_recall=recall,
        affected_f1=f1,
        confidence=max(service_scores.values()) if service_scores else 0.0,
        evidence_count=len(anomalies),
        recommendation_count=0,
    )


def evaluate_single_modality_topology(
    scenario: IncidentScenario,
) -> EvaluationResult:
    """Evaluate topology-only diagnosis.

    Uses centrality to predict root cause (most central service as most likely).

    Args:
        scenario: The incident scenario to evaluate.

    Returns:
        Evaluation result for topology-only approach.
    """
    graph = build_graph(scenario.topology_edges)

    import networkx as nx
    centrality = nx.betweenness_centrality(graph, weight="weight")

    if centrality:
        predicted_root = max(centrality, key=centrality.get)  # type: ignore[arg-type]
    else:
        predicted_root = "unknown"

    predicted_affected = set(compute_blast_radius(graph, predicted_root))
    actual_affected = set(scenario.ground_truth_affected)

    precision, recall, f1 = _compute_precision_recall_f1(predicted_affected, actual_affected)

    return EvaluationResult(
        scenario_name=scenario.name,
        strategy="topology_only",
        root_cause_correct=(predicted_root == scenario.ground_truth_root_cause),
        predicted_root_cause=predicted_root,
        actual_root_cause=scenario.ground_truth_root_cause,
        affected_precision=precision,
        affected_recall=recall,
        affected_f1=f1,
        confidence=max(centrality.values()) if centrality else 0.0,
        evidence_count=0,
        recommendation_count=0,
    )


def evaluate_multimodal(
    scenario: IncidentScenario,
    strategy: FusionStrategy = FusionStrategy.ATTENTION,
) -> EvaluationResult:
    """Evaluate multi-modal fused diagnosis.

    Args:
        scenario: The incident scenario to evaluate.
        strategy: Fusion strategy to use.

    Returns:
        Evaluation result for the multi-modal approach.
    """
    result = diagnose(scenario, strategy=strategy)

    predicted_affected = set(result.affected_services)
    actual_affected = set(scenario.ground_truth_affected)

    precision, recall, f1 = _compute_precision_recall_f1(predicted_affected, actual_affected)

    return EvaluationResult(
        scenario_name=scenario.name,
        strategy=strategy.value,
        root_cause_correct=(result.root_cause_service == scenario.ground_truth_root_cause),
        predicted_root_cause=result.root_cause_service,
        actual_root_cause=scenario.ground_truth_root_cause,
        affected_precision=precision,
        affected_recall=recall,
        affected_f1=f1,
        confidence=result.confidence,
        evidence_count=len(result.evidence),
        recommendation_count=len(result.recommendations),
    )


def run_full_evaluation(
    scenarios: list[IncidentScenario],
) -> list[EvaluationResult]:
    """Run all evaluation strategies across all scenarios.

    Tests each scenario with:
    - Metrics-only baseline
    - Logs-only baseline
    - Topology-only baseline
    - Multi-modal with early fusion
    - Multi-modal with late fusion
    - Multi-modal with attention fusion

    Args:
        scenarios: List of incident scenarios to evaluate.

    Returns:
        Complete list of evaluation results.
    """
    results: list[EvaluationResult] = []

    for scenario in scenarios:
        # Single-modality baselines
        results.append(evaluate_single_modality_metrics(scenario))
        results.append(evaluate_single_modality_logs(scenario))
        results.append(evaluate_single_modality_topology(scenario))

        # Multi-modal strategies
        for strategy in FusionStrategy:
            results.append(evaluate_multimodal(scenario, strategy))

    return results


def summarize_results(
    results: list[EvaluationResult],
) -> dict[str, dict[str, float]]:
    """Summarize evaluation results by strategy.

    Computes average accuracy, F1, confidence, and evidence count
    per strategy across all scenarios.

    Args:
        results: List of evaluation results.

    Returns:
        Dictionary mapping strategy names to summary metrics.
    """
    strategy_groups: dict[str, list[EvaluationResult]] = {}
    for r in results:
        if r.strategy not in strategy_groups:
            strategy_groups[r.strategy] = []
        strategy_groups[r.strategy].append(r)

    summary: dict[str, dict[str, float]] = {}
    for strategy, group in strategy_groups.items():
        n = len(group)
        accuracy = sum(1 for r in group if r.root_cause_correct) / n
        avg_f1 = sum(r.affected_f1 for r in group) / n
        avg_confidence = sum(r.confidence for r in group) / n
        avg_evidence = sum(r.evidence_count for r in group) / n
        avg_precision = sum(r.affected_precision for r in group) / n
        avg_recall = sum(r.affected_recall for r in group) / n

        summary[strategy] = {
            "accuracy": accuracy,
            "avg_f1": avg_f1,
            "avg_precision": avg_precision,
            "avg_recall": avg_recall,
            "avg_confidence": avg_confidence,
            "avg_evidence_count": avg_evidence,
            "num_scenarios": float(n),
        }

    return summary
