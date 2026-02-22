"""Fusion strategies for combining multi-modal signals."""

from __future__ import annotations

import numpy as np

from .types import AnomalySignal, FusionStrategy, Modality


def early_fusion(
    metric_features: dict[str, dict[str, float]],
    log_features: dict[str, dict[str, float]],
    topo_features: dict[str, dict[str, float]],
    services: list[str],
) -> dict[str, np.ndarray]:
    """Early fusion: concatenate feature vectors from all modalities.

    Combines per-service features from metrics, logs, and topology
    into a single concatenated vector per service. All values are
    min-max normalized across services.

    Args:
        metric_features: Per-service metric features.
        log_features: Per-service log features.
        topo_features: Per-service topology features.
        services: List of service names.

    Returns:
        Dictionary mapping service names to concatenated feature vectors.
    """
    all_keys: list[str] = []
    for feat_dict in [metric_features, log_features, topo_features]:
        for service_feats in feat_dict.values():
            for key in service_feats:
                if key not in all_keys:
                    all_keys.append(key)

    if not all_keys:
        return {s: np.zeros(1) for s in services}

    # Build raw matrix
    raw = np.zeros((len(services), len(all_keys)))
    for i, service in enumerate(services):
        for j, key in enumerate(all_keys):
            val = 0.0
            for feat_dict in [metric_features, log_features, topo_features]:
                if service in feat_dict and key in feat_dict[service]:
                    val = feat_dict[service][key]
                    break
            raw[i, j] = val

    # Min-max normalization per column
    for j in range(raw.shape[1]):
        col_min = raw[:, j].min()
        col_max = raw[:, j].max()
        col_range = col_max - col_min
        if col_range > 1e-10:
            raw[:, j] = (raw[:, j] - col_min) / col_range

    return {service: raw[i] for i, service in enumerate(services)}


def late_fusion(
    metric_anomalies: list[AnomalySignal],
    log_anomalies: list[AnomalySignal],
    topo_anomalies: list[AnomalySignal],
    services: list[str],
    weights: dict[Modality, float] | None = None,
) -> dict[str, float]:
    """Late fusion: weighted combination of per-modality anomaly scores.

    Each modality independently produces anomaly scores. This function
    combines them via a weighted average per service.

    Args:
        metric_anomalies: Anomaly signals from metrics.
        log_anomalies: Anomaly signals from logs.
        topo_anomalies: Anomaly signals from topology.
        services: List of service names.
        weights: Optional per-modality weights. Defaults to equal weighting.

    Returns:
        Dictionary mapping service names to fused anomaly scores.
    """
    if weights is None:
        weights = {
            Modality.METRICS: 1.0,
            Modality.LOGS: 1.0,
            Modality.TOPOLOGY: 1.0,
        }

    total_weight = sum(weights.values())
    if total_weight < 1e-10:
        return {s: 0.0 for s in services}

    # Aggregate max anomaly score per service per modality
    modality_scores: dict[str, dict[Modality, float]] = {
        s: {m: 0.0 for m in Modality} for s in services
    }

    for anomaly in metric_anomalies + log_anomalies + topo_anomalies:
        if anomaly.service in modality_scores:
            current = modality_scores[anomaly.service][anomaly.modality]
            modality_scores[anomaly.service][anomaly.modality] = max(current, anomaly.score)

    fused: dict[str, float] = {}
    for service in services:
        score = sum(
            weights[m] * modality_scores[service][m]
            for m in Modality
        ) / total_weight
        fused[service] = score

    return fused


def attention_fusion(
    metric_anomalies: list[AnomalySignal],
    log_anomalies: list[AnomalySignal],
    topo_anomalies: list[AnomalySignal],
    services: list[str],
) -> dict[str, float]:
    """Attention-based fusion: weight modalities by signal quality.

    Dynamically adjusts modality weights based on the variance of
    anomaly scores within each modality. Modalities with higher
    variance (more discriminative signal) receive higher weight.

    Args:
        metric_anomalies: Anomaly signals from metrics.
        log_anomalies: Anomaly signals from logs.
        topo_anomalies: Anomaly signals from topology.
        services: List of service names.

    Returns:
        Dictionary mapping service names to attention-weighted scores.
    """
    # Compute per-modality signal quality as variance of scores
    def _signal_quality(anomalies: list[AnomalySignal]) -> float:
        if not anomalies:
            return 0.01  # small baseline
        scores = [a.score for a in anomalies]
        variance = float(np.var(scores))
        return max(variance, 0.01)

    quality = {
        Modality.METRICS: _signal_quality(metric_anomalies),
        Modality.LOGS: _signal_quality(log_anomalies),
        Modality.TOPOLOGY: _signal_quality(topo_anomalies),
    }

    # Softmax over quality scores for attention weights
    quality_values = np.array([quality[m] for m in Modality])
    exp_values = np.exp(quality_values - np.max(quality_values))
    softmax = exp_values / exp_values.sum()
    weights = {m: float(softmax[i]) for i, m in enumerate(Modality)}

    return late_fusion(
        metric_anomalies,
        log_anomalies,
        topo_anomalies,
        services,
        weights=weights,
    )


def fuse(
    strategy: FusionStrategy,
    metric_anomalies: list[AnomalySignal],
    log_anomalies: list[AnomalySignal],
    topo_anomalies: list[AnomalySignal],
    services: list[str],
    metric_features: dict[str, dict[str, float]] | None = None,
    log_features: dict[str, dict[str, float]] | None = None,
    topo_features: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Unified fusion entry point.

    Dispatches to the appropriate fusion strategy.

    Args:
        strategy: Which fusion strategy to use.
        metric_anomalies: Anomaly signals from metrics.
        log_anomalies: Anomaly signals from logs.
        topo_anomalies: Anomaly signals from topology.
        services: List of service names.
        metric_features: Per-service metric features (for early fusion).
        log_features: Per-service log features (for early fusion).
        topo_features: Per-service topology features (for early fusion).

    Returns:
        Dictionary mapping service names to fused anomaly scores.
    """
    if strategy == FusionStrategy.EARLY:
        vectors = early_fusion(
            metric_features or {},
            log_features or {},
            topo_features or {},
            services,
        )
        # Score by vector magnitude
        return {s: float(np.linalg.norm(v)) for s, v in vectors.items()}

    if strategy == FusionStrategy.LATE:
        return late_fusion(
            metric_anomalies, log_anomalies, topo_anomalies, services
        )

    if strategy == FusionStrategy.ATTENTION:
        return attention_fusion(
            metric_anomalies, log_anomalies, topo_anomalies, services
        )

    raise ValueError(f"Unknown fusion strategy: {strategy}")
