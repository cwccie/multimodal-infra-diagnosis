"""Metrics-only anomaly detection using z-score thresholding."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .types import AnomalySignal, MetricSample, Modality


def samples_to_dataframe(samples: list[MetricSample]) -> pd.DataFrame:
    """Convert metric samples to a pandas DataFrame."""
    records = [
        {
            "timestamp": s.timestamp,
            "service": s.service,
            "metric_name": s.metric_name,
            "value": s.value,
        }
        for s in samples
    ]
    return pd.DataFrame(records)


def compute_zscore_anomalies(
    samples: list[MetricSample],
    threshold: float = 2.0,
) -> list[AnomalySignal]:
    """Detect anomalies via z-score on per-service, per-metric groups.

    For each (service, metric_name) group, computes the z-score of each
    sample value relative to the group mean and standard deviation. Samples
    with absolute z-score above the threshold are flagged as anomalies.

    Args:
        samples: List of metric samples to analyze.
        threshold: Z-score threshold for anomaly flagging.

    Returns:
        List of anomaly signals from the metrics modality.
    """
    if not samples:
        return []

    df = samples_to_dataframe(samples)
    anomalies: list[AnomalySignal] = []

    for (service, metric_name), group in df.groupby(["service", "metric_name"]):
        values = group["value"].values
        if len(values) < 3:
            continue

        mean = float(np.mean(values))
        std = float(np.std(values))
        if std < 1e-10:
            continue

        zscores = (values - mean) / std

        for idx, zscore in enumerate(zscores):
            if abs(zscore) > threshold:
                row = group.iloc[idx]
                anomalies.append(
                    AnomalySignal(
                        modality=Modality.METRICS,
                        service=str(service),
                        timestamp=float(row["timestamp"]),
                        score=float(abs(zscore)),
                        description=(
                            f"{metric_name} anomaly on {service}: "
                            f"value={row['value']:.2f}, z={zscore:.2f}"
                        ),
                        evidence={
                            "metric_name": str(metric_name),
                            "value": float(row["value"]),
                            "zscore": float(zscore),
                            "mean": mean,
                            "std": std,
                        },
                    )
                )

    return anomalies


def compute_metric_features(
    samples: list[MetricSample],
    services: list[str],
) -> dict[str, dict[str, float]]:
    """Compute summary features per service for fusion.

    Produces mean, std, max, and anomaly_count features for each service
    across all its metrics.

    Args:
        samples: List of metric samples.
        services: List of service names to compute features for.

    Returns:
        Dictionary mapping service names to feature dictionaries.
    """
    if not samples:
        return {s: {} for s in services}

    df = samples_to_dataframe(samples)
    features: dict[str, dict[str, float]] = {}

    for service in services:
        sdf = df[df["service"] == service]
        if sdf.empty:
            features[service] = {
                "metric_mean": 0.0,
                "metric_std": 0.0,
                "metric_max": 0.0,
                "metric_anomaly_count": 0.0,
            }
            continue

        values = sdf["value"].values
        mean = float(np.mean(values))
        std = float(np.std(values))
        anomaly_count = 0.0
        if std > 1e-10:
            zscores = np.abs((values - mean) / std)
            anomaly_count = float(np.sum(zscores > 2.0))

        features[service] = {
            "metric_mean": mean,
            "metric_std": std,
            "metric_max": float(np.max(values)),
            "metric_anomaly_count": anomaly_count,
        }

    return features
