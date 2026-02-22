"""Tests for metrics anomaly detection."""

import numpy as np

from multimodal_infra_diagnosis.metrics import (
    compute_metric_features,
    compute_zscore_anomalies,
    samples_to_dataframe,
)
from multimodal_infra_diagnosis.types import MetricSample, Modality


def _make_normal_samples(n: int = 50) -> list[MetricSample]:
    """Create normal metric samples with a known mean and std."""
    rng = np.random.default_rng(0)
    samples = []
    for i in range(n):
        samples.append(
            MetricSample(
                timestamp=float(i),
                service="web",
                metric_name="cpu",
                value=float(rng.normal(50.0, 5.0)),
            )
        )
    return samples


def test_samples_to_dataframe() -> None:
    """Conversion to DataFrame should preserve all fields."""
    samples = [
        MetricSample(timestamp=0.0, service="a", metric_name="cpu", value=10.0),
        MetricSample(timestamp=1.0, service="b", metric_name="mem", value=20.0),
    ]
    df = samples_to_dataframe(samples)
    assert len(df) == 2
    assert list(df.columns) == ["timestamp", "service", "metric_name", "value"]


def test_zscore_empty_input() -> None:
    """Empty input should return empty anomaly list."""
    result = compute_zscore_anomalies([])
    assert result == []


def test_zscore_detects_outlier() -> None:
    """Z-score should flag an extreme outlier."""
    samples = _make_normal_samples(50)
    # Inject extreme outlier
    samples.append(
        MetricSample(timestamp=100.0, service="web", metric_name="cpu", value=200.0)
    )
    anomalies = compute_zscore_anomalies(samples, threshold=2.0)
    assert len(anomalies) > 0
    assert all(a.modality == Modality.METRICS for a in anomalies)
    # The outlier should be detected
    outlier_detected = any(a.evidence.get("value") == 200.0 for a in anomalies)
    assert outlier_detected


def test_zscore_no_anomaly_in_normal_data() -> None:
    """Tight normal data with low threshold should find few anomalies."""
    # Use very tight data
    samples = [
        MetricSample(timestamp=float(i), service="svc", metric_name="x", value=50.0)
        for i in range(20)
    ]
    anomalies = compute_zscore_anomalies(samples, threshold=2.0)
    assert len(anomalies) == 0


def test_compute_metric_features() -> None:
    """Feature computation should produce expected keys."""
    samples = _make_normal_samples(20)
    features = compute_metric_features(samples, ["web", "missing"])
    assert "web" in features
    assert "missing" in features
    assert "metric_mean" in features["web"]
    assert "metric_std" in features["web"]
    assert features["missing"]["metric_mean"] == 0.0
