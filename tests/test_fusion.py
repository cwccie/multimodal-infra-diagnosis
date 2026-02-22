"""Tests for fusion strategies."""


from multimodal_infra_diagnosis.fusion import (
    attention_fusion,
    early_fusion,
    fuse,
    late_fusion,
)
from multimodal_infra_diagnosis.types import AnomalySignal, FusionStrategy, Modality


def _make_anomaly(modality: Modality, service: str, score: float) -> AnomalySignal:
    return AnomalySignal(
        modality=modality,
        service=service,
        timestamp=0.0,
        score=score,
        description="test",
    )


def test_early_fusion_concatenation() -> None:
    """Early fusion should produce vectors with combined dimensionality."""
    metric_feats = {"a": {"m1": 1.0, "m2": 2.0}}
    log_feats = {"a": {"l1": 3.0}}
    topo_feats = {"a": {"t1": 4.0}}
    result = early_fusion(metric_feats, log_feats, topo_feats, ["a"])
    assert "a" in result
    assert len(result["a"]) == 4


def test_late_fusion_equal_weights() -> None:
    """Late fusion with equal weights should average modality scores."""
    m_anom = [_make_anomaly(Modality.METRICS, "a", 0.9)]
    l_anom = [_make_anomaly(Modality.LOGS, "a", 0.6)]
    t_anom = [_make_anomaly(Modality.TOPOLOGY, "a", 0.3)]
    result = late_fusion(m_anom, l_anom, t_anom, ["a"])
    expected = (0.9 + 0.6 + 0.3) / 3.0
    assert abs(result["a"] - expected) < 0.01


def test_late_fusion_custom_weights() -> None:
    """Late fusion should respect custom modality weights."""
    m_anom = [_make_anomaly(Modality.METRICS, "a", 1.0)]
    l_anom: list[AnomalySignal] = []
    t_anom: list[AnomalySignal] = []
    weights = {Modality.METRICS: 3.0, Modality.LOGS: 1.0, Modality.TOPOLOGY: 1.0}
    result = late_fusion(m_anom, l_anom, t_anom, ["a"], weights=weights)
    expected = 3.0 / 5.0  # only metrics contributes
    assert abs(result["a"] - expected) < 0.01


def test_attention_fusion_runs() -> None:
    """Attention fusion should produce scores for all services."""
    m_anom = [_make_anomaly(Modality.METRICS, "a", 0.8)]
    l_anom = [_make_anomaly(Modality.LOGS, "b", 0.5)]
    t_anom: list[AnomalySignal] = []
    result = attention_fusion(m_anom, l_anom, t_anom, ["a", "b"])
    assert "a" in result
    assert "b" in result


def test_fuse_dispatch_all_strategies() -> None:
    """fuse() should dispatch to all three strategies without error."""
    m_anom = [_make_anomaly(Modality.METRICS, "x", 0.5)]
    l_anom = [_make_anomaly(Modality.LOGS, "x", 0.3)]
    t_anom: list[AnomalySignal] = []
    feats = {"x": {"f1": 1.0}}

    for strategy in FusionStrategy:
        result = fuse(
            strategy, m_anom, l_anom, t_anom, ["x"],
            metric_features=feats, log_features=feats, topo_features=feats,
        )
        assert "x" in result
        assert isinstance(result["x"], float)
