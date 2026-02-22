"""Tests for core data types."""

from multimodal_infra_diagnosis.types import (
    AnomalySignal,
    Diagnosis,
    FusionStrategy,
    IncidentScenario,
    LogEntry,
    MetricSample,
    Modality,
    Severity,
    TopologyEdge,
)


def test_severity_values() -> None:
    """Severity enum should have five levels."""
    assert len(Severity) == 5
    assert Severity.DEBUG.value == "debug"
    assert Severity.CRITICAL.value == "critical"


def test_modality_values() -> None:
    """Modality enum should have three types."""
    assert len(Modality) == 3
    assert Modality.METRICS.value == "metrics"
    assert Modality.LOGS.value == "logs"
    assert Modality.TOPOLOGY.value == "topology"


def test_fusion_strategy_values() -> None:
    """FusionStrategy enum should have three strategies."""
    assert len(FusionStrategy) == 3
    assert FusionStrategy.EARLY.value == "early"
    assert FusionStrategy.LATE.value == "late"
    assert FusionStrategy.ATTENTION.value == "attention"


def test_metric_sample_creation() -> None:
    """MetricSample should store all fields."""
    sample = MetricSample(timestamp=1.0, service="web", metric_name="cpu", value=75.0)
    assert sample.timestamp == 1.0
    assert sample.service == "web"
    assert sample.metric_name == "cpu"
    assert sample.value == 75.0


def test_log_entry_default_metadata() -> None:
    """LogEntry should default to empty metadata dict."""
    entry = LogEntry(timestamp=1.0, service="api", severity=Severity.INFO, message="ok")
    assert entry.metadata == {}


def test_topology_edge_defaults() -> None:
    """TopologyEdge should have default weight and type."""
    edge = TopologyEdge(source="a", target="b")
    assert edge.weight == 1.0
    assert edge.edge_type == "depends_on"


def test_anomaly_signal_creation() -> None:
    """AnomalySignal should store all fields with defaults."""
    signal = AnomalySignal(
        modality=Modality.METRICS,
        service="db",
        timestamp=100.0,
        score=0.9,
        description="high cpu",
    )
    assert signal.evidence == {}
    assert signal.score == 0.9


def test_diagnosis_creation() -> None:
    """Diagnosis should hold root cause, affected services, and recommendations."""
    diag = Diagnosis(
        root_cause_service="db",
        root_cause_description="CPU overload",
        confidence=0.95,
        affected_services=["api", "web"],
        evidence=[],
        recommendations=["scale up"],
    )
    assert diag.root_cause_service == "db"
    assert len(diag.affected_services) == 2


def test_incident_scenario_fields() -> None:
    """IncidentScenario should hold all multi-modal data."""
    scenario = IncidentScenario(
        name="test",
        description="test scenario",
        ground_truth_root_cause="svc-a",
        ground_truth_affected=["svc-b"],
        metrics=[],
        logs=[],
        topology_edges=[],
        services=["svc-a", "svc-b"],
    )
    assert scenario.name == "test"
    assert len(scenario.services) == 2
