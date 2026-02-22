"""Core data types for multimodal infrastructure diagnosis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(Enum):
    """Log severity levels."""

    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class Modality(Enum):
    """Data modality identifiers."""

    METRICS = "metrics"
    LOGS = "logs"
    TOPOLOGY = "topology"


class FusionStrategy(Enum):
    """Fusion strategy identifiers."""

    EARLY = "early"
    LATE = "late"
    ATTENTION = "attention"


@dataclass
class MetricSample:
    """A single metric observation at a point in time."""

    timestamp: float
    service: str
    metric_name: str
    value: float


@dataclass
class LogEntry:
    """A structured log entry."""

    timestamp: float
    service: str
    severity: Severity
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TopologyEdge:
    """A directed edge in the service topology graph."""

    source: str
    target: str
    weight: float = 1.0
    edge_type: str = "depends_on"


@dataclass
class AnomalySignal:
    """An anomaly detected in a single modality."""

    modality: Modality
    service: str
    timestamp: float
    score: float
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class Diagnosis:
    """A diagnosed root cause with cross-modal evidence."""

    root_cause_service: str
    root_cause_description: str
    confidence: float
    affected_services: list[str]
    evidence: list[AnomalySignal]
    recommendations: list[str]


@dataclass
class IncidentScenario:
    """A simulated multi-cause incident for evaluation."""

    name: str
    description: str
    ground_truth_root_cause: str
    ground_truth_affected: list[str]
    metrics: list[MetricSample]
    logs: list[LogEntry]
    topology_edges: list[TopologyEdge]
    services: list[str]
