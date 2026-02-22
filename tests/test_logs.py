"""Tests for log analysis."""

from multimodal_infra_diagnosis.logs import (
    compute_log_features,
    compute_tfidf_vectors,
    match_error_patterns,
)
from multimodal_infra_diagnosis.types import LogEntry, Modality, Severity


def test_match_empty_logs() -> None:
    """Empty log list should produce no anomalies."""
    assert match_error_patterns([]) == []


def test_match_connection_refused() -> None:
    """Should detect connection refused pattern."""
    logs = [
        LogEntry(
            timestamp=1.0,
            service="api",
            severity=Severity.ERROR,
            message="Connection refused on port 5432",
        )
    ]
    anomalies = match_error_patterns(logs)
    assert len(anomalies) == 1
    assert anomalies[0].modality == Modality.LOGS
    assert anomalies[0].evidence["pattern"] == "connection_refused"


def test_match_timeout_pattern() -> None:
    """Should detect timeout pattern."""
    logs = [
        LogEntry(
            timestamp=2.0,
            service="web",
            severity=Severity.WARNING,
            message="Timeout exceeded waiting for response from upstream",
        )
    ]
    anomalies = match_error_patterns(logs)
    assert len(anomalies) == 1
    assert anomalies[0].evidence["pattern"] == "timeout"


def test_match_oom_pattern() -> None:
    """Should detect OOM kill pattern."""
    logs = [
        LogEntry(
            timestamp=3.0,
            service="worker",
            severity=Severity.CRITICAL,
            message="Out of memory - process killed by OOM killer",
        )
    ]
    anomalies = match_error_patterns(logs)
    assert len(anomalies) == 1
    assert anomalies[0].evidence["pattern"] == "oom"


def test_no_match_normal_log() -> None:
    """Normal log messages should not match any error pattern."""
    logs = [
        LogEntry(
            timestamp=4.0,
            service="api",
            severity=Severity.INFO,
            message="Request processed successfully in 45ms",
        )
    ]
    anomalies = match_error_patterns(logs)
    assert len(anomalies) == 0


def test_tfidf_vectors_shape() -> None:
    """TF-IDF vectors should be non-empty for services with logs."""
    logs = [
        LogEntry(timestamp=1.0, service="a", severity=Severity.INFO, message="hello world"),
        LogEntry(timestamp=2.0, service="b", severity=Severity.ERROR, message="error found"),
    ]
    vectors = compute_tfidf_vectors(logs, ["a", "b"])
    assert "a" in vectors
    assert "b" in vectors
    assert vectors["a"].shape == vectors["b"].shape


def test_compute_log_features() -> None:
    """Log features should count errors and patterns correctly."""
    logs = [
        LogEntry(timestamp=1.0, service="svc", severity=Severity.ERROR, message="Connection refused"),
        LogEntry(timestamp=2.0, service="svc", severity=Severity.INFO, message="All good"),
        LogEntry(timestamp=3.0, service="svc", severity=Severity.WARNING, message="Slow response"),
    ]
    features = compute_log_features(logs, ["svc"])
    assert features["svc"]["log_volume"] == 3.0
    assert features["svc"]["log_error_count"] == 1.0
    assert features["svc"]["log_warning_count"] == 1.0
    assert features["svc"]["log_pattern_matches"] == 1.0
