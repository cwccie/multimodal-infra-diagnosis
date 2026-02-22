"""Log-only pattern matching using regex and TF-IDF similarity."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .types import AnomalySignal, LogEntry, Modality, Severity

# Patterns that indicate infrastructure problems
ERROR_PATTERNS: list[tuple[str, str]] = [
    (r"connection\s+refused", "connection_refused"),
    (r"timeout\s+(exceeded|expired|waiting)", "timeout"),
    (r"out\s+of\s+memory|oom\s+kill", "oom"),
    (r"disk\s+(full|space)", "disk_full"),
    (r"cpu\s+(throttl|saturat)", "cpu_saturation"),
    (r"certificate\s+(expir|invalid)", "cert_error"),
    (r"dns\s+(resolv|lookup)\s+fail", "dns_failure"),
    (r"circuit\s+breaker\s+(open|tripped)", "circuit_breaker"),
    (r"rate\s+limit", "rate_limit"),
    (r"deadlock\s+detect", "deadlock"),
    (r"segmentation\s+fault|segfault|sigsegv", "segfault"),
    (r"panic|fatal\s+error", "panic"),
]

SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.DEBUG: 0.1,
    Severity.INFO: 0.2,
    Severity.WARNING: 0.5,
    Severity.ERROR: 0.8,
    Severity.CRITICAL: 1.0,
}


def match_error_patterns(
    logs: list[LogEntry],
) -> list[AnomalySignal]:
    """Detect anomalies by matching log messages against known error patterns.

    Each log entry is checked against a library of compiled regex patterns.
    Matches on higher-severity entries produce higher anomaly scores.

    Args:
        logs: List of structured log entries to analyze.

    Returns:
        List of anomaly signals from the logs modality.
    """
    compiled = [(re.compile(pat, re.IGNORECASE), label) for pat, label in ERROR_PATTERNS]
    anomalies: list[AnomalySignal] = []

    for entry in logs:
        for pattern, label in compiled:
            if pattern.search(entry.message):
                score = SEVERITY_WEIGHTS.get(entry.severity, 0.5)
                anomalies.append(
                    AnomalySignal(
                        modality=Modality.LOGS,
                        service=entry.service,
                        timestamp=entry.timestamp,
                        score=score,
                        description=(
                            f"Pattern [{label}] matched on {entry.service}: "
                            f"{entry.message[:80]}"
                        ),
                        evidence={
                            "pattern": label,
                            "severity": entry.severity.value,
                            "message": entry.message,
                        },
                    )
                )
                break  # one match per log entry

    return anomalies


def compute_tfidf_vectors(
    logs: list[LogEntry],
    services: list[str],
) -> dict[str, np.ndarray]:
    """Compute TF-IDF feature vectors per service from log messages.

    Tokenizes all log messages, builds a corpus-wide vocabulary, then
    computes TF-IDF vectors aggregated per service.

    Args:
        logs: List of log entries.
        services: List of service names.

    Returns:
        Dictionary mapping service names to TF-IDF numpy vectors.
    """
    tokenize = re.compile(r"[a-z_]+")

    service_tokens: dict[str, list[str]] = {s: [] for s in services}
    for entry in logs:
        if entry.service in service_tokens:
            tokens = tokenize.findall(entry.message.lower())
            service_tokens[entry.service].extend(tokens)

    # Build vocabulary from all tokens
    all_tokens: list[str] = []
    for tokens in service_tokens.values():
        all_tokens.extend(tokens)

    vocab_counter = Counter(all_tokens)
    vocab = sorted(vocab_counter.keys())
    if not vocab:
        return {s: np.zeros(1) for s in services}

    vocab_index = {term: i for i, term in enumerate(vocab)}
    n_docs = len(services)

    # Document frequency
    doc_freq: dict[str, int] = {}
    for term in vocab:
        count = 0
        for tokens in service_tokens.values():
            if term in set(tokens):
                count += 1
        doc_freq[term] = count

    vectors: dict[str, np.ndarray] = {}
    for service in services:
        tokens = service_tokens[service]
        tf_counter = Counter(tokens)
        vec = np.zeros(len(vocab))
        for term, count in tf_counter.items():
            if term in vocab_index:
                tf = count / max(len(tokens), 1)
                idf = np.log((n_docs + 1) / (doc_freq.get(term, 0) + 1)) + 1
                vec[vocab_index[term]] = tf * idf
        # L2 normalize
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm
        vectors[service] = vec

    return vectors


def compute_log_features(
    logs: list[LogEntry],
    services: list[str],
) -> dict[str, dict[str, float]]:
    """Compute summary features per service from logs.

    Extracts counts by severity, error pattern match count, and
    log volume for each service.

    Args:
        logs: List of log entries.
        services: List of service names.

    Returns:
        Dictionary mapping service names to feature dictionaries.
    """
    features: dict[str, dict[str, float]] = {}

    for service in services:
        service_logs = [log for log in logs if log.service == service]
        error_count = sum(
            1 for log in service_logs if log.severity in (Severity.ERROR, Severity.CRITICAL)
        )
        warning_count = sum(1 for log in service_logs if log.severity == Severity.WARNING)

        pattern_signals = match_error_patterns(service_logs)

        features[service] = {
            "log_volume": float(len(service_logs)),
            "log_error_count": float(error_count),
            "log_warning_count": float(warning_count),
            "log_pattern_matches": float(len(pattern_signals)),
            "log_severity_score": sum(
                SEVERITY_WEIGHTS.get(log.severity, 0.0) for log in service_logs
            ),
        }

    return features
