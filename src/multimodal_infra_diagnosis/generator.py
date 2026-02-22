"""Synthetic multi-modal incident data generator."""

from __future__ import annotations

import numpy as np

from .types import (
    IncidentScenario,
    LogEntry,
    MetricSample,
    Severity,
    TopologyEdge,
)

# Standard microservice topology
DEFAULT_SERVICES = [
    "api-gateway",
    "auth-service",
    "user-service",
    "order-service",
    "payment-service",
    "inventory-service",
    "notification-service",
    "cache-redis",
    "db-primary",
    "db-replica",
    "message-queue",
    "search-service",
]

DEFAULT_EDGES = [
    TopologyEdge("api-gateway", "auth-service"),
    TopologyEdge("api-gateway", "user-service"),
    TopologyEdge("api-gateway", "order-service"),
    TopologyEdge("api-gateway", "search-service"),
    TopologyEdge("auth-service", "cache-redis"),
    TopologyEdge("auth-service", "db-primary"),
    TopologyEdge("user-service", "db-primary"),
    TopologyEdge("user-service", "cache-redis"),
    TopologyEdge("order-service", "payment-service"),
    TopologyEdge("order-service", "inventory-service"),
    TopologyEdge("order-service", "db-primary"),
    TopologyEdge("order-service", "message-queue"),
    TopologyEdge("payment-service", "db-primary"),
    TopologyEdge("inventory-service", "db-primary"),
    TopologyEdge("inventory-service", "cache-redis"),
    TopologyEdge("notification-service", "message-queue"),
    TopologyEdge("search-service", "db-replica"),
    TopologyEdge("db-replica", "db-primary", edge_type="replicates"),
]


def _generate_normal_metrics(
    services: list[str],
    n_points: int,
    rng: np.random.Generator,
) -> list[MetricSample]:
    """Generate normal baseline metrics for all services."""
    samples: list[MetricSample] = []
    baselines = {
        "cpu_percent": (30.0, 5.0),
        "memory_percent": (45.0, 8.0),
        "latency_ms": (50.0, 10.0),
        "error_rate": (0.01, 0.005),
    }

    for service in services:
        for t in range(n_points):
            ts = float(t * 60)  # 1-minute intervals
            for metric_name, (mean, std) in baselines.items():
                value = rng.normal(mean, std)
                value = max(0.0, value)
                if metric_name in ("cpu_percent", "memory_percent"):
                    value = min(100.0, value)
                samples.append(
                    MetricSample(
                        timestamp=ts,
                        service=service,
                        metric_name=metric_name,
                        value=value,
                    )
                )
    return samples


def _generate_normal_logs(
    services: list[str],
    n_points: int,
    rng: np.random.Generator,
) -> list[LogEntry]:
    """Generate normal baseline logs for all services."""
    normal_messages = [
        "Request processed successfully",
        "Health check passed",
        "Cache hit for session token",
        "Connection pool refreshed",
        "Scheduled maintenance task completed",
    ]
    entries: list[LogEntry] = []

    for service in services:
        for t in range(n_points):
            ts = float(t * 60)
            msg = normal_messages[rng.integers(0, len(normal_messages))]
            entries.append(
                LogEntry(
                    timestamp=ts,
                    service=service,
                    severity=Severity.INFO,
                    message=msg,
                )
            )
    return entries


def _inject_metric_anomaly(
    samples: list[MetricSample],
    service: str,
    metric_name: str,
    anomaly_value: float,
    start_time: float,
    duration_points: int,
) -> list[MetricSample]:
    """Inject anomalous metric values for a specific service and metric."""
    injected: list[MetricSample] = list(samples)
    for i, sample in enumerate(injected):
        if (
            sample.service == service
            and sample.metric_name == metric_name
            and start_time <= sample.timestamp < start_time + duration_points * 60
        ):
            injected[i] = MetricSample(
                timestamp=sample.timestamp,
                service=service,
                metric_name=metric_name,
                value=anomaly_value,
            )
    return injected


def _inject_error_logs(
    logs: list[LogEntry],
    service: str,
    message: str,
    severity: Severity,
    start_time: float,
    count: int,
) -> list[LogEntry]:
    """Inject error log entries for a specific service."""
    injected = list(logs)
    for i in range(count):
        ts = start_time + i * 60
        injected.append(
            LogEntry(
                timestamp=ts,
                service=service,
                severity=severity,
                message=message,
            )
        )
    return injected


def generate_scenario_database_overload(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 1: Database primary overload causes cascading failures."""
    if rng is None:
        rng = np.random.default_rng(42)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    # Inject: db-primary CPU spike + high latency
    metrics = _inject_metric_anomaly(metrics, "db-primary", "cpu_percent", 95.0, 1800.0, 15)
    metrics = _inject_metric_anomaly(metrics, "db-primary", "latency_ms", 500.0, 1800.0, 15)
    # Cascading: order-service sees timeouts
    metrics = _inject_metric_anomaly(metrics, "order-service", "error_rate", 0.35, 1860.0, 12)
    metrics = _inject_metric_anomaly(metrics, "order-service", "latency_ms", 300.0, 1860.0, 12)

    logs = _inject_error_logs(logs, "db-primary", "CPU throttling detected on primary database", Severity.CRITICAL, 1800.0, 5)
    logs = _inject_error_logs(logs, "order-service", "Timeout exceeded waiting for database response", Severity.ERROR, 1860.0, 8)
    logs = _inject_error_logs(logs, "payment-service", "Connection refused to db-primary", Severity.ERROR, 1920.0, 3)

    return IncidentScenario(
        name="database_overload",
        description="Database primary CPU overload causes cascading timeouts in order and payment services",
        ground_truth_root_cause="db-primary",
        ground_truth_affected=["order-service", "payment-service", "auth-service", "user-service", "inventory-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_cache_failure(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 2: Redis cache failure causes auth and inventory degradation."""
    if rng is None:
        rng = np.random.default_rng(43)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "cache-redis", "error_rate", 1.0, 1200.0, 20)
    metrics = _inject_metric_anomaly(metrics, "auth-service", "latency_ms", 400.0, 1260.0, 18)
    metrics = _inject_metric_anomaly(metrics, "inventory-service", "latency_ms", 350.0, 1260.0, 18)

    logs = _inject_error_logs(logs, "cache-redis", "Connection refused on port 6379", Severity.CRITICAL, 1200.0, 10)
    logs = _inject_error_logs(logs, "auth-service", "Timeout exceeded for cache lookup, falling back to database", Severity.WARNING, 1260.0, 15)
    logs = _inject_error_logs(logs, "inventory-service", "Cache miss rate exceeding threshold", Severity.WARNING, 1260.0, 8)

    return IncidentScenario(
        name="cache_failure",
        description="Redis cache failure causes auth and inventory latency spike from database fallback",
        ground_truth_root_cause="cache-redis",
        ground_truth_affected=["auth-service", "inventory-service", "user-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_network_partition(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 3: Network partition isolates message queue."""
    if rng is None:
        rng = np.random.default_rng(44)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "message-queue", "error_rate", 0.9, 900.0, 25)
    metrics = _inject_metric_anomaly(metrics, "order-service", "error_rate", 0.2, 960.0, 20)
    metrics = _inject_metric_anomaly(metrics, "notification-service", "error_rate", 0.8, 960.0, 20)

    logs = _inject_error_logs(logs, "message-queue", "Connection refused from all producers", Severity.CRITICAL, 900.0, 10)
    logs = _inject_error_logs(logs, "order-service", "Timeout exceeded publishing to message queue", Severity.ERROR, 960.0, 12)
    logs = _inject_error_logs(logs, "notification-service", "Connection refused to message-queue", Severity.CRITICAL, 960.0, 8)

    return IncidentScenario(
        name="network_partition",
        description="Network partition isolates message queue from producers and consumers",
        ground_truth_root_cause="message-queue",
        ground_truth_affected=["order-service", "notification-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_memory_leak(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 4: Memory leak in user-service causes OOM."""
    if rng is None:
        rng = np.random.default_rng(45)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    # Gradual memory increase then spike
    for i in range(20):
        ts = 1200.0 + i * 60
        metrics = _inject_metric_anomaly(metrics, "user-service", "memory_percent", 60.0 + i * 2, ts, 1)
    metrics = _inject_metric_anomaly(metrics, "user-service", "memory_percent", 99.0, 2400.0, 5)
    metrics = _inject_metric_anomaly(metrics, "user-service", "error_rate", 0.5, 2400.0, 5)

    logs = _inject_error_logs(logs, "user-service", "Out of memory - OOM kill triggered for worker process", Severity.CRITICAL, 2400.0, 3)
    logs = _inject_error_logs(logs, "api-gateway", "Connection refused to user-service upstream", Severity.ERROR, 2460.0, 5)

    return IncidentScenario(
        name="memory_leak",
        description="Memory leak in user-service leads to OOM kill and gateway errors",
        ground_truth_root_cause="user-service",
        ground_truth_affected=["api-gateway"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_disk_full(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 5: Database disk full halts writes."""
    if rng is None:
        rng = np.random.default_rng(46)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "db-primary", "error_rate", 0.7, 1500.0, 20)
    metrics = _inject_metric_anomaly(metrics, "order-service", "error_rate", 0.4, 1560.0, 15)
    metrics = _inject_metric_anomaly(metrics, "payment-service", "error_rate", 0.3, 1560.0, 15)

    logs = _inject_error_logs(logs, "db-primary", "Disk full - no space left on device, write operations halted", Severity.CRITICAL, 1500.0, 5)
    logs = _inject_error_logs(logs, "order-service", "Fatal error writing order record to database", Severity.ERROR, 1560.0, 8)
    logs = _inject_error_logs(logs, "payment-service", "Transaction commit failed on db-primary", Severity.ERROR, 1560.0, 4)

    return IncidentScenario(
        name="disk_full",
        description="Database disk full prevents writes, causing order and payment failures",
        ground_truth_root_cause="db-primary",
        ground_truth_affected=["order-service", "payment-service", "auth-service", "user-service", "inventory-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_dns_failure(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 6: DNS resolution failure at API gateway."""
    if rng is None:
        rng = np.random.default_rng(47)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "api-gateway", "error_rate", 0.8, 600.0, 30)
    metrics = _inject_metric_anomaly(metrics, "api-gateway", "latency_ms", 5000.0, 600.0, 30)

    logs = _inject_error_logs(logs, "api-gateway", "DNS resolve failure for auth-service.internal", Severity.CRITICAL, 600.0, 15)
    logs = _inject_error_logs(logs, "api-gateway", "DNS resolve failure for order-service.internal", Severity.CRITICAL, 600.0, 10)

    return IncidentScenario(
        name="dns_failure",
        description="DNS failure at API gateway prevents routing to backend services",
        ground_truth_root_cause="api-gateway",
        ground_truth_affected=["auth-service", "user-service", "order-service", "search-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_cert_expiry(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 7: TLS certificate expiry on payment-service."""
    if rng is None:
        rng = np.random.default_rng(48)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "payment-service", "error_rate", 0.95, 300.0, 40)
    metrics = _inject_metric_anomaly(metrics, "order-service", "error_rate", 0.3, 360.0, 35)

    logs = _inject_error_logs(logs, "payment-service", "Certificate expired for payment-service.internal", Severity.CRITICAL, 300.0, 20)
    logs = _inject_error_logs(logs, "order-service", "Connection refused to payment-service: TLS handshake failed", Severity.ERROR, 360.0, 15)

    return IncidentScenario(
        name="cert_expiry",
        description="TLS certificate expiry on payment-service blocks order processing",
        ground_truth_root_cause="payment-service",
        ground_truth_affected=["order-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_cascading_circuit_breaker(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 8: Circuit breaker cascade from inventory to order to gateway."""
    if rng is None:
        rng = np.random.default_rng(49)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "inventory-service", "latency_ms", 800.0, 1000.0, 20)
    metrics = _inject_metric_anomaly(metrics, "inventory-service", "cpu_percent", 92.0, 1000.0, 20)
    metrics = _inject_metric_anomaly(metrics, "order-service", "error_rate", 0.4, 1120.0, 15)
    metrics = _inject_metric_anomaly(metrics, "api-gateway", "error_rate", 0.2, 1200.0, 10)

    logs = _inject_error_logs(logs, "inventory-service", "CPU saturation detected, request queue growing", Severity.CRITICAL, 1000.0, 8)
    logs = _inject_error_logs(logs, "order-service", "Circuit breaker open for inventory-service", Severity.ERROR, 1120.0, 6)
    logs = _inject_error_logs(logs, "api-gateway", "Circuit breaker tripped for order-service", Severity.ERROR, 1200.0, 4)

    return IncidentScenario(
        name="cascading_circuit_breaker",
        description="Inventory overload triggers cascading circuit breaker opens through order to gateway",
        ground_truth_root_cause="inventory-service",
        ground_truth_affected=["order-service", "api-gateway"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_replica_lag(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 9: Database replica lag causes stale search results."""
    if rng is None:
        rng = np.random.default_rng(50)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "db-replica", "latency_ms", 2000.0, 2000.0, 10)
    metrics = _inject_metric_anomaly(metrics, "search-service", "latency_ms", 300.0, 2060.0, 8)

    logs = _inject_error_logs(logs, "db-replica", "Replication lag exceeded 30 seconds", Severity.WARNING, 2000.0, 5)
    logs = _inject_error_logs(logs, "search-service", "Timeout exceeded querying db-replica for index refresh", Severity.ERROR, 2060.0, 4)

    return IncidentScenario(
        name="replica_lag",
        description="Database replica lag causes search service degradation with stale results",
        ground_truth_root_cause="db-replica",
        ground_truth_affected=["search-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_rate_limiting(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 10: External rate limiting causes payment failures."""
    if rng is None:
        rng = np.random.default_rng(51)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "payment-service", "error_rate", 0.6, 1800.0, 15)
    metrics = _inject_metric_anomaly(metrics, "order-service", "error_rate", 0.25, 1860.0, 12)

    logs = _inject_error_logs(logs, "payment-service", "Rate limit exceeded from payment processor API (429)", Severity.ERROR, 1800.0, 10)
    logs = _inject_error_logs(logs, "order-service", "Payment processing failed, order held in pending state", Severity.WARNING, 1860.0, 8)

    return IncidentScenario(
        name="rate_limiting",
        description="External payment processor rate limiting causes order processing delays",
        ground_truth_root_cause="payment-service",
        ground_truth_affected=["order-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_deadlock(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 11: Database deadlock under concurrent writes."""
    if rng is None:
        rng = np.random.default_rng(52)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "db-primary", "latency_ms", 3000.0, 1400.0, 10)
    metrics = _inject_metric_anomaly(metrics, "order-service", "latency_ms", 2500.0, 1460.0, 8)
    metrics = _inject_metric_anomaly(metrics, "payment-service", "latency_ms", 2000.0, 1460.0, 8)

    logs = _inject_error_logs(logs, "db-primary", "Deadlock detected between transactions on orders table", Severity.CRITICAL, 1400.0, 5)
    logs = _inject_error_logs(logs, "order-service", "Timeout exceeded waiting for database lock", Severity.ERROR, 1460.0, 6)
    logs = _inject_error_logs(logs, "payment-service", "Timeout exceeded on transaction commit", Severity.ERROR, 1460.0, 4)

    return IncidentScenario(
        name="deadlock",
        description="Database deadlock causes latency spikes in order and payment services",
        ground_truth_root_cause="db-primary",
        ground_truth_affected=["order-service", "payment-service", "auth-service", "user-service", "inventory-service"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


def generate_scenario_auth_compromise(
    rng: np.random.Generator | None = None,
) -> IncidentScenario:
    """Scenario 12: Auth service panic from malformed tokens."""
    if rng is None:
        rng = np.random.default_rng(53)
    services = DEFAULT_SERVICES
    n_points = 60

    metrics = _generate_normal_metrics(services, n_points, rng)
    logs = _generate_normal_logs(services, n_points, rng)

    metrics = _inject_metric_anomaly(metrics, "auth-service", "error_rate", 0.85, 800.0, 25)
    metrics = _inject_metric_anomaly(metrics, "api-gateway", "error_rate", 0.5, 860.0, 20)
    metrics = _inject_metric_anomaly(metrics, "auth-service", "cpu_percent", 90.0, 800.0, 25)

    logs = _inject_error_logs(logs, "auth-service", "Panic: fatal error processing malformed JWT token batch", Severity.CRITICAL, 800.0, 12)
    logs = _inject_error_logs(logs, "api-gateway", "Connection refused to auth-service, returning 503", Severity.ERROR, 860.0, 10)

    return IncidentScenario(
        name="auth_compromise",
        description="Auth service crashes from malformed token flood, blocking all authenticated requests",
        ground_truth_root_cause="auth-service",
        ground_truth_affected=["api-gateway"],
        metrics=metrics,
        logs=logs,
        topology_edges=DEFAULT_EDGES,
        services=services,
    )


ALL_SCENARIO_GENERATORS = [
    generate_scenario_database_overload,
    generate_scenario_cache_failure,
    generate_scenario_network_partition,
    generate_scenario_memory_leak,
    generate_scenario_disk_full,
    generate_scenario_dns_failure,
    generate_scenario_cert_expiry,
    generate_scenario_cascading_circuit_breaker,
    generate_scenario_replica_lag,
    generate_scenario_rate_limiting,
    generate_scenario_deadlock,
    generate_scenario_auth_compromise,
]


def generate_all_scenarios(
    seed: int = 42,
) -> list[IncidentScenario]:
    """Generate all 12 incident scenarios.

    Args:
        seed: Base random seed for reproducibility.

    Returns:
        List of all incident scenarios.
    """
    scenarios: list[IncidentScenario] = []
    for i, gen_fn in enumerate(ALL_SCENARIO_GENERATORS):
        rng = np.random.default_rng(seed + i)
        scenarios.append(gen_fn(rng))
    return scenarios
