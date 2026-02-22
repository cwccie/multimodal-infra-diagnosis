"""Tests for incident scenario generator."""

from multimodal_infra_diagnosis.generator import (
    ALL_SCENARIO_GENERATORS,
    generate_all_scenarios,
)


def test_generates_twelve_scenarios() -> None:
    """Should generate exactly 12 scenarios."""
    scenarios = generate_all_scenarios(seed=42)
    assert len(scenarios) == 12


def test_all_generators_registered() -> None:
    """All generator functions should be in the registry."""
    assert len(ALL_SCENARIO_GENERATORS) == 12


def test_scenario_data_nonempty() -> None:
    """Each scenario should have non-empty data in all modalities."""
    scenarios = generate_all_scenarios(seed=42)
    for s in scenarios:
        assert len(s.metrics) > 0, f"{s.name} has no metrics"
        assert len(s.logs) > 0, f"{s.name} has no logs"
        assert len(s.topology_edges) > 0, f"{s.name} has no topology edges"
        assert len(s.services) > 0, f"{s.name} has no services"


def test_scenario_ground_truth_valid() -> None:
    """Ground truth root cause should be in the service list."""
    scenarios = generate_all_scenarios(seed=42)
    for s in scenarios:
        assert s.ground_truth_root_cause in s.services, (
            f"{s.name}: root cause {s.ground_truth_root_cause} not in services"
        )


def test_scenario_names_unique() -> None:
    """All scenario names should be unique."""
    scenarios = generate_all_scenarios(seed=42)
    names = [s.name for s in scenarios]
    assert len(names) == len(set(names))


def test_reproducibility() -> None:
    """Same seed should produce identical scenarios."""
    s1 = generate_all_scenarios(seed=99)
    s2 = generate_all_scenarios(seed=99)
    for a, b in zip(s1, s2):
        assert a.name == b.name
        assert len(a.metrics) == len(b.metrics)
