"""Tests for the diagnosis pipeline."""

from multimodal_infra_diagnosis.generator import (
    generate_scenario_cache_failure,
    generate_scenario_database_overload,
)
from multimodal_infra_diagnosis.pipeline import diagnose
from multimodal_infra_diagnosis.types import FusionStrategy


def test_diagnose_returns_diagnosis() -> None:
    """Pipeline should return a Diagnosis object."""
    scenario = generate_scenario_database_overload()
    result = diagnose(scenario, strategy=FusionStrategy.ATTENTION)
    assert result.root_cause_service is not None
    assert isinstance(result.confidence, float)
    assert isinstance(result.affected_services, list)
    assert isinstance(result.recommendations, list)
    assert len(result.recommendations) > 0


def test_diagnose_all_strategies() -> None:
    """Pipeline should work with all fusion strategies."""
    scenario = generate_scenario_cache_failure()
    for strategy in FusionStrategy:
        result = diagnose(scenario, strategy=strategy)
        assert result.root_cause_service != ""
        assert 0.0 <= result.confidence <= 1.0


def test_diagnose_produces_evidence() -> None:
    """Diagnosis should include cross-modal evidence."""
    scenario = generate_scenario_database_overload()
    result = diagnose(scenario, strategy=FusionStrategy.LATE)
    assert len(result.evidence) > 0
