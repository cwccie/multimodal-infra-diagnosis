"""Tests for evaluation framework."""

from multimodal_infra_diagnosis.evaluate import (
    run_full_evaluation,
    summarize_results,
)
from multimodal_infra_diagnosis.generator import generate_all_scenarios


def test_full_evaluation_runs() -> None:
    """Full evaluation should produce results for all strategy-scenario combinations."""
    scenarios = generate_all_scenarios(seed=42)
    results = run_full_evaluation(scenarios)
    # 12 scenarios x 6 strategies (3 single + 3 multi) = 72
    assert len(results) == 72


def test_summarize_results_keys() -> None:
    """Summary should have entries for each strategy."""
    scenarios = generate_all_scenarios(seed=42)
    results = run_full_evaluation(scenarios)
    summary = summarize_results(results)
    expected_strategies = {"metrics_only", "logs_only", "topology_only", "early", "late", "attention"}
    assert set(summary.keys()) == expected_strategies


def test_summary_metrics_valid() -> None:
    """Summary metrics should be in valid ranges."""
    scenarios = generate_all_scenarios(seed=42)
    results = run_full_evaluation(scenarios)
    summary = summarize_results(results)
    for strategy, metrics in summary.items():
        assert 0.0 <= metrics["accuracy"] <= 1.0, f"{strategy} accuracy out of range"
        assert 0.0 <= metrics["avg_f1"] <= 1.0, f"{strategy} F1 out of range"
        assert metrics["num_scenarios"] > 0, f"{strategy} has no scenarios"
