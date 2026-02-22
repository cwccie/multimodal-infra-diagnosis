"""CLI interface for multimodal infrastructure diagnosis."""

from __future__ import annotations

import json
import logging
import sys

import click

from .evaluate import run_full_evaluation, summarize_results
from .generator import generate_all_scenarios
from .pipeline import diagnose
from .types import FusionStrategy

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    """Configure logging output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging")
def main(verbose: bool) -> None:
    """Multimodal infrastructure diagnosis research tool."""
    _setup_logging(verbose)


@main.command()
@click.option("--seed", default=42, type=int, help="Random seed for generation")
@click.option("--output", "-o", default=None, type=str, help="Output file path (default: stdout)")
def generate(seed: int, output: str | None) -> None:
    """Generate synthetic multi-modal incident data."""
    scenarios = generate_all_scenarios(seed=seed)

    summary = []
    for s in scenarios:
        summary.append({
            "name": s.name,
            "description": s.description,
            "ground_truth_root_cause": s.ground_truth_root_cause,
            "ground_truth_affected": s.ground_truth_affected,
            "num_services": len(s.services),
            "num_metrics": len(s.metrics),
            "num_logs": len(s.logs),
            "num_topology_edges": len(s.topology_edges),
        })

    output_text = json.dumps(summary, indent=2)

    if output:
        with open(output, "w") as f:
            f.write(output_text)
        logger.info("Generated %d scenarios, written to %s", len(scenarios), output)
    else:
        click.echo(output_text)


@main.command("diagnose")
@click.option("--seed", default=42, type=int, help="Random seed for scenario generation")
@click.option(
    "--strategy",
    type=click.Choice(["early", "late", "attention"]),
    default="attention",
    help="Fusion strategy",
)
@click.option("--scenario", "-s", default=None, type=str, help="Specific scenario name (default: all)")
@click.option("--output", "-o", default=None, type=str, help="Output file path")
def diagnose_cmd(seed: int, strategy: str, scenario: str | None, output: str | None) -> None:
    """Run diagnosis pipeline on generated scenarios."""
    fusion_strategy = FusionStrategy(strategy)
    scenarios = generate_all_scenarios(seed=seed)

    if scenario:
        scenarios = [s for s in scenarios if s.name == scenario]
        if not scenarios:
            click.echo(f"Unknown scenario: {scenario}", err=True)
            raise SystemExit(1)

    results = []
    for s in scenarios:
        diag = diagnose(s, strategy=fusion_strategy)
        results.append({
            "scenario": s.name,
            "strategy": strategy,
            "root_cause_service": diag.root_cause_service,
            "root_cause_description": diag.root_cause_description,
            "confidence": round(diag.confidence, 4),
            "affected_services": diag.affected_services,
            "evidence_count": len(diag.evidence),
            "recommendations": diag.recommendations,
            "correct": diag.root_cause_service == s.ground_truth_root_cause,
        })

    output_text = json.dumps(results, indent=2)

    if output:
        with open(output, "w") as f:
            f.write(output_text)
        logger.info("Diagnosed %d scenarios, written to %s", len(results), output)
    else:
        click.echo(output_text)


@main.command("evaluate")
@click.option("--seed", default=42, type=int, help="Random seed for scenario generation")
@click.option("--output", "-o", default=None, type=str, help="Output file path")
def evaluate_cmd(seed: int, output: str | None) -> None:
    """Evaluate single vs multi-modal diagnosis accuracy."""
    scenarios = generate_all_scenarios(seed=seed)
    results = run_full_evaluation(scenarios)
    summary = summarize_results(results)

    output_data = {
        "summary": {
            strategy: {k: round(v, 4) for k, v in metrics.items()}
            for strategy, metrics in summary.items()
        },
        "detailed_results": [
            {
                "scenario": r.scenario_name,
                "strategy": r.strategy,
                "root_cause_correct": r.root_cause_correct,
                "predicted": r.predicted_root_cause,
                "actual": r.actual_root_cause,
                "affected_f1": round(r.affected_f1, 4),
                "confidence": round(r.confidence, 4),
            }
            for r in results
        ],
    }

    output_text = json.dumps(output_data, indent=2)

    if output:
        with open(output, "w") as f:
            f.write(output_text)
        logger.info("Evaluation complete, written to %s", output)
    else:
        click.echo(output_text)


if __name__ == "__main__":
    main()
