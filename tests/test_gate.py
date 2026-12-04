"""Tests for the release gate.

All metric values here are hand-written test fixtures that exercise rule
logic. They are not model results.
"""

import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ml_release_gate_agent.config import load_gate_config
from ml_release_gate_agent.gate import evaluate
from ml_release_gate_agent.schemas import (
    Decision,
    EvaluationReport,
    GateConfig,
    GateResult,
    RuleResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Forest", "River", "SeaLake"]


def make_report(
    version: str = "v2",
    split: str = "test",
    accuracy: float | None = 0.95,
    macro_f1: float | None = 0.94,
    recall: dict[str, float] | None = None,
) -> EvaluationReport:
    metrics: dict[str, float] = {}
    if accuracy is not None:
        metrics["accuracy"] = accuracy
    if macro_f1 is not None:
        metrics["macro_f1"] = macro_f1
    return EvaluationReport(
        model_version=version,
        dataset_split=split,
        metrics=metrics,
        per_class_recall=recall if recall is not None else dict.fromkeys(CLASSES, 0.9),
    )


def make_config(*rules: dict[str, Any]) -> GateConfig:
    return GateConfig.model_validate({"rules": list(rules)})


THRESHOLD = {
    "id": "min-acc",
    "kind": "threshold",
    "metric": "accuracy",
    "min_value": 0.9,
}
PER_CLASS = {
    "id": "recall-floor",
    "kind": "per_class_recall",
    "min_recall": 0.8,
    "classes": CLASSES,
}
REGRESSION = {
    "id": "no-f1-drop",
    "kind": "regression",
    "metric": "macro_f1",
    "max_drop": 0.01,
}


def only(result: GateResult, rule_id: str) -> RuleResult:
    matches = [r for r in result.results if r.rule_id == rule_id]
    assert len(matches) == 1
    return matches[0]


# --- Decisions ------------------------------------------------------------


def test_passes_when_every_rule_passes() -> None:
    config = make_config(THRESHOLD, PER_CLASS, REGRESSION)
    result = evaluate(make_report(), config, baseline=make_report(version="v1"))

    assert result.decision is Decision.PASS
    assert result.failures == []
    # 1 threshold + 3 classes + 1 regression
    assert len(result.results) == 5
    assert result.baseline_version == "v1"


def test_evaluates_every_rule_even_after_a_failure() -> None:
    config = make_config(THRESHOLD, PER_CLASS)
    report = make_report(
        accuracy=0.5, recall={"Forest": 0.1, "River": 0.9, "SeaLake": 0.2}
    )

    result = evaluate(report, config)

    assert result.decision is Decision.BLOCK
    assert {(r.rule_id, r.class_name) for r in result.failures} == {
        ("min-acc", None),
        ("recall-floor", "Forest"),
        ("recall-floor", "SeaLake"),
    }


def test_result_round_trips_through_json() -> None:
    config = make_config(THRESHOLD, PER_CLASS)
    result = evaluate(make_report(accuracy=0.5), config)

    assert GateResult.model_validate_json(result.model_dump_json()) == result


# --- Threshold rule -------------------------------------------------------


@pytest.mark.parametrize(
    ("accuracy", "passed"),
    [(0.95, True), (0.9, True), (0.8999, False)],
)
def test_threshold_is_inclusive(accuracy: float, passed: bool) -> None:
    result = evaluate(make_report(accuracy=accuracy), make_config(THRESHOLD))

    check = only(result, "min-acc")
    assert check.passed is passed
    assert check.observed == accuracy
    assert check.threshold == 0.9


@pytest.mark.parametrize("bad_value", [None, math.nan, math.inf])
def test_threshold_fails_closed_on_missing_or_non_finite(
    bad_value: float | None,
) -> None:
    result = evaluate(make_report(accuracy=bad_value), make_config(THRESHOLD))

    check = only(result, "min-acc")
    assert result.decision is Decision.BLOCK
    assert check.passed is False
    assert check.observed is None
    assert "accuracy" in check.message


# --- Per-class recall rule ------------------------------------------------


def test_per_class_blocks_one_collapsed_class_despite_high_accuracy() -> None:
    report = make_report(
        accuracy=0.99, recall={"Forest": 0.99, "River": 0.3, "SeaLake": 0.99}
    )

    result = evaluate(report, make_config(THRESHOLD, PER_CLASS))

    assert result.decision is Decision.BLOCK
    [failure] = result.failures
    assert failure.class_name == "River"
    assert failure.observed == 0.3


def test_per_class_fails_closed_on_missing_class() -> None:
    report = make_report(recall={"Forest": 0.9, "River": 0.9})

    result = evaluate(report, make_config(PER_CLASS))

    [failure] = result.failures
    assert failure.class_name == "SeaLake"
    assert "missing" in failure.message


def test_per_class_fails_closed_on_nan_recall() -> None:
    report = make_report(recall={"Forest": 0.9, "River": math.nan, "SeaLake": 0.9})

    result = evaluate(report, make_config(PER_CLASS))

    [failure] = result.failures
    assert failure.class_name == "River"
    assert failure.observed is None


# --- Regression rule ------------------------------------------------------


@pytest.mark.parametrize(
    ("baseline_f1", "candidate_f1", "passed"),
    [
        (0.90, 0.95, True),  # improvement
        (0.92, 0.91, True),  # drop exactly max_drop; float error must not block
        (0.92, 0.905, False),  # drop beyond max_drop
    ],
)
def test_regression_against_baseline(
    baseline_f1: float, candidate_f1: float, passed: bool
) -> None:
    result = evaluate(
        make_report(macro_f1=candidate_f1),
        make_config(REGRESSION),
        baseline=make_report(version="v1", macro_f1=baseline_f1),
    )

    check = only(result, "no-f1-drop")
    assert check.passed is passed
    assert check.threshold == pytest.approx(baseline_f1 - 0.01)


def test_regression_fails_closed_without_baseline() -> None:
    result = evaluate(make_report(), make_config(REGRESSION), baseline=None)

    check = only(result, "no-f1-drop")
    assert check.passed is False
    assert "no baseline" in check.message


def test_regression_fails_closed_on_mismatched_split() -> None:
    result = evaluate(
        make_report(split="test"),
        make_config(REGRESSION),
        baseline=make_report(version="v1", split="validation"),
    )

    check = only(result, "no-f1-drop")
    assert check.passed is False
    assert "not comparable" in check.message


@pytest.mark.parametrize("bad_value", [None, math.nan])
def test_regression_fails_closed_on_bad_baseline_metric(
    bad_value: float | None,
) -> None:
    result = evaluate(
        make_report(),
        make_config(REGRESSION),
        baseline=make_report(version="v1", macro_f1=bad_value),
    )

    check = only(result, "no-f1-drop")
    assert check.passed is False
    assert "baseline" in check.message


def test_regression_fails_closed_on_bad_candidate_metric() -> None:
    result = evaluate(
        make_report(macro_f1=None),
        make_config(REGRESSION),
        baseline=make_report(version="v1"),
    )

    assert only(result, "no-f1-drop").passed is False


# --- Configuration --------------------------------------------------------


@pytest.mark.parametrize(
    "rules",
    [
        [],  # no rules: nothing would be checked
        [THRESHOLD, THRESHOLD],  # duplicate ids
        [{**THRESHOLD, "kind": "vibes"}],  # unknown rule kind
        [{**REGRESSION, "max_drop": -0.1}],  # negative drop
        [{**PER_CLASS, "min_recall": 1.5}],  # recall out of range
        [{**PER_CLASS, "classes": []}],  # no classes
        [{**PER_CLASS, "classes": ["Forest", "Forest"]}],  # duplicate classes
        [{**THRESHOLD, "min_value": math.nan}],  # non-finite threshold
        [{**THRESHOLD, "mni_value": 0.9}],  # typo'd field
    ],
)
def test_invalid_config_is_rejected(rules: list[dict[str, Any]]) -> None:
    with pytest.raises(ValidationError):
        GateConfig.model_validate({"rules": rules})


def test_load_config_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "gate.toml"
    path.write_text(
        "[[rules]]\n"
        'id = "min-acc"\n'
        'kind = "threshold"\n'
        'metric = "accuracy"\n'
        "min_value = 0.9\n"
    )

    config = load_gate_config(path)

    assert config == make_config(THRESHOLD)
    assert config.needs_baseline is False


def test_shipped_config_is_valid() -> None:
    config = load_gate_config(REPO_ROOT / "configs" / "release_gate.toml")

    assert config.needs_baseline is True
    assert len(config.rules) == 4
