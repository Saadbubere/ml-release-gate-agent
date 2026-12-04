"""Deterministic release gate: plain rules, no LLM, no I/O.

Every rule is evaluated (no early exit) so a BLOCK carries all of its reasons.
Anything the gate cannot verify (missing or non-finite values, no baseline,
mismatched baseline split) fails that check: the gate fails closed.
"""

import math
from typing import assert_never

from ml_release_gate_agent.schemas import (
    Decision,
    EvaluationReport,
    GateConfig,
    GateResult,
    PerClassRecallRule,
    RegressionRule,
    RuleResult,
    ThresholdRule,
)

# Absorbs float representation error at exact boundaries, e.g.
# 0.92 - 0.91 == 0.010000000000000009, which must not exceed max_drop=0.01.
_TOLERANCE = 1e-9


def evaluate(
    report: EvaluationReport,
    config: GateConfig,
    baseline: EvaluationReport | None = None,
) -> GateResult:
    results: list[RuleResult] = []
    for rule in config.rules:
        match rule:
            case ThresholdRule():
                results.append(_check_threshold(rule, report))
            case PerClassRecallRule():
                results.extend(_check_per_class_recall(rule, report))
            case RegressionRule():
                results.append(_check_regression(rule, report, baseline))
            case _:
                # mypy errors here if a Rule type is unhandled; never skip silently.
                assert_never(rule)

    passed = bool(results) and all(r.passed for r in results)
    return GateResult(
        model_version=report.model_version,
        dataset_split=report.dataset_split,
        baseline_version=baseline.model_version if baseline else None,
        decision=Decision.PASS if passed else Decision.BLOCK,
        results=results,
    )


def _finite(value: float | None) -> float | None:
    """Return the value if it is a usable number, else None."""
    if value is None or not math.isfinite(value):
        return None
    return value


def _describe_unusable(name: str, raw: float | None) -> str:
    if raw is None:
        return f"{name} is missing"
    return f"{name} is not a finite number ({raw})"


def _check_threshold(rule: ThresholdRule, report: EvaluationReport) -> RuleResult:
    raw = report.metrics.get(rule.metric)
    observed = _finite(raw)
    if observed is None:
        return RuleResult(
            rule_id=rule.id,
            kind=rule.kind,
            metric=rule.metric,
            observed=None,
            threshold=rule.min_value,
            passed=False,
            message=_describe_unusable(f"metric {rule.metric!r}", raw),
        )
    passed = observed >= rule.min_value - _TOLERANCE
    relation = ">=" if passed else "<"
    return RuleResult(
        rule_id=rule.id,
        kind=rule.kind,
        metric=rule.metric,
        observed=observed,
        threshold=rule.min_value,
        passed=passed,
        message=f"{rule.metric} {observed:.4f} {relation} minimum {rule.min_value:.4f}",
    )


def _check_per_class_recall(
    rule: PerClassRecallRule, report: EvaluationReport
) -> list[RuleResult]:
    results: list[RuleResult] = []
    for class_name in rule.classes:
        raw = report.per_class_recall.get(class_name)
        observed = _finite(raw)
        if observed is None:
            passed = False
            message = _describe_unusable(f"recall for class {class_name!r}", raw)
        else:
            passed = observed >= rule.min_recall - _TOLERANCE
            relation = ">=" if passed else "<"
            message = (
                f"recall for {class_name} {observed:.4f} {relation} "
                f"minimum {rule.min_recall:.4f}"
            )
        results.append(
            RuleResult(
                rule_id=rule.id,
                kind=rule.kind,
                metric="recall",
                class_name=class_name,
                observed=observed,
                threshold=rule.min_recall,
                passed=passed,
                message=message,
            )
        )
    return results


def _check_regression(
    rule: RegressionRule,
    report: EvaluationReport,
    baseline: EvaluationReport | None,
) -> RuleResult:
    def fail(message: str, observed: float | None = None) -> RuleResult:
        return RuleResult(
            rule_id=rule.id,
            kind=rule.kind,
            metric=rule.metric,
            observed=observed,
            threshold=None,
            passed=False,
            message=message,
        )

    raw = report.metrics.get(rule.metric)
    observed = _finite(raw)
    if observed is None:
        return fail(_describe_unusable(f"metric {rule.metric!r}", raw))
    if baseline is None:
        return fail(
            "no baseline provided; regression rules need one "
            "(use a config without regression rules for a first release)",
            observed,
        )
    if baseline.dataset_split != report.dataset_split:
        return fail(
            f"baseline was evaluated on split {baseline.dataset_split!r}, "
            f"candidate on {report.dataset_split!r}; results are not comparable",
            observed,
        )
    baseline_raw = baseline.metrics.get(rule.metric)
    baseline_value = _finite(baseline_raw)
    if baseline_value is None:
        return fail(
            _describe_unusable(f"baseline metric {rule.metric!r}", baseline_raw),
            observed,
        )

    floor = baseline_value - rule.max_drop
    drop = baseline_value - observed
    passed = drop <= rule.max_drop + _TOLERANCE
    verdict = "within" if passed else "exceeds"
    return RuleResult(
        rule_id=rule.id,
        kind=rule.kind,
        metric=rule.metric,
        observed=observed,
        threshold=floor,
        passed=passed,
        message=(
            f"{rule.metric} {observed:.4f} vs baseline {baseline.model_version} "
            f"{baseline_value:.4f}: drop {drop:.4f} {verdict} "
            f"allowed {rule.max_drop:.4f}"
        ),
    )
