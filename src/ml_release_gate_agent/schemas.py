"""Typed contracts for the release gate: inputs, rules and results.

These models are the boundary between components: training produces an
EvaluationReport, the gate turns it into a GateResult, and the agent only ever
reads GateResults. All models are immutable and reject unknown fields.
"""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Input ----------------------------------------------------------------


class EvaluationReport(_Frozen):
    """Metrics for one model version, evaluated on one dataset split.

    Values are deliberately not range-checked here: a NaN or missing metric
    must still produce a report so the gate can fail closed with a reason,
    instead of the pipeline crashing before a decision exists.

    NaN is written to JSON as `NaN` (not `null`) so a saved report reloads
    with the same values and the gate still sees, and blocks on, the NaN.
    """

    model_config = ConfigDict(ser_json_inf_nan="constants")

    model_version: str = Field(min_length=1)
    dataset_split: str = Field(min_length=1)
    metrics: dict[str, float]
    per_class_recall: dict[str, float]


# --- Rules (configuration) ------------------------------------------------

_FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
_Fraction = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class ThresholdRule(_Frozen):
    """An overall metric must be at least `min_value`."""

    kind: Literal["threshold"]
    id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    min_value: _FiniteFloat


class PerClassRecallRule(_Frozen):
    """Every listed class must have recall of at least `min_recall`.

    Classes are listed explicitly so a class missing from the report is
    detected and blocks, rather than being silently skipped.
    """

    kind: Literal["per_class_recall"]
    id: str = Field(min_length=1)
    min_recall: _Fraction
    classes: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _classes_unique(self) -> "PerClassRecallRule":
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"rule {self.id!r}: classes must be unique")
        return self


class RegressionRule(_Frozen):
    """A metric must not drop by more than `max_drop` versus the baseline."""

    kind: Literal["regression"]
    id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    max_drop: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


Rule = Annotated[
    ThresholdRule | PerClassRecallRule | RegressionRule,
    Field(discriminator="kind"),
]


class GateConfig(_Frozen):
    rules: list[Rule] = Field(min_length=1)

    @model_validator(mode="after")
    def _rule_ids_unique(self) -> "GateConfig":
        ids = [rule.id for rule in self.rules]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate rule ids: {duplicates}")
        return self

    @property
    def needs_baseline(self) -> bool:
        return any(isinstance(rule, RegressionRule) for rule in self.rules)


# --- Output ---------------------------------------------------------------


class Decision(StrEnum):
    PASS = "PASS"
    BLOCK = "BLOCK"


class RuleResult(_Frozen):
    """Outcome of one check. Per-class rules emit one result per class.

    `observed` and `threshold` are None when the value was missing or not
    finite; `message` then says why the check failed.
    """

    rule_id: str
    kind: str
    metric: str
    class_name: str | None = None
    observed: float | None
    threshold: float | None
    passed: bool
    message: str


class GateResult(_Frozen):
    model_version: str
    dataset_split: str
    baseline_version: str | None
    decision: Decision
    results: list[RuleResult]

    @property
    def failures(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed]
