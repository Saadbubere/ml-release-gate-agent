"""Tests for data splitting, evaluation, model and training loop.

None of these download data: they use small synthetic labels and random
tensors to test the logic. Values here are fixtures, not model results.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_release_gate_agent.config import load_gate_config
from ml_release_gate_agent.data import (
    DatasetSplit,
    SplitMismatchError,
    dataset_fingerprint,
    load_split,
    make_split,
    save_split,
    verify_split,
)
from ml_release_gate_agent.evaluation import (
    compute_report,
    predict,
    predict_with_loss,
)
from ml_release_gate_agent.gate import evaluate
from ml_release_gate_agent.model import build_model
from ml_release_gate_agent.schemas import Decision, EvaluationReport
from ml_release_gate_agent.train import train_one_epoch
from ml_release_gate_agent.training_config import load_training_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["A", "B", "C"]


def synthetic_split(seed: int = 0) -> DatasetSplit:
    targets = [i % 3 for i in range(300)]  # 100 per class
    return make_split(targets, CLASSES, "fp", 0.2, 0.2, seed)


# --- Split ----------------------------------------------------------------


def test_split_is_disjoint_and_complete() -> None:
    split = synthetic_split()
    parts = [set(split.train), set(split.val), set(split.test)]

    assert sum(len(p) for p in parts) == 300
    assert set().union(*parts) == set(range(300))
    assert len(split.test) == 60
    assert len(split.val) == 60


def test_split_is_stratified() -> None:
    split = synthetic_split()

    for part in (split.train, split.val, split.test):
        counts = np.bincount([i % 3 for i in part], minlength=3)
        assert counts.max() - counts.min() <= 1


def test_split_is_deterministic_and_seed_sensitive() -> None:
    assert synthetic_split(seed=1) == synthetic_split(seed=1)
    assert synthetic_split(seed=1).split_hash == synthetic_split(seed=1).split_hash
    assert synthetic_split(seed=1).test != synthetic_split(seed=2).test
    assert synthetic_split(seed=1).split_hash != synthetic_split(seed=2).split_hash


def test_split_round_trips_through_file(tmp_path: Path) -> None:
    split = synthetic_split()
    path = tmp_path / "nested" / "split.json"

    save_split(split, path)

    loaded = load_split(path)
    assert loaded == split
    assert loaded.split_hash == split.split_hash
    assert loaded.split_name("test") == f"test@{split.split_hash}"


def test_verify_split_accepts_matching_dataset() -> None:
    verify_split(synthetic_split(), CLASSES, 300, "fp")


@pytest.mark.parametrize(
    ("classes", "num_samples", "fingerprint", "expected"),
    [
        (["A", "B", "X"], 300, "fp", "classes differ"),
        (CLASSES, 299, "fp", "sample count differs"),
        (CLASSES, 300, "other", "fingerprint differs"),
    ],
)
def test_verify_split_rejects_different_dataset(
    classes: list[str], num_samples: int, fingerprint: str, expected: str
) -> None:
    with pytest.raises(SplitMismatchError, match=expected):
        verify_split(synthetic_split(), classes, num_samples, fingerprint)


def test_fingerprint_depends_on_order() -> None:
    assert dataset_fingerprint(["a.jpg", "b.jpg"]) != dataset_fingerprint(
        ["b.jpg", "a.jpg"]
    )


# --- Evaluation -----------------------------------------------------------


def test_compute_report_metrics() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 0, 2, 2], dtype=np.int64)

    report = compute_report(y_true, y_pred, CLASSES, "run1", "test@abc")

    assert report.metrics["accuracy"] == pytest.approx(5 / 6)
    # F1: A = 2*(2/3*1)/(2/3+1) = 0.8, B = 2*(1*0.5)/1.5 = 2/3, C = 1
    assert report.metrics["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 1.0) / 3)
    assert report.per_class_recall == pytest.approx({"A": 1.0, "B": 0.5, "C": 1.0})
    assert report.model_version == "run1"
    assert report.dataset_split == "test@abc"


def test_class_absent_from_eval_set_gets_nan_recall_and_gate_blocks() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)  # no class C
    y_pred = np.array([0, 0, 1, 1], dtype=np.int64)
    report = compute_report(y_true, y_pred, CLASSES, "run1", "test@abc")

    assert math.isnan(report.per_class_recall["C"])

    config = load_gate_config(REPO_ROOT / "configs" / "release_gate.toml")
    config = config.model_copy(
        update={"rules": [r for r in config.rules if r.kind == "per_class_recall"]}
    )
    rule = config.rules[0]
    config = config.model_copy(
        update={"rules": [rule.model_copy(update={"classes": CLASSES})]}
    )
    result = evaluate(report, config)

    assert result.decision is Decision.BLOCK
    assert [f.class_name for f in result.failures] == ["C"]


def test_report_with_nan_survives_json_round_trip() -> None:
    report = EvaluationReport(
        model_version="run1",
        dataset_split="test@abc",
        metrics={"accuracy": 0.9},
        per_class_recall={"A": math.nan},
    )

    reloaded = EvaluationReport.model_validate_json(report.model_dump_json())

    assert math.isnan(reloaded.per_class_recall["A"])


def test_compute_report_rejects_empty_input() -> None:
    empty = np.array([], dtype=np.int64)
    with pytest.raises(ValueError, match="empty"):
        compute_report(empty, empty, CLASSES, "run1", "test@abc")


# --- Model and training loop ----------------------------------------------


def random_batches(n: int = 16) -> DataLoader[tuple[torch.Tensor, ...]]:
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(n, 3, 64, 64, generator=generator)
    targets = torch.randint(0, 3, (n,), generator=generator)
    return DataLoader(TensorDataset(images, targets), batch_size=8)


def test_model_outputs_one_logit_per_class() -> None:
    model = build_model(num_classes=10, pretrained=False)

    logits = model(torch.randn(2, 3, 64, 64))

    assert logits.shape == (2, 10)


def test_train_one_epoch_and_predict() -> None:
    torch.manual_seed(0)
    model = build_model(num_classes=3, pretrained=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    device = torch.device("cpu")

    loss = train_one_epoch(
        model, random_batches(), optimizer, nn.CrossEntropyLoss(), device
    )
    y_true, y_pred = predict(model, random_batches(), device)

    assert math.isfinite(loss) and loss > 0
    assert y_true.shape == y_pred.shape == (16,)
    assert set(y_pred.tolist()) <= {0, 1, 2}


def test_predict_with_loss_is_exact_per_sample_mean() -> None:
    # 13 samples in batches of 8 -> sizes 8 and 5; a plain mean of the two
    # batch losses would over-weight the 5 samples in the last batch.
    torch.manual_seed(0)
    model = build_model(num_classes=3, pretrained=False)
    loader = random_batches(n=13)
    device = torch.device("cpu")
    images, targets = next(iter(DataLoader(loader.dataset, batch_size=13)))

    y_true, y_pred, loss = predict_with_loss(
        model, loader, device, nn.CrossEntropyLoss()
    )

    with torch.no_grad():
        model.eval()
        expected = float(nn.CrossEntropyLoss()(model(images), targets))
    assert loss == pytest.approx(expected, rel=1e-5)
    plain_true, plain_pred = predict(model, loader, device)
    assert np.array_equal(y_true, plain_true)
    assert np.array_equal(y_pred, plain_pred)


def test_train_one_epoch_fails_loudly_on_divergence() -> None:
    model = build_model(num_classes=3, pretrained=False)
    head = model.fc
    assert isinstance(head, nn.Linear)
    with torch.no_grad():
        head.weight.fill_(math.nan)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    with pytest.raises(RuntimeError, match="diverged"):
        train_one_epoch(
            model,
            random_batches(),
            optimizer,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )


# --- Training config ------------------------------------------------------


def test_shipped_training_config_is_valid() -> None:
    config = load_training_config(REPO_ROOT / "configs" / "train.toml")

    assert config.split_file == Path("splits/eurosat.json")
    assert config.val_fraction + config.test_fraction < 1


def test_training_config_rejects_fractions_leaving_no_training_data(
    tmp_path: Path,
) -> None:
    text = (REPO_ROOT / "configs" / "train.toml").read_text()
    path = tmp_path / "train.toml"
    path.write_text(text.replace("test_fraction = 0.15", "test_fraction = 0.9"))

    with pytest.raises(ValidationError, match="must be < 1"):
        load_training_config(path)
