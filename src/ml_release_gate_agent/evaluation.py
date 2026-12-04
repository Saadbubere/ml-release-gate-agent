"""Turn model predictions into an EvaluationReport for the gate.

`compute_report` is pure (arrays in, report out) so the metric definitions are
tested without a model or dataset.
"""

from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn

from ml_release_gate_agent.schemas import EvaluationReport

IntArray = npt.NDArray[np.int64]


def compute_report(
    y_true: IntArray,
    y_pred: IntArray,
    class_names: Sequence[str],
    model_version: str,
    dataset_split: str,
) -> EvaluationReport:
    """Accuracy, macro F1 and per-class recall.

    A class with no true samples gets recall NaN (undefined), not 0 or 1, so the
    gate's per-class rule fails closed instead of guessing.
    """
    if len(y_true) == 0:
        raise ValueError("cannot evaluate on an empty set")
    labels = list(range(len(class_names)))
    recalls = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=np.nan
    )
    macro_f1 = f1_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0.0
    )
    return EvaluationReport(
        model_version=model_version,
        dataset_split=dataset_split,
        metrics={
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(macro_f1),
        },
        per_class_recall={
            name: float(r) for name, r in zip(class_names, recalls, strict=True)
        },
    )


def predict(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[IntArray, IntArray]:
    """Run the model over batches; return (y_true, y_pred)."""
    y_true, y_pred, _ = _run(model, batches, device, loss_fn=None)
    return y_true, y_pred


def predict_with_loss(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    loss_fn: nn.Module,
) -> tuple[IntArray, IntArray, float]:
    """Like `predict`, plus the mean loss per sample, in the same single pass.

    `loss_fn` must use mean reduction (the nn.CrossEntropyLoss default); each
    batch is weighted by its size so a smaller last batch is not over-counted.
    """
    y_true, y_pred, loss = _run(model, batches, device, loss_fn)
    assert loss is not None  # always set when loss_fn is given
    return y_true, y_pred, loss


@torch.no_grad()
def _run(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    loss_fn: nn.Module | None,
) -> tuple[IntArray, IntArray, float | None]:
    model.eval()
    trues: list[IntArray] = []
    preds: list[IntArray] = []
    loss_sum = 0.0
    for images, targets in batches:
        logits = model(images.to(device))
        if loss_fn is not None:
            batch_loss = loss_fn(logits, targets.to(device))
            loss_sum += float(batch_loss.item()) * len(targets)
        preds.append(logits.argmax(dim=1).cpu().numpy().astype(np.int64))
        trues.append(targets.numpy().astype(np.int64))
    if not trues:
        raise ValueError("no batches to evaluate")
    y_true = np.concatenate(trues)
    mean_loss = loss_sum / len(y_true) if loss_fn is not None else None
    return y_true, np.concatenate(preds), mean_loss
