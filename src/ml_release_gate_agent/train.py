"""Training loop and MLflow logging.

One run = train for a fixed number of epochs, evaluate on the fixed test
split, and log params, per-epoch metrics, the EvaluationReport and the
weights to MLflow. The report's model_version is the MLflow run id, so every
number the gate sees points back to a concrete run.
"""

import logging
import math
import random
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch import nn

from ml_release_gate_agent.data import build_loaders, load_split
from ml_release_gate_agent.evaluation import (
    compute_report,
    predict,
    predict_with_loss,
)
from ml_release_gate_agent.model import build_model
from ml_release_gate_agent.schemas import EvaluationReport
from ml_release_gate_agent.training_config import TrainingConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingOutcome:
    run_id: str
    report: EvaluationReport


def resolve_device(preference: str) -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed every RNG we use. GPU kernels (MPS/CUDA) can still be
    non-deterministic, so reruns are close but not guaranteed bit-identical."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """One pass over the training data; returns the mean of batch losses.

    Measured with augmentation on and weights changing during the epoch, so it
    is not directly comparable to val_loss (per-sample mean, eval mode).

    Raises:
        RuntimeError: the loss became NaN/inf (diverged), or there was no data.
    """
    model.train()
    total, count = 0.0, 0
    for images, targets in batches:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), targets)
        value = float(loss.item())
        if not math.isfinite(value):
            raise RuntimeError(f"training diverged: loss is {value}")
        loss.backward()
        optimizer.step()
        total += value
        count += 1
    if count == 0:
        raise RuntimeError("training loader produced no batches")
    return total / count


def run_training(config: TrainingConfig) -> TrainingOutcome:
    if not config.split_file.exists():
        raise FileNotFoundError(
            f"split file {config.split_file} not found; run `make-split` first"
        )
    split = load_split(config.split_file)
    set_seed(config.seed)
    device = resolve_device(config.device)
    train_loader, val_loader, test_loader = build_loaders(
        config.data_dir,
        split,
        config.image_size,
        config.batch_size,
        config.num_workers,
    )

    model = build_model(len(split.classes), config.pretrained).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment)
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run %s on device %s", run_id, device)
        mlflow.log_params(config.model_dump(mode="json"))
        mlflow.set_tags(
            {
                "split_hash": split.split_hash,
                "dataset_fingerprint": split.dataset_fingerprint,
                "device": str(device),
            }
        )

        for epoch in range(1, config.epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, optimizer, loss_fn, device
            )
            y_true, y_pred, val_loss = predict_with_loss(
                model, val_loader, device, loss_fn
            )
            val = compute_report(
                y_true, y_pred, split.classes, run_id, split.split_name("val")
            )
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val.metrics["accuracy"],
                    "val_macro_f1": val.metrics["macro_f1"],
                },
                step=epoch,
            )
            logger.info(
                "epoch %d/%d train_loss=%.4f val_loss=%.4f "
                "val_accuracy=%.4f val_macro_f1=%.4f",
                epoch,
                config.epochs,
                train_loss,
                val_loss,
                val.metrics["accuracy"],
                val.metrics["macro_f1"],
            )

        y_true, y_pred = predict(model, test_loader, device)
        report = compute_report(
            y_true, y_pred, split.classes, run_id, split.split_name("test")
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in report.metrics.items()})
        mlflow.log_metrics(
            {f"test_recall_{k}": v for k, v in report.per_class_recall.items()}
        )
        mlflow.log_text(report.model_dump_json(indent=2), "evaluation_report.json")
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "state_dict.pt"
            torch.save(model.state_dict(), weights)
            mlflow.log_artifact(str(weights), artifact_path="model")

    return TrainingOutcome(run_id=run_id, report=report)
