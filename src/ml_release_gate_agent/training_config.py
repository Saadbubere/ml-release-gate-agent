"""Training configuration, loaded from TOML and validated."""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Data
    data_dir: Path
    split_file: Path
    val_fraction: float = Field(gt=0.0, lt=1.0)
    test_fraction: float = Field(gt=0.0, lt=1.0)
    image_size: int = Field(ge=32)

    # Training
    seed: int
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    pretrained: bool
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    num_workers: int = Field(ge=0, default=0)

    # Tracking
    mlflow_tracking_uri: str = Field(min_length=1)
    mlflow_experiment: str = Field(min_length=1)

    @model_validator(mode="after")
    def _fractions_leave_training_data(self) -> "TrainingConfig":
        if self.val_fraction + self.test_fraction >= 1.0:
            raise ValueError("val_fraction + test_fraction must be < 1")
        return self


def load_training_config(path: Path) -> TrainingConfig:
    """Read and validate a training config file.

    Raises:
        FileNotFoundError, tomllib.TOMLDecodeError, pydantic.ValidationError.
    """
    with path.open("rb") as f:
        return TrainingConfig.model_validate(tomllib.load(f))
