"""Load release-gate configuration from TOML."""

import tomllib
from pathlib import Path

from ml_release_gate_agent.schemas import GateConfig


def load_gate_config(path: Path) -> GateConfig:
    """Read and validate a gate config file.

    Raises:
        FileNotFoundError: the file does not exist.
        tomllib.TOMLDecodeError: the file is not valid TOML.
        pydantic.ValidationError: the TOML does not match GateConfig.
    """
    with path.open("rb") as f:
        data = tomllib.load(f)
    return GateConfig.model_validate(data)
