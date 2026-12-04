"""Command-line entry point.

Heavy imports (torch, torchvision, mlflow) happen inside the command
functions so `--help` and the gate stay fast.
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger("ml_release_gate_agent")


def _make_split(args: argparse.Namespace) -> int:
    from ml_release_gate_agent.data import (
        fingerprint_of,
        load_eurosat,
        make_split,
        save_split,
    )
    from ml_release_gate_agent.training_config import load_training_config

    config = load_training_config(args.config)
    if config.split_file.exists() and not args.force:
        logger.error(
            "%s already exists. Replacing it changes the test set and makes "
            "every existing baseline incomparable; pass --force if you mean it.",
            config.split_file,
        )
        return 1
    dataset = load_eurosat(config.data_dir, download=True)
    split = make_split(
        targets=dataset.targets,
        classes=dataset.classes,
        fingerprint=fingerprint_of(dataset),
        val_fraction=config.val_fraction,
        test_fraction=config.test_fraction,
        seed=config.seed,
    )
    save_split(split, config.split_file)
    logger.info(
        "wrote %s (hash %s): train=%d val=%d test=%d",
        config.split_file,
        split.split_hash,
        len(split.train),
        len(split.val),
        len(split.test),
    )
    return 0


def _train(args: argparse.Namespace) -> int:
    from ml_release_gate_agent.train import run_training
    from ml_release_gate_agent.training_config import load_training_config

    outcome = run_training(load_training_config(args.config))
    print(outcome.report.model_dump_json(indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-release-gate-agent",
        description="Train and evaluate EuroSAT classifiers for the release gate.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    split = commands.add_parser(
        "make-split", help="download EuroSAT and create the fixed split file"
    )
    split.add_argument("--config", type=Path, default=Path("configs/train.toml"))
    split.add_argument("--force", action="store_true", help="overwrite the split file")
    split.set_defaults(handler=_make_split)

    train = commands.add_parser(
        "train", help="train, evaluate on the test split, log to MLflow"
    )
    train.add_argument("--config", type=Path, default=Path("configs/train.toml"))
    train.set_defaults(handler=_train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    result: int = args.handler(args)
    return result
