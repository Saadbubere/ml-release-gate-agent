"""EuroSAT loading and the fixed, versioned train/val/test split.

The split is created once, saved to a JSON file committed to git, and
identified by a content hash. Every run loads the same file, so "test" means
the same images for a candidate and its baseline; the gate's regression rule
depends on that.
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import EuroSAT

# ImageNet statistics: the pretrained ResNet weights expect inputs normalised this way.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class SplitMismatchError(RuntimeError):
    """The saved split does not match the dataset on disk."""


class DatasetSplit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    classes: list[str]
    num_samples: int
    dataset_fingerprint: str
    seed: int
    train: list[int]
    val: list[int]
    test: list[int]

    @property
    def split_hash(self) -> str:
        """Short, stable identifier of this exact split (content hash)."""
        canonical = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(canonical).hexdigest()[:12]

    def split_name(self, part: str) -> str:
        """Name used in EvaluationReport.dataset_split, e.g. 'test@3f9c2a1b7d04'."""
        return f"{part}@{self.split_hash}"


def dataset_fingerprint(relative_paths: Sequence[str]) -> str:
    """Hash of the ordered file list, so a reordered or changed dataset is caught."""
    digest = hashlib.sha256("\n".join(relative_paths).encode()).hexdigest()
    return digest[:16]


def make_split(
    targets: Sequence[int],
    classes: Sequence[str],
    fingerprint: str,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> DatasetSplit:
    """Stratified train/val/test split: every class keeps its proportion."""
    indices = np.arange(len(targets))
    labels = np.asarray(targets)
    train_val, test = train_test_split(
        indices,
        test_size=test_fraction,
        stratify=labels,
        random_state=seed,
    )
    # val_fraction is relative to the whole dataset, not to what is left.
    relative_val = val_fraction / (1.0 - test_fraction)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=labels[train_val],
        random_state=seed,
    )
    return DatasetSplit(
        classes=list(classes),
        num_samples=len(targets),
        dataset_fingerprint=fingerprint,
        seed=seed,
        train=sorted(int(i) for i in train),
        val=sorted(int(i) for i in val),
        test=sorted(int(i) for i in test),
    )


def save_split(split: DatasetSplit, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(split.model_dump_json() + "\n")


def load_split(path: Path) -> DatasetSplit:
    return DatasetSplit.model_validate_json(path.read_text())


def verify_split(
    split: DatasetSplit, classes: Sequence[str], num_samples: int, fingerprint: str
) -> None:
    """Fail loudly if the split was made for a different dataset."""
    problems: list[str] = []
    if list(classes) != split.classes:
        problems.append(f"classes differ: {list(classes)} vs {split.classes}")
    if num_samples != split.num_samples:
        problems.append(f"sample count differs: {num_samples} vs {split.num_samples}")
    if fingerprint != split.dataset_fingerprint:
        problems.append("file list fingerprint differs")
    if problems:
        raise SplitMismatchError("; ".join(problems))


# --- torchvision glue (needs the dataset on disk) ---------------------------


def load_eurosat(data_dir: Path, download: bool, transform: object = None) -> EuroSAT:
    return EuroSAT(root=str(data_dir), transform=transform, download=download)


def fingerprint_of(dataset: EuroSAT) -> str:
    root = Path(dataset.root)
    return dataset_fingerprint(
        [Path(path).relative_to(root).as_posix() for path, _ in dataset.samples]
    )


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    steps: list[object] = [transforms.Resize(image_size)]
    if train:
        # Satellite tiles have no canonical orientation, so flips are label-safe.
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def build_loaders(
    data_dir: Path,
    split: DatasetSplit,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader[object], DataLoader[object], DataLoader[object]]:
    """Train/val/test loaders over the saved split. Verifies the split first."""
    train_ds = load_eurosat(data_dir, False, build_transforms(image_size, train=True))
    eval_ds = load_eurosat(data_dir, False, build_transforms(image_size, train=False))
    verify_split(split, train_ds.classes, len(train_ds), fingerprint_of(train_ds))

    def loader(ds: EuroSAT, indices: list[int], shuffle: bool) -> DataLoader[object]:
        return DataLoader(
            Subset(ds, indices),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )

    return (
        loader(train_ds, split.train, shuffle=True),
        loader(eval_ds, split.val, shuffle=False),
        loader(eval_ds, split.test, shuffle=False),
    )
