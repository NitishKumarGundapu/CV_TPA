from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Flowers102, ImageFolder
from transformers import AutoImageProcessor

from .config import Config, resolve_path


def processor_size(image_processor) -> int:
    size = getattr(image_processor, "size", 224)
    if isinstance(size, dict):
        return int(size.get("height") or size.get("shortest_edge") or 224)
    if getattr(size, "height", None):
        return int(size.height)
    if isinstance(size, (tuple, list)):
        return int(size[0])
    return int(size)


def processor_stats(image_processor) -> tuple[tuple[float, ...], tuple[float, ...]]:
    mean = getattr(image_processor, "image_mean", None) or (0.5, 0.5, 0.5)
    std = getattr(image_processor, "image_std", None) or (0.5, 0.5, 0.5)
    return tuple(float(value) for value in mean), tuple(float(value) for value in std)


def _class_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("?", "")).strip("_")


class Flowers102FewShot(Dataset):
    """Oxford Flowers102 loaded with ``ImageFolder`` from ``data/flowers-102``.

    Expects the ``ImageFolder`` layout
    ``data/flowers-102/{train,val,test}/<class>/*.jpg``. ``shots_per_class``
    subsamples the training split deterministically (the same seed always
    yields the same indices); validation and test always use their complete
    official splits.
    """

    _SPLITS = {"train": "train", "val": "val", "validation": "val", "test": "test"}

    def __init__(
        self,
        root: str,
        split: str = "train",
        shots_per_class: Optional[int] = 10,
        seed: int = 42,
        model_name: str = "google/vit-base-patch16-224",
        image_processor=None,
        augment: bool = False,
    ):
        if split not in self._SPLITS:
            raise ValueError(f"split must be one of {tuple(self._SPLITS)}, got {split!r}")
        if shots_per_class is not None and shots_per_class < 1:
            raise ValueError("shots_per_class must be a positive integer or None")

        self.split = self._SPLITS[split]
        self.dataset = ImageFolder(str(Path(root) / "flowers-102" / self.split))
        canonical = {
            _class_slug(name): index for index, name in enumerate(Flowers102.classes)
        }
        self._label_map = [canonical[name] for name in self.dataset.classes]
        self.image_processor = image_processor or AutoImageProcessor.from_pretrained(model_name)
        self.indices = self._build_indices(shots_per_class, seed)
        self.transform = self._build_augmentation() if augment else None

    def _all_labels(self) -> list[int]:
        return [self._label_map[int(label)] for label in self.dataset.targets]

    def _build_indices(self, shots_per_class: Optional[int], seed: int) -> list[int]:
        if self.split != "train" or shots_per_class is None:
            return list(range(len(self.dataset)))

        by_class: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(self._all_labels()):
            by_class[int(label)].append(index)

        generator = torch.Generator().manual_seed(seed)
        selected: list[int] = []
        for label in sorted(by_class):
            label_indices = by_class[label]
            if len(label_indices) < shots_per_class:
                raise ValueError(
                    f"class {label} only has {len(label_indices)} training images, "
                    f"requested {shots_per_class}"
                )
            order = torch.randperm(len(label_indices), generator=generator).tolist()
            selected.extend(label_indices[position] for position in order[:shots_per_class])
        return sorted(selected)

    def _build_augmentation(self) -> transforms.Compose:
        size = processor_size(self.image_processor)
        mean, std = processor_stats(self.image_processor)
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.75, 1.333)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    @property
    def labels(self) -> list[int]:
        all_labels = self._all_labels()
        return [all_labels[index] for index in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, label = self.dataset[self.indices[index]]
        image = image.convert("RGB")
        if self.transform is not None:
            pixel_values = self.transform(image)
        else:
            pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"][0]
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(self._label_map[int(label)], dtype=torch.long),
        }


class OxfordIIITPetFewShot(Dataset):
    """Oxford-IIIT Pet loaded with ``ImageFolder`` from ``data/oxford_pet``.

    Expects the ``ImageFolder`` layout ``data/oxford_pet/{train,test}/<class>/*.jpg``.
    Training uses the full ``train`` folder unless ``shots_per_class`` is set.
    There is no validation folder, so ``val_fraction`` (default 20%) of each
    class's test images is held out deterministically for validation; the
    remaining test images form the test split.
    """

    _SPLITS = {
        "train": "train",
        "trainval": "train",
        "val": "val",
        "validation": "val",
        "test": "test",
    }

    def __init__(
        self,
        root: str,
        split: str = "train",
        shots_per_class: Optional[int] = 10,
        val_fraction: float = 0.2,
        seed: int = 42,
        model_name: str = "google/vit-base-patch16-224",
        image_processor=None,
        augment: bool = False,
    ):
        if split not in self._SPLITS:
            raise ValueError(f"split must be one of {tuple(self._SPLITS)}, got {split!r}")
        if shots_per_class is not None and shots_per_class < 1:
            raise ValueError("shots_per_class must be a positive integer or None")
        if not 0 < val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")

        self.split = self._SPLITS[split]
        split_dir = "train" if self.split == "train" else "test"
        self.dataset = ImageFolder(str(Path(root) / "oxford_pet" / split_dir))
        self.image_processor = image_processor or AutoImageProcessor.from_pretrained(model_name)
        self.indices = self._build_indices(shots_per_class, val_fraction, seed)
        self.transform = self._build_augmentation() if augment else None

    def _all_labels(self) -> list[int]:
        return [int(label) for label in self.dataset.targets]

    def _build_indices(
        self, shots_per_class: Optional[int], val_fraction: float, seed: int
    ) -> list[int]:
        by_class: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(self._all_labels()):
            by_class[int(label)].append(index)

        generator = torch.Generator().manual_seed(seed)
        if self.split == "train":
            selected: list[int] = []
            for label in sorted(by_class):
                label_indices = by_class[label]
                order = torch.randperm(len(label_indices), generator=generator).tolist()
                pool = [label_indices[position] for position in order]
                if shots_per_class is not None:
                    if len(pool) < shots_per_class:
                        raise ValueError(
                            f"class {label} only has {len(pool)} training images, "
                            f"requested {shots_per_class}"
                        )
                    pool = pool[:shots_per_class]
                selected.extend(pool)
            return sorted(selected)

        validation: list[int] = []
        test: list[int] = []
        for label in sorted(by_class):
            label_indices = by_class[label]
            order = torch.randperm(len(label_indices), generator=generator).tolist()
            val_count = max(1, int(round(val_fraction * len(order))))
            if val_count >= len(order):
                raise ValueError(
                    f"val_fraction={val_fraction} leaves no test images for class {label}"
                )
            validation.extend(label_indices[position] for position in order[:val_count])
            test.extend(label_indices[position] for position in order[val_count:])

        return sorted(validation if self.split == "val" else test)

    def _build_augmentation(self) -> transforms.Compose:
        size = processor_size(self.image_processor)
        mean, std = processor_stats(self.image_processor)
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.75, 1.333)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    @property
    def labels(self) -> list[int]:
        all_labels = self._all_labels()
        return [all_labels[index] for index in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, label = self.dataset[self.indices[index]]
        image = image.convert("RGB")
        if self.transform is not None:
            pixel_values = self.transform(image)
        else:
            pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"][0]
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(int(label), dtype=torch.long),
        }


def build_datasets(cfg: Config):
    root = resolve_path(cfg.data_root)
    processor = AutoImageProcessor.from_pretrained(cfg.model_name)
    common = dict(
        seed=cfg.seed,
        model_name=cfg.model_name,
        image_processor=processor,
    )
    if cfg.dataset == "oxfordiiitpet":
        common["root"] = str(root)
        common["val_fraction"] = cfg.val_fraction
        train = OxfordIIITPetFewShot(
            split="train", shots_per_class=cfg.shots_per_class, augment=True, **common
        )
        train_eval = OxfordIIITPetFewShot(
            split="train", shots_per_class=cfg.shots_per_class, augment=False, **common
        )
        val = OxfordIIITPetFewShot(
            split="val", shots_per_class=None, augment=False, **common
        )
        test = OxfordIIITPetFewShot(
            split="test", shots_per_class=None, augment=False, **common
        )
        return processor, train, train_eval, val, test

    common["root"] = str(root)
    train = Flowers102FewShot(
        split="train", shots_per_class=cfg.shots_per_class, augment=True, **common
    )
    train_eval = Flowers102FewShot(
        split="train", shots_per_class=cfg.shots_per_class, augment=False, **common
    )
    val = Flowers102FewShot(split="val", shots_per_class=None, **common)
    test = Flowers102FewShot(split="test", shots_per_class=None, **common)
    return processor, train, train_eval, val, test


def _loader(dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def build_dataloaders(cfg: Config, train, train_eval, val, test) -> dict[str, DataLoader]:
    return {
        "train": _loader(train, cfg.batch_size, True, cfg.num_workers, cfg.seed),
        "train_eval": _loader(train_eval, cfg.batch_size, False, cfg.num_workers, cfg.seed),
        "val": _loader(val, cfg.batch_size, False, cfg.num_workers, cfg.seed),
        "test": _loader(test, cfg.batch_size, False, cfg.num_workers, cfg.seed),
    }
