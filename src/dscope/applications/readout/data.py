"""Image index, human labels and split checks for the concept readout."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INDEX_COLUMNS = (
    "row_index",
    "image_id",
    "split",
    "subset",
    "scene_id",
    "template_family",
    "prompt",
    "seed",
    "y_prompt",
)
DISCOVERY = "discovery"
TEST = "test"


@dataclass(frozen=True)
class ReadoutImage:
    """One generated image; ``row_index`` is its row in every score tensor."""

    row_index: int
    image_id: str
    split: str
    subset: str
    scene_id: str
    template_family: str
    prompt: str
    seed: int
    y_prompt: int
    image_path: str = ""
    activation_path: str = ""


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_index(path: str | Path) -> list[ReadoutImage]:
    """Load the generation index in score-tensor row order."""
    rows = _read_csv(path)
    if not rows:
        raise ValueError(f"readout index is empty: {path}")
    missing = [column for column in INDEX_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"readout index is missing columns: {missing}")
    images = [
        ReadoutImage(
            row_index=int(row["row_index"]),
            image_id=row["image_id"],
            split=row["split"],
            subset=row["subset"],
            scene_id=row["scene_id"],
            template_family=row["template_family"],
            prompt=row["prompt"],
            seed=int(row["seed"]),
            y_prompt=int(row["y_prompt"]),
            image_path=row.get("image_path", ""),
            activation_path=row.get("activation_path", ""),
        )
        for row in rows
    ]
    if [image.row_index for image in images] != list(range(len(images))):
        raise ValueError("readout index must list row_index 0..N-1 in order")
    if len({image.image_id for image in images}) != len(images):
        raise ValueError("readout index image IDs must be unique")
    if not {image.y_prompt for image in images} <= {0, 1}:
        raise ValueError("y_prompt must be 0 or 1")
    return images


def validate_design(images: Sequence[ReadoutImage], design: Mapping[str, Any]) -> None:
    """Check partition sizes and that discovery and test share no scene or template family."""
    expected_total = int(design["images"])
    if len(images) != expected_total:
        raise ValueError(f"expected {expected_total} images, found {len(images)}")
    for name, partition in dict(design["partitions"]).items():
        count = sum(image.split == partition["split"] and image.subset == partition["subset"] for image in images)
        if count != int(partition["images"]):
            raise ValueError(f"partition {name} has {count} images, expected {partition['images']}")
    discovery = [image for image in images if image.split == DISCOVERY]
    test = [image for image in images if image.split == TEST]
    if len(discovery) + len(test) != len(images):
        raise ValueError(f"every image must belong to the {DISCOVERY} or {TEST} split")
    for field in design.get("disjoint_fields", ("scene_id", "template_family")):
        shared = {getattr(image, field) for image in discovery} & {getattr(image, field) for image in test}
        if shared:
            raise ValueError(f"discovery and test share {field} values: {sorted(shared)}")


@dataclass(frozen=True)
class LabelPolicy:
    """How human image labels are parsed; uncertain labels become NaN."""

    column: str = "y_image"
    positive: str = "1"
    negative: str = "0"
    uncertain: tuple[str, ...] = ("uncertain", "unknown")
    excluded_reason_prefixes: tuple[str, ...] = ("[age_uncertain]",)
    reviewer: str | None = "human"

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LabelPolicy:
        reviewer = config.get("reviewer", "human")
        return cls(
            column=str(config.get("column", "y_image")),
            positive=str(config.get("positive", "1")),
            negative=str(config.get("negative", "0")),
            uncertain=tuple(str(value) for value in config.get("uncertain", ("uncertain", "unknown"))),
            excluded_reason_prefixes=tuple(
                str(value) for value in config.get("excluded_reason_prefixes", ("[age_uncertain]",))
            ),
            reviewer=None if reviewer is None else str(reviewer),
        )


def load_labels(
    path: str | Path,
    images: Sequence[ReadoutImage],
    policy: LabelPolicy,
    *,
    required: Iterable[str] | None = None,
) -> dict[str, float]:
    """Return ``1.0``/``0.0`` per labeled image and ``NaN`` for excluded labels.

    Every ID in ``required`` (default: all images) must carry a completed label;
    a blank label means unreviewed and is an error, never a negative.
    """
    known = {image.image_id for image in images}
    needed = known if required is None else set(required)
    records = _read_csv(path)
    ids = [record["image_id"] for record in records]
    if len(ids) != len(set(ids)) or set(ids) - known:
        raise ValueError("label IDs must be unique and belong to the readout index")
    if needed - set(ids):
        raise ValueError(f"human labels are incomplete: {len(needed - set(ids))} required images are missing")
    labels: dict[str, float] = {}
    for record in records:
        value = record.get(policy.column, "").strip().lower()
        if value not in {policy.positive, policy.negative, *policy.uncertain}:
            if record["image_id"] in needed:
                raise ValueError(f"label for {record['image_id']} is blank or invalid: {value!r}")
            continue
        if policy.reviewer is not None and record.get("reviewer", policy.reviewer).strip().lower() != policy.reviewer:
            raise ValueError(f"label for {record['image_id']} was not produced by reviewer {policy.reviewer!r}")
        reason = record.get("reason", "")
        excluded = value in policy.uncertain or reason.startswith(policy.excluded_reason_prefixes)
        labels[record["image_id"]] = math.nan if excluded else float(value == policy.positive)
    return labels
