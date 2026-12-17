"""File locations, feature selections and shared image naming for steering experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml

SOURCE = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DSCOPE_DATA_ROOT", "data/sana-layer14"))
CATALOG = Path(os.environ.get("DSCOPE_CATALOG_ROOT", "data/catalog"))
PROMPTS = Path(os.environ.get("DSCOPE_PROMPTS", "data/laion_coco_prompts_500k.jsonl"))
BASE_UNIT = "sana_sprint_0.6b__layer_14__mean_center_mean__topk"
UNITS = [
    "sana_sprint_0.6b__layer_14__" + name
    for name in [
        "mean_center_mean__topk",
        "mean_center_mean__vanilla_l1",
        "mean_center_mean__jumprelu",
        "none__topk",
        "rms__jumprelu",
    ]
]
SIGLIP = "google/siglip2-so400m-patch16-384"
SIGLIP_REVISION = "dd658faac399427308559e2c3ac1e99cbe43845d"


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], frame.to_dict("records"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def write_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def protocol() -> dict[str, Any]:
    return dict(yaml.safe_load((SOURCE / "configs/paper/steering_benchmark/run.yaml").read_text()))


def image_key(row: dict[str, Any]) -> str:
    rho = f"{float(row['rho']):g}".replace(".", "p")
    environment = row.get("environment", "sana_student_default")
    suffix = ""
    if row.get("schedule", "all") != "all":
        suffix += "__" + str(row["schedule"])
    if int(row.get("direction_sign", 1)) < 0:
        suffix += "__negative"
    if pd.notna(row.get("rms_prompts")):
        suffix += f"__rms{int(row['rms_prompts'])}"
    return (
        f"{environment}/{row['unit']}/{row['case_id']}__s{int(row['seed'])}"
        f"__f{int(row['feature_id'])}__r{rho}__{row.get('mask_id', 'sam3')}"
    ) + suffix


def image_path(root: Path, row: dict[str, Any]) -> Path:
    if isinstance(row.get("cached_image"), str) and row["cached_image"]:
        return Path(row["cached_image"])
    unit = str(row["unit"])
    if unit in ("no_intervention", "prompt_rewrite"):
        name = "source.png" if unit == "no_intervention" else "target.png"
        return reference_dir(root, row) / name
    return root / "images" / (image_key(row) + ".png")


def reference_dir(root: Path, row: dict[str, Any]) -> Path:
    seed = int(row["seed"])
    if row.get("environment") == "sana_teacher_default":
        return root / "teacher-references" / str(row["case_id"]) / f"seed{seed}"
    return DATA / f"references/seed-{seed}/references" / str(row["case_id"]) / f"seed{seed}"
