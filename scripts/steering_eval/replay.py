"""Regenerate edits using the feature IDs and strengths selected in each comparison."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.analysis import DATA
from scripts.steering_eval.common import BASE_UNIT, image_key, records, write_table

SCHEDULES = {
    "No steering": "none",
    "Early (step 1)": "early",
    "Middle (step 10)": "middle",
    "Late (step 20)": "late",
    "Early window (1-5)": "early_window",
    "Middle window (8-12)": "middle_window",
    "Late window (16-20)": "late_window",
    "All steps (1-20)": "all",
}


def requests(name: str) -> pd.DataFrame:
    frame = pd.read_parquet(DATA / f"{name}.parquet")
    if name != "temporal":
        frame = frame[frame.sae == "Mean-center TopK"]
    rows = frame[["case_id", "seed", "method", "selection", "feature_id", "rho", "sign"]].copy()
    rows = rows.rename(columns={"sign": "direction_sign"})
    rows["unit"] = BASE_UNIT
    rows["environment"] = "sana_teacher_default" if name == "temporal" else "sana_student_default"
    rows["schedule"] = rows.method.map(SCHEDULES) if name == "temporal" else "all"
    rows["mask_id"] = "sam3"
    rows.loc[rows.method.str.startswith("SAM2.1"), "mask_id"] = "sam2"
    rows.loc[rows.method.str.startswith("No mask"), "mask_id"] = "none"
    rows.loc[rows.method.str.startswith("No mask, norm matched"), "mask_id"] = "none_norm_matched"
    rows["image_key"] = [image_key(row) for row in records(rows)]
    return rows


def run(module: str, root: Path, *args: str) -> None:
    subprocess.run([sys.executable, "-m", f"scripts.steering_eval.{module}", "--root", str(root), *args], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["independent", "visual", "retrieval", "temporal"])
    parser.add_argument("--out", type=Path, default=Path("runs/replay"))
    parser.add_argument("--plan", action="store_true", help="Prepare requests without loading the generator.")
    args = parser.parse_args()
    name = args.experiment
    root = args.out / name
    rows = requests(name)
    write_table(root / "cases.parquet", rows)
    jobs = []
    for schedule, group in rows.drop_duplicates("image_key").groupby("schedule"):
        for i in range(0, len(group), 384):
            job = f"{schedule}-{i:05d}"
            jobs.append(job)
            write_table(root / f"tasks/{job}.parquet", group.iloc[i : i + 384])
    print(f"{name}: {len(rows)} conditions, {rows.image_key.nunique()} unique edits, {len(jobs)} batches")
    if args.plan:
        return
    if name == "temporal":
        for action in ("teacher_references", "teacher_masks", "teacher_rms"):
            run("extension_worker", root, "--action", action, "--shards", "1")
    if name == "visual":
        run("extension_worker", root, "--action", "sam2", "--shards", "1")
    scores = []
    for job in jobs:
        run("image_worker", root, "--task", job)
        frame = pd.read_parquet(root / f"metrics/{job}.parquet")
        if name in ("independent", "retrieval"):
            run("extra_evaluators", root, "--task", job)
            extra = pd.read_parquet(root / f"metrics-extra/{job}.parquet")
            frame = frame.merge(extra, on="image_key", validate="one_to_one")
        scores.append(frame)
    result = rows.merge(pd.concat(scores), on=["image_key", "case_id", "seed"], validate="many_to_one")
    result = result.rename(columns={"active_mask": "valid", "intervention_failed": "failed"})
    result["sae"] = "Mean-center TopK"
    write_table(root / "scores.parquet", result)


if __name__ == "__main__":
    main()
