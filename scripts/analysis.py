"""Recompute steering comparisons from the paper's scores or fresh sweep outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DATA = Path(__file__).parent / "steering_eval/data"
REGION = ["region_delta", "clip_delta", "lpips_out"]
PAIR = ["case_id", "seed"]


def matched(frame: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """Keep cases with one valid score for every arm at all three seeds."""
    if frame.duplicated([*PAIR, *arms]).any():
        raise ValueError("Duplicate case, seed and condition")
    n = 3 * len(frame[arms].drop_duplicates())
    ok = frame[frame.valid & frame.seed.isin([0, 1, 2])]
    return ok[ok.groupby("case_id", observed=True).seed.transform("size") == n].copy()


def estimates(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """Average cases within seeds before computing the sample SD."""
    means = frame.groupby([*keys, "seed"], observed=True)[metrics].mean()
    result = means.groupby(level=keys, observed=True).agg(["mean", "std"])
    result.columns = [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std")]
    result["cases"] = frame.groupby(keys, observed=True).case_id.nunique()
    return result.reset_index()


def paired(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    keys = ["selection", *PAIR]
    left = frame[frame.method == "Contrastive"].set_index(keys)[metrics]
    right = frame[frame.method == "Direct"].set_index(keys)[metrics]
    diff = (left - right).reset_index().assign(method="Contrastive minus Direct")
    return estimates(pd.concat([frame, diff]), ["selection", "method"], metrics)


def best(frame: pd.DataFrame, metric: str, keys: list[str]) -> pd.DataFrame:
    ordered = frame.sort_values([metric, "lpips_out", "rho"], ascending=[False, True, True])
    return ordered.drop_duplicates(keys)


def calibration(frame: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    # The small archive retains the common validity mask across all five SAEs.
    if "complete" not in frame:
        frame = frame[frame.arm == "steer"].copy()
        metrics = [*REGION, "clip_h_delta", "dfn_delta", "mse_out"]
        frame["ok"] = frame.valid & frame[metrics].notna().all(axis=1)
        frame["complete"] = frame.groupby("case_id").ok.transform("sum") == 5 * 2 * 10 * 3
        frame = frame[frame.unit.str.endswith("mean_center_mean__topk")]
    data = frame[frame.complete].copy()
    data["half"] = data.case_id.map(split.set_index("case_id").half)
    curve = (
        data[data.half == "calibration"]
        .groupby(["retrieval", "rho"], observed=True)[["clip_delta", "lpips_out"]]
        .mean()
        .reset_index()
    )
    picked = best(curve, "clip_delta", ["retrieval"])[["retrieval", "rho"]]
    test = data[data.half == "test"]
    fixed = test.merge(picked, on=["retrieval", "rho"]).assign(selection="Calibration-test")
    sweep = best(test, "clip_delta", ["retrieval", *PAIR]).assign(selection="Per-case sweep")
    selected = pd.concat([fixed, sweep])
    selected["method"] = selected.retrieval.str.title()
    return paired(selected, ["dfn_delta", "clip_h_delta"])


def ranks(frame: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    cases = pd.read_parquet(DATA / "retrieval.parquet", columns=["case_id"])
    frame = frame[frame.case_id.isin(cases.case_id)]
    data = matched(frame, ["retrieval", "rho"])
    half = data.case_id.map(split.set_index("case_id").half)
    data["fold"] = (half == "test").astype(int)
    fixed = pd.read_csv(DATA / "global_fixed_strengths.csv")
    fixed = fixed[fixed.unit.str.endswith("mean_center_mean__topk")]
    data["source"] = data.retrieval.str.removesuffix("_last").replace("random", "contrastive")
    chosen = data.merge(fixed.rename(columns={"retrieval": "source", "rho": "fixed"}), on=["source", "fold"])
    selected = pd.concat(
        [
            chosen[np.isclose(chosen.rho, chosen.fixed)].assign(selection="Calibrated"),
            best(data, "region_delta", ["retrieval", *PAIR]).assign(selection="Per-case sweep"),
        ]
    )
    return estimates(selected, ["selection", "retrieval"], ["region_delta", "lpips_out"])


def feature_judgments(frame: pd.DataFrame) -> pd.DataFrame:
    frame["change_shown"] = frame.change_patches >= 9
    frame["object_only"] = (frame.object_patches >= 9) & ~frame.change_shown
    sets = pd.concat([frame.assign(cases="all"), frame[~frame.development].assign(cases="held_out")])
    by_judge = sets.groupby(["cases", "selector", "judge"], observed=True)[["change_shown", "object_only"]].mean()
    parts = []
    for metric in ("change_shown", "object_only"):
        values = by_judge[metric].unstack("judge")
        summary = values.agg(["mean", "std"], axis=1)
        parts.append(pd.concat([values, summary], axis=1).add_prefix(metric + "_"))
    return pd.concat(parts, axis=1).reset_index()


def fluxspace() -> pd.DataFrame:
    curve = pd.read_csv(DATA / "fluxspace.csv").sort_values("strength")
    for metric in REGION:
        curve[metric] = curve[[f"{metric}_seed_{i}" for i in range(3)]].mean(axis=1)
    rows = []
    for method, group in curve.groupby("method"):
        row = {m: np.interp(0.15, group.lpips_out, group[m]) for m in ["region_delta", "clip_delta"]}
        rows.append({"method": method, "lpips_out": 0.15, **row})
    return pd.DataFrame(rows)


def tables(data: Path = DATA, replay: Path | None = None) -> dict[str, pd.DataFrame]:
    from scripts.steering_eval.multi_edit import select
    from scripts.steering_eval.oracle_locality import select_cases

    split = pd.read_csv(DATA / "calibration_test_split.csv")
    dictionaries = pd.read_csv(DATA.parents[2] / "paper/data/dictionary_metrics.csv", keep_default_na=False)
    nitro = dictionaries[
        (dictionaries.model == "Nitro-1-PixArt")
        & (dictionaries.normalization == "None")
        & (dictionaries.sae_family == "TopK")
    ]
    edits = pd.read_parquet(data / "multi_edit.parquet")
    recipes = []
    for path in sorted((DATA.parents[2] / "examples/edits").glob("*.yaml")):
        recipe = yaml.safe_load(path.read_text())
        if len(recipe["edits"]) == 2:
            row = {"case_id": path.stem, "seed": recipe["seed"]}
            for i, edit in enumerate(recipe["edits"], 1):
                for key in ("region", "target", "feature", "rho"):
                    row[f"{key}_{i}"] = edit[key]
            recipes.append(row)
    illustrated = pd.DataFrame(recipes)
    outputs = {
        "illustrated_edits": illustrated.merge(edits, on=["case_id", "seed", "rho_1", "rho_2"], validate="one_to_one"),
        "nitro_depth": nitro[["layer", "eval_ev_raw", "train_active_fraction", "eval_active_fraction"]],
        "locality": select_cases(pd.read_parquet(data / "locality.parquet")),
        "multi_edit": select(edits),
        "calibration": calibration(pd.read_parquet(data / "calibration.parquet"), split),
        "random_features": ranks(pd.read_parquet(data / "rank.parquet"), split),
        "feature_judgments": feature_judgments(pd.read_parquet(data / "feature_judgments.parquet")),
        "fluxspace": fluxspace(),
    }

    def scores(name: str) -> pd.DataFrame:
        if replay is not None and name != "control":
            return pd.read_parquet(replay / name / "scores.parquet")
        return pd.read_parquet(data / f"{name}.parquet")

    for name in ["retrieval", "control", "temporal"]:
        df = scores(name)
        if name == "retrieval":
            df = df[df.sae != "Not applicable"]
        outputs[name] = estimates(
            matched(df, ["method"]), ["method"], REGION if name == "temporal" else REGION + ["dfn_delta"]
        )
    visual = scores("visual")
    for table, pattern in {
        "mask": "SAM|mask",
        "pooling": "Max1|All",
        "evidence_count": "J",
        "crop": "Crop|Weighted",
        "sampling": "Fresh|Random",
    }.items():
        df = visual[visual.method.str.contains(pattern) & visual.method.str.endswith("Contrastive")]
        df = matched(df, ["method"])
        if table == "evidence_count":
            weighted = df[df.method.str.startswith("Weighted")].set_index(PAIR)[REGION]
            uniform = df[df.method.str.startswith("Uniform")].set_index(PAIR)[REGION]
            diff = (weighted - uniform).reset_index().assign(method="Weighted minus uniform")
            df = pd.concat([df, diff])
        outputs[table] = estimates(df, ["method"], REGION)
    df = scores("independent")
    df = matched(df[df.sae == "Mean-center TopK"], ["method", "selection"])
    fixed = pd.read_csv(DATA / "fixed.csv").assign(selection="Fixed 0.30")
    fixed["case_id"] = pd.NA
    outputs["strength"] = paired(pd.concat([df, fixed]), ["region_delta"])
    outputs["strength"].loc[lambda x: x.selection == "Fixed 0.30", "cases"] = np.nan
    all_cases = df
    if replay is not None:
        original = pd.read_parquet(DATA / "independent.parquet")
        df = df[df.case_id.isin(original[original.dfn_delta.notna() & (original.sae == "Mean-center TopK")].case_id)]
    scorers = matched(df.dropna(subset=["dfn_delta", "clip_h_delta"]), ["method", "selection"])
    outputs["scorers"] = paired(scorers, ["clip_delta", "clip_h_delta", "dfn_delta"])
    by_topic = pd.concat(
        [all_cases.assign(topic="All"), all_cases[all_cases.case_id.str.startswith("color-")].assign(topic="Color")]
    )
    outputs["preservation"] = estimates(
        by_topic, ["topic", "selection", "method"], ["lpips_out", "mse_out", "psnr_out"]
    )
    judgments = pd.read_parquet(data / "edit_judgments.parquet")
    keys = ["selection", "method", "judge"]
    judgments = matched(judgments, keys)
    judgments["success"] = judgments.target == 2
    outputs["edit_judgments"] = estimates(judgments, keys, ["success"])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/analysis"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--replay", type=Path, help="Read newly scored edits under this replay root")
    parser.add_argument("--sweep", type=Path, help="Recompute calibration only from a fresh sweep.parquet")
    parser.add_argument("--rank", type=Path, help="Recompute random and mismatched controls from a fresh rank.parquet")
    args = parser.parse_args()
    results = {}
    split = pd.read_csv(DATA / "calibration_test_split.csv")
    if args.sweep:
        results["calibration"] = calibration(pd.read_parquet(args.sweep), split)
    if args.rank:
        results["random_features"] = ranks(pd.read_parquet(args.rank), split)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in (results or tables(args.data, args.replay)).items():
        path = args.out / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"{path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
