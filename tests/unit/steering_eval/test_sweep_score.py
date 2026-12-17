from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from scripts.steering_eval.common import BASE_UNIT
from scripts.steering_eval.masked_attention import (
    AttentionMaskController,
    MaskedSanaLinearAttnProcessor,
    block_is_masked,
)
from scripts.steering_eval.sweep_score import (
    chunk_stream,
    load_tables,
    pixel_metrics,
    plan_case,
    raw_decoder_rows,
    rows_per_case,
)
from scripts.steering_eval.sweep_support import (
    REGION_NAMES,
    STRENGTHS,
    claim_path,
    distance_to_mask,
    make_shards,
    next_claim,
    pending_shards,
    release,
    shard_output,
    spatial_regions,
    token_footprint,
    try_claim,
)

from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.steering.masks import mask_image_to_token_mask
from dscope.steering.strength import (
    build_batched_relative_l2_decoder_delta,
    build_batched_relative_l2_raw_direction_delta,
)

diffusers = pytest.importorskip("diffusers")
from diffusers.models.attention_processor import Attention, SanaLinearAttnProcessor2_0  # noqa: E402


def sana_attention(seed: int = 0, dtype: torch.dtype = torch.float32) -> Attention:
    torch.manual_seed(seed)
    attn = Attention(
        query_dim=64,
        heads=4,
        dim_head=16,
        kv_heads=4,
        qk_norm="rms_norm_across_heads",
        bias=True,
        cross_attention_dim=None,
        processor=SanaLinearAttnProcessor2_0(),
    )
    for parameter in attn.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return attn.to(dtype).train(False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_masked_processor_is_bit_exact_without_region(dtype: torch.dtype) -> None:
    attn = sana_attention(dtype=dtype)
    x = torch.randn(3, 64, 64, dtype=dtype)
    stock = SanaLinearAttnProcessor2_0()(attn, x)
    masked = MaskedSanaLinearAttnProcessor()
    assert torch.equal(masked(attn, x), stock)
    masked.region = torch.zeros(3, 64, dtype=torch.bool)  # explicit all-False mask takes the masked branch
    assert torch.equal(masked(attn, x), stock)
    mixed = torch.zeros(3, 64, dtype=torch.bool)
    mixed[1, 10:30] = True  # rows 0 and 2 have no region inside a masked batch
    masked.region = mixed
    out = masked(attn, x)
    assert torch.equal(out[0], stock[0]) and torch.equal(out[2], stock[2])
    assert not torch.equal(out[1], stock[1])


def test_outside_queries_ignore_region_tokens_and_region_queries_see_everything() -> None:
    attn = sana_attention(seed=1)
    region = torch.zeros(2, 64, dtype=torch.bool)
    region[0, 5:20] = True
    region[1, 40:64] = True
    x = torch.randn(2, 64, 64)
    y = x.clone()
    y[region] = torch.randn(int(region.sum()), 64) * 3  # change only region-token inputs
    masked = MaskedSanaLinearAttnProcessor()
    masked.region = region
    out_x, out_y = masked(attn, x), masked(attn, y)
    assert torch.equal(out_x[~region], out_y[~region])
    assert not torch.allclose(out_x[region], out_y[region])
    stock = SanaLinearAttnProcessor2_0()
    assert torch.equal(out_x[region], stock(attn, x)[region])
    assert torch.equal(out_y[region], stock(attn, y)[region])
    # The stock processor lets region inputs reach outside queries; the masked one does not.
    assert not torch.allclose(stock(attn, x)[~region], stock(attn, y)[~region])


def test_controller_masks_blocks_after_the_steered_one_then_every_block() -> None:
    from diffusers import SanaTransformer2DModel

    assert [block_is_masked(0, b, 14) for b in (13, 14, 15, 27)] == [False, False, True, True]
    assert all(block_is_masked(1, b, 14) for b in range(28))
    torch.manual_seed(0)
    model = SanaTransformer2DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=8,
        num_layers=4,
        num_cross_attention_heads=2,
        cross_attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=16,
        sample_size=8,
        patch_size=1,
    ).train(False)
    inputs = {
        "hidden_states": torch.randn(2, 4, 8, 8),
        "encoder_hidden_states": torch.randn(2, 5, 16),
        "timestep": torch.tensor([0.3, 0.3]),
        "return_dict": False,
    }
    with torch.no_grad():
        stock = [model(**inputs)[0] for _ in range(2)]
        controller = AttentionMaskController(model, steered_block=1)
        seen: list[list[bool]] = []
        hooks = [
            block.attn1.register_forward_pre_hook(
                lambda module, args: seen[-1].append(module.processor.region is not None)
            )
            for block in model.transformer_blocks
        ]
        region = torch.zeros(2, 64, dtype=torch.bool)
        region[0, 18:30] = True
        controller.set_region(region)
        masked = []
        for _ in range(2):
            seen.append([])
            masked.append(model(**inputs)[0])
        controller.finish(2)
        assert seen == [[False, False, True, True], [True, True, True, True]]
        assert not torch.equal(masked[0], stock[0])
        controller.set_region(torch.zeros(2, 64, dtype=torch.bool))
        assert controller.region is None
        assert all(torch.equal(model(**inputs)[0], expected) for expected in stock)
        controller.finish(2)
        for hook in hooks:
            hook.remove()
    with pytest.raises(RuntimeError):
        controller.finish(2)


def test_distance_bands_partition_the_outside_and_token_footprint_is_nearest_upsampling() -> None:
    mask = np.zeros((256, 256), dtype=bool)
    mask[100:140, 100:140] = True
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    tokens = mask_image_to_token_mask(image, token_count=64, token_grid=(8, 8))
    regions = spatial_regions(mask, tokens.numpy(), (8, 8))
    outside = regions["outside"]
    assert not outside[100:140, 88:152].any() and outside[120, 152] and not outside[120, 151]
    bands = [regions[name] for name in ("band_12_32", "band_32_64", "band_64_inf")]
    assert np.array_equal(bands[0] | bands[1] | bands[2], outside)
    assert not (bands[0] & bands[1]).any() and not (bands[1] & bands[2]).any() and not (bands[0] & bands[2]).any()
    distance = distance_to_mask(mask)
    assert distance[120, 139] == 0 and distance[120, 160] == 21 and distance[120, 190] == 51
    assert bands[0][120, 160] and bands[1][120, 190] and bands[2][120, 240]
    assert bands[0][120, 171] and bands[1][120, 172]  # d = 32 -> near band, d = 33 -> middle band
    assert np.isinf(distance_to_mask(np.zeros((4, 4), dtype=bool))).all()
    grid = tokens.numpy().reshape(8, 8)
    footprint = token_footprint(tokens.numpy(), (8, 8), (256, 256))
    assert np.array_equal(footprint, np.kron(grid, np.ones((32, 32), dtype=bool)))
    nearest = Image.fromarray(grid.astype(np.uint8) * 255).resize((256, 256), Image.Resampling.NEAREST)
    assert np.array_equal(footprint, np.asarray(nearest) > 0)
    assert np.array_equal(regions["outside_tok"], ~footprint)
    assert set(regions) == set(REGION_NAMES)


def test_pixel_metrics_match_the_image_worker_definitions() -> None:
    rng = np.random.default_rng(0)
    src = rng.integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
    out = src.copy()
    out[0, :, :16] = np.clip(out[0, :, :16].astype(int) + 9, 0, 255)  # changed > 8 levels (unless clipped)
    out[1, :, :] = np.clip(out[1].astype(int) + 8, 0, 255)  # change of exactly 8 never counts
    regions = {name: torch.zeros(2, 32, 32, dtype=torch.bool) for name in REGION_NAMES}
    regions["outside"][:] = True
    regions["outside_tok"][:, :, 16:] = True
    lpips_map = torch.rand(2, 32, 32)
    rows = pixel_metrics(torch.from_numpy(src), torch.from_numpy(out), regions, lpips_map)
    for i, row in enumerate(rows):
        error = (src[i].astype(np.float32) / 255 - out[i].astype(np.float32) / 255) ** 2
        assert row["mse_out"] == pytest.approx(float(error.mean()), rel=1e-6)
        assert row["mse_out_tok"] == pytest.approx(float(error[:, 16:].mean()), rel=1e-6)
        assert row["psnr_out"] == pytest.approx(-10 * np.log10(error.mean()), rel=1e-6)
        assert row["lpips_out"] == pytest.approx(float(lpips_map[i].mean()), rel=1e-6)
        assert np.isnan(row["lpips_band_12_32"]) and np.isnan(row["mse_band_64_inf"])
    changed = (np.abs(src[0].astype(int) - out[0].astype(int)).max(-1) > 8).mean()
    assert rows[0]["frac_changed_out"] == pytest.approx(changed) and changed > 0.4
    assert rows[0]["frac_changed_out_tok"] == 0.0
    assert rows[1]["frac_changed_out"] == 0.0
    same = pixel_metrics(torch.from_numpy(src), torch.from_numpy(src), regions, lpips_map * 0)
    assert same[0]["mse_out"] == 0 and same[0]["psnr_out"] == float("inf")


@pytest.mark.parametrize("kind", ["none", "mean_center", "rms"])
def test_precomputed_raw_rows_reproduce_the_decoder_delta_bit_exactly(kind: str) -> None:
    torch.manual_seed(0)
    normalizer = ActivationNormalizer(NormalizerConfig(type=kind))  # type: ignore[arg-type]
    normalizer.fit(torch.randn(256, 32) * 3 + 1)
    value = torch.randn(4, 16, 32).to(torch.bfloat16)
    rows = torch.randn(4, 32)
    masks = torch.rand(4, 16) > 0.5
    rho = torch.tensor([0.05, 0.3, 1.5, 0.0], dtype=torch.float32)
    expected, _ = build_batched_relative_l2_decoder_delta(
        value, direction=rows, normalizer=normalizer, token_masks=masks, rho=rho, reference_l2=7.25
    )
    actual, _ = build_batched_relative_l2_raw_direction_delta(
        value, direction=raw_decoder_rows(rows, normalizer, "cpu"), token_masks=masks, rho=rho, reference_l2=7.25
    )
    assert torch.equal(actual, expected)


def test_plans_cover_every_condition_with_fold_strengths() -> None:
    split, top1, fixed = load_tables()
    case_id = split.index[0]
    meta = split.loc[case_id].to_dict()
    sweep = plan_case("sweep", case_id, meta, 0, top1, fixed)
    assert len(sweep) == rows_per_case("sweep") == 112
    assert len({row["row_key"] for row in sweep}) == 112
    units = {r["unit"] for r in sweep[:100]}
    same = [u for u in units if top1[(u, "direct", case_id)] == top1[(u, "contrastive", case_id)]]
    assert len({row["image_key"] for row in sweep}) == 112 - 10 * len(same)
    assert sum(row["arm"] == "steer" for row in sweep) == 100 and sum(row["arm"] == "dense" for row in sweep) == 10
    assert [row["arm"] for row in sweep[-2:]] == ["source", "prompt"]
    for half, fold in (("calibration", 0), ("test", 1)):
        case_id = split.index[split["half"] == half][0]
        rows = plan_case("attention", case_id, split.loc[case_id].to_dict(), 2, top1, fixed)
        assert len(rows) == rows_per_case("attention") == 6
        for row in rows:
            assert row["fold"] == fold and row["seed"] == 2
            rho = fixed[(row["unit"], row["retrieval"], fold)]
            assert row["rho"] == (0.0 if row["arm"] == "mask_rho0" else rho)
            assert row["attention_mask"] == (row["arm"] != "current")
            assert row["feature_id"] == top1[(row["unit"], row["retrieval"], case_id)]
    random_cases = [c for (u, r, c) in top1 if r == "random"]
    assert len(random_cases) == 200 and all(u == BASE_UNIT for (u, r, _) in top1 if r == "random")
    case_id = random_cases[0]
    rows = plan_case("random", case_id, split.loc[case_id].to_dict(), 1, top1, fixed)
    assert len(rows) == rows_per_case("random") == 30 and len({row["row_key"] for row in rows}) == 30
    for retrieval in ("direct", "contrastive", "random"):
        mine = [row for row in rows if row["retrieval"] == retrieval]
        assert [row["rho"] for row in mine] == list(STRENGTHS)
        assert {row["feature_id"] for row in mine} == {top1[(BASE_UNIT, retrieval, case_id)]}
        assert all(row["arm"] == "steer" and row["unit"] == BASE_UNIT and not row["attention_mask"] for row in mine)
    # Same image keys as the calibration-test sweep, so the D-Scope rows can be matched to it.
    sweep_keys = {row["row_key"] for row in plan_case("sweep", case_id, split.loc[case_id].to_dict(), 1, top1, fixed)}
    assert {row["row_key"] for row in rows if row["retrieval"] != "random"} <= sweep_keys
    chunks = list(chunk_stream([[{"i": i} for i in range(5)], [], [{"i": 5}], [{"i": i} for i in range(6, 23)]], 16))
    assert [len(c) for c in chunks] == [16, 7] and [r["i"] for c in chunks for r in c] == list(range(23))


def test_rank_mode_plans_five_selectors_and_refuses_disagreeing_draws(tmp_path: Path) -> None:
    import shutil

    import pandas as pd
    from scripts.steering_eval.sweep_score import DATA_DIR, RANK_RETRIEVALS

    for name in (
        "calibration_test_split.csv",
        "top1_features.csv",
        "random_features.csv",
        "global_fixed_strengths.csv",
    ):
        shutil.copy(DATA_DIR / name, tmp_path / name)
    split, top1, fixed = load_tables(tmp_path)
    earlier = pd.read_csv(tmp_path / "random_features.csv")
    drawn = set(earlier["case_id"])
    rows = [
        {"unit": BASE_UNIT, "retrieval": retrieval, "case_id": case_id, "feature_id": 7 + i}
        for i, retrieval in enumerate(("direct_last", "contrastive_last"))
        for case_id in split.index
    ]
    rows += earlier.to_dict("records")
    rows += [
        {"unit": BASE_UNIT, "retrieval": "random", "case_id": c, "feature_id": 3} for c in split.index if c not in drawn
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "rank_features.csv", index=False)
    _, ranked, _ = load_tables(tmp_path, mode="rank")
    assert sum(r == "random" for (_, r, _) in ranked) == 1000
    assert sum(r == "random" for (_, r, _) in top1) == 200  # other modes do not read rank_features.csv
    case_id = split.index[0]
    plan = plan_case("rank", case_id, split.loc[case_id].to_dict(), 0, ranked, fixed)
    assert len(plan) == rows_per_case("rank") == 50 and len({row["row_key"] for row in plan}) == 50
    assert [row["retrieval"] for row in plan[:: len(STRENGTHS)]] == list(RANK_RETRIEVALS)
    assert all(row["arm"] == "steer" and row["unit"] == BASE_UNIT for row in plan)
    # The top-1 rows are the calibration-test sweep's outputs, so the two runs can be matched row for row.
    sweep_keys = {row["row_key"] for row in plan_case("sweep", case_id, split.loc[case_id].to_dict(), 0, top1, fixed)}
    assert {row["row_key"] for row in plan if row["retrieval"] in ("direct", "contrastive")} <= sweep_keys
    rows[2 * len(split)]["feature_id"] += 1  # the first of the earlier random draws
    pd.DataFrame(rows).to_csv(tmp_path / "rank_features.csv", index=False)
    with pytest.raises(ValueError, match="disagree"):
        load_tables(tmp_path, mode="rank")


def test_last_ranked_feature_breaks_ties_to_the_lowest_id() -> None:
    from scripts.steering_eval.derive_rank_features import last_ranked

    ids = torch.tensor([10, 7, 3, 1])
    assert last_ranked(torch.tensor([0.5, -0.2, -0.2, 0.1]), ids) == (3, pytest.approx(-0.2), pytest.approx(0.0))
    feature, score, gap = last_ranked(torch.tensor([0.5, -0.3, -0.2, 0.1]), ids)
    assert (feature, score) == (7, pytest.approx(-0.3)) and gap == pytest.approx(0.1)


def test_shard_claims_are_exclusive_resumable_and_reclaimable(tmp_path: Path) -> None:
    shards = make_shards("sweep", [f"c{i}" for i in range(45)], [0, 1], 20)
    assert [s["name"] for s in shards] == [f"sweep-s{seed}-{i:03d}" for seed in (0, 1) for i in range(3)]
    assert [len(s["case_ids"]) for s in shards] == [20, 20, 5] * 2
    first = next_claim(tmp_path, "sweep", shards, "a", stale_seconds=60)
    assert first is not None and first[0]["name"] == "sweep-s0-000"
    assert try_claim(tmp_path, "sweep", "sweep-s0-000", "b", stale_seconds=60) is None
    second = next_claim(tmp_path, "sweep", shards, "b", stale_seconds=60)
    assert second is not None and second[0]["name"] == "sweep-s0-001"
    # Worker a finishes its shard: the parquet marks it done and the lock is released.
    output = shard_output(tmp_path, "sweep", "sweep-s0-000")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"done")
    release(first[1])
    assert try_claim(tmp_path, "sweep", "sweep-s0-000", "c", stale_seconds=60) is None
    # Worker b crashes: its lock goes stale and another worker takes the shard over.
    old = time.time() - 3600
    os.utime(second[1], (old, old))
    assert try_claim(tmp_path, "sweep", "sweep-s0-001", "c", stale_seconds=7200) is None
    taken = try_claim(tmp_path, "sweep", "sweep-s0-001", "c", stale_seconds=60)
    assert taken == claim_path(tmp_path, "sweep", "sweep-s0-001")
    assert taken.read_text().startswith("c ")
    assert not list(taken.parent.glob("*.stale-*"))
    assert pending_shards(tmp_path, "sweep", shards) == [s["name"] for s in shards[1:]]
    claimed = [next_claim(tmp_path, "sweep", shards, "d", stale_seconds=60) for _ in range(5)]
    assert [c[0]["name"] for c in claimed if c] == [s["name"] for s in shards[2:]]
    assert claimed[-1] is None


def _write_references(data: Path, case_ids: list[str], seed: int, *, empty: str) -> None:
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    mask[300:600, 400:700] = 255
    rng = np.random.default_rng(seed)
    for case_id in case_ids:
        directory = data / f"references/seed-{seed}/references" / case_id / f"seed{seed}"
        directory.mkdir(parents=True)
        for name in ("source.png", "target.png"):
            Image.fromarray(rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)).save(directory / name)
        Image.fromarray(mask * 0 if case_id == empty else mask).save(directory / "mask_source.png")
        Image.fromarray(mask).save(directory / "mask_target.png")


@pytest.mark.parametrize("mode", ["sweep", "attention", "random"])
def test_run_shard_bookkeeping_with_fake_generation_and_scoring(tmp_path: Path, mode: str) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from scripts.steering_eval.sweep_score import METRIC_COLUMNS, Meter, Runner, load_benchmark

    split, top1, fixed = load_tables()
    case_ids = [c for (_, r, c) in top1 if r == "random"][:3] if mode == "random" else list(split.index[:3])
    _write_references(tmp_path, case_ids, 1, empty=case_ids[1])
    runner = object.__new__(Runner)
    runner.mode, runner.root, runner.data = mode, tmp_path, tmp_path
    runner.split, runner.top1, runner.fixed = split, top1, fixed
    runner.cases = {case.case_id: case for case in load_benchmark(tmp_path)}
    runner.args = SimpleNamespace(check_source=True, compile=False)
    runner.batch_size = 16
    runner.loader = ThreadPoolExecutor(2)
    runner.thumbs = None
    runner.meter = Meter("test", 1000)
    batches: list[tuple[list[str], bool]] = []

    def generate(rows, refs, dense):  # type: ignore[no-untyped-def]
        assert 0 < len(rows) <= 16 and (dense is None) == all(r["arm"] != "dense" for r in rows)
        batches.append(([r["arm"] for r in rows], dense is not None))
        images = [refs[r["case_id"]].source.copy() for r in rows]
        return images, [{"applied_rho": r["rho"], "relative_l2_error_max": 0.0} for r in rows]

    def dense_directions(valid, seed, refs):  # type: ignore[no-untyped-def]
        assert seed == 1 and valid == [case_ids[0], case_ids[2]]
        return {cid: ([torch.ones(4)] * 2, cid == case_ids[0]) for cid in valid}

    class FakeScorer:
        def score(self, refs, images):  # type: ignore[no-untyped-def]
            assert all(ref.valid for ref in refs) and len(refs) == len(images)
            return [{column: 0.5 for column in METRIC_COLUMNS} for _ in images]

        def forget(self) -> None:
            pass

    runner.generate = generate  # type: ignore[method-assign]
    runner.dense_directions = dense_directions  # type: ignore[method-assign]
    runner.scorer = FakeScorer()
    lock = claim_path(tmp_path, mode, "x")
    lock.parent.mkdir(parents=True)
    lock.write_text("test\n")
    frame = runner.run_shard({"name": "x", "seed": 1, "case_ids": case_ids}, lock)
    assert len(frame) == 3 * rows_per_case(mode) and frame["row_key"].is_unique
    assert not frame.loc[frame["case_id"] == case_ids[1], "valid"].any()
    assert (frame["valid"] == frame["scored"]).all()
    assert frame.loc[frame["valid"], list(METRIC_COLUMNS)].eq(0.5).all().all()
    assert frame.loc[~frame["valid"], "lpips_out"].isna().all()
    with Image.open(tmp_path / f"references/seed-1/references/{case_ids[0]}/seed1/mask_source.png") as image:
        tokens = int(mask_image_to_token_mask(image, token_count=1024, token_grid=(32, 32)).sum())
    assert set(frame["mask_tokens"]) == {0, tokens}
    generated = sum(len(arms) for arms, _ in batches)
    distinct = frame[frame["valid"] & ~frame["arm"].isin(["source", "prompt"])]["image_key"].nunique()
    assert generated == distinct + 1  # + the check-source row
    assert batches[0][0][0] == "check_source"
    check = (tmp_path / "checks" / mode / "x.json").read_text()
    assert '"bit_exact": true' in check
    if mode == "sweep":
        dense = frame[frame["arm"] == "dense"]
        assert dense.loc[dense["case_id"] == case_ids[0], "valid"].all()
        assert not dense.loc[dense["case_id"] == case_ids[2], "valid"].any()  # inactive Oracle Dense direction
        assert frame.loc[frame["arm"].isin(["source", "prompt"]) & (frame["case_id"] != case_ids[1]), "valid"].all()
        assert all(is_dense for arms, is_dense in batches if "dense" in arms)
    elif mode == "random":
        assert set(frame["arm"]) == {"steer"} and set(frame["retrieval"]) == {"direct", "contrastive", "random"}
    else:
        assert set(frame["arm"]) == {"current", "mask", "mask_rho0"}
    runner.loader.shutdown()
