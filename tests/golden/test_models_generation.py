"""Golden equivalence for the model-backed ``models_generation`` group (SANA-Sprint benchmark generation).

Reproduces the generator's run with ``dscope``: the FSGS student environment
of ``configs/paper/steering_benchmark/run.yaml`` (2 steps, guidance 4.5, bf16,
1024 px), the source prompts of the recorded benchmark cases at the recorded
seed in one fixed-size, padded batch, the layer-14 residual of every step
(token-L2 statistics and a ``[:, :64, :64]`` slice), the decoded image digests,
and the ``R(t)`` calibration record of the same rows.

Needs CUDA and the SANA-Sprint snapshot at the pinned revision in the local
Hugging Face cache; the model loads with ``local_files_only=True`` as it did in
the generator, and the test is skipped when either is missing.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from golden_foundation_support import jsonable
from golden_support import GoldenCase, GoldenStore
from torch import Tensor

from dscope.bench.calibrate import calibrate_benchmark_residual_rms
from dscope.bench.cases import case_seed_rows, fixed_batches
from dscope.bench.data import load_benchmark
from dscope.bench.environments import load_adapter
from dscope.bench.schema import cases_by_id
from dscope.hooks import HookSpec
from dscope.hooks.resolver import resolve_module_path
from dscope.models.environment import load_yaml_mapping, resolve_environment
from dscope.steering.calibration import conditional_rows, seeded_generators

GROUP = "models_generation/"
CASE_IDS = GoldenStore(Path(__file__).resolve().parent / "fixtures").ids(GROUP)
RUN_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "paper" / "steering_benchmark" / "run.yaml"
LAYER, HOOK_MODE = 14, "block_output"

Runner = Callable[[GoldenStore, GoldenCase, str, Path], None]


def _require_snapshot(model_config: dict[str, Any]) -> None:
    """Skip unless the pipeline snapshot is in the local Hugging Face cache (nothing is downloaded)."""
    from huggingface_hub import try_to_load_from_cache

    checkpoint, revision = str(model_config["checkpoint"]), str(model_config["revision"])
    cached = try_to_load_from_cache(checkpoint, "model_index.json", revision=revision)
    if not isinstance(cached, str):
        pytest.skip(f"{checkpoint}@{revision} is not in the local Hugging Face cache")


@contextmanager
def _tf32(matmul: bool, cudnn: bool) -> Iterator[None]:
    """Run with the TF32 settings recorded by the generator, restoring the previous ones afterwards."""
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def _tensor_output(output: object, spec: HookSpec) -> Tensor:
    """The hooked tensor: the output itself, or the ``spec.index``-th (default: first tensor) item of a tuple."""
    if isinstance(output, Tensor):
        if spec.index is not None:
            raise ValueError("hook index cannot select from a tensor output")
        return output
    if isinstance(output, tuple | list):
        selected = spec.index
        if selected is None:
            selected = next((position for position, item in enumerate(output) if isinstance(item, Tensor)), None)
        if selected is not None and isinstance(output[selected], Tensor):
            return output[selected]
    raise TypeError(f"unsupported hook output type: {type(output).__name__}")


def _image_digest(image: Any) -> dict[str, Any]:
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = array.shape[:2]
    return {
        "size": [w, h],
        "informational": {"rgb_sha256": hashlib.sha256(array.tobytes()).hexdigest()},
        "channel_mean": array.reshape(-1, 3).mean(axis=0).tolist(),
        "center16": array[h // 2 - 8 : h // 2 + 8, w // 2 - 8 : w // 2 + 8].tolist(),
    }


def sana_sprint_layer14(golden: GoldenStore, case: GoldenCase, device: str, tmp: Path) -> None:
    params = case.params
    run_config = load_yaml_mapping(RUN_CONFIG)
    recorded = params["environment"]
    environment = resolve_environment(
        run_config, str(recorded["environment_id"]), device=device, cache_dir=None, local_files_only=True
    )
    environment = dataclasses.replace(environment, fixed_batch_size=int(params["fixed_batch_size"]))
    assert jsonable(environment) == recorded
    _require_snapshot(environment.model_config)
    lookup = cases_by_id(load_benchmark())
    cases = [lookup[case_id] for case_id in params["cases"]]
    seed = int(params["seed"])

    with _tf32(bool(params["tf32_matmul"]), bool(params["cudnn_tf32"])):
        calibration = calibrate_benchmark_residual_rms(
            environment,
            cases,
            seeds=[seed],
            layer=LAYER,
            hook_mode=HOOK_MODE,
            family=environment.family,
            output_path=tmp / "residual_rms.json",
        )
        gc.collect()
        torch.cuda.empty_cache()

        adapter = load_adapter(environment)
        spec = adapter.resolve_visual_hook(LAYER, HOOK_MODE)
        assert spec.__dict__ == params["hook"]
        module = resolve_module_path(adapter.visual_transformer(), spec.module_path)
        rows = case_seed_rows(cases, [seed])
        batch = next(iter(fixed_batches(rows, environment.fixed_batch_size)))
        captured: list[Tensor] = []

        def hook(_module: torch.nn.Module, _inputs: tuple[object, ...], output: object) -> None:
            value = conditional_rows(_tensor_output(output, spec), len(batch), environment.uses_cfg)
            captured.append(value.detach().float().cpu())

        handle = module.register_forward_hook(hook)
        try:
            output = adapter.generate_images(
                [row.case.source_prompt for row in batch],
                environment.inference,
                generator=seeded_generators(adapter.device, [row.seed for row in batch]),
                output_type="pil",
            )
        finally:
            handle.remove()
    images = output.value
    assert isinstance(images, list) and len(images) == len(batch), "adapter must return one image per batch row"

    tensors: dict[str, Tensor] = {}
    steps = []
    for step, value in enumerate(captured):
        real = value[: len(rows)]
        norms = real.norm(dim=-1)
        tensors[f"step{step}.slice64"] = real[:, :64, :64].contiguous()
        tensors[f"step{step}.token_l2"] = norms
        steps.append(
            {
                "token_l2_mean": norms.mean(dim=-1).tolist(),
                "token_l2_std": norms.std(dim=-1).tolist(),
                "residual_rms_l2": float(real.square().sum(dim=-1).mean().sqrt()),
                "shape": list(value.shape),
            }
        )
    golden.check(case, tensors, file="outputs.safetensors")
    golden.check(
        case,
        {
            "steps": steps,
            "images": [_image_digest(image) for image in images[: len(rows)]],
            "calibration": calibration,
        },
        file="outputs.json",
    )
    del adapter
    gc.collect()
    torch.cuda.empty_cache()


RUNNERS: dict[str, Runner] = {"models_generation/sana_sprint_layer14": sana_sprint_layer14}


def test_every_case_has_a_runner(golden: GoldenStore) -> None:
    assert golden.ids(GROUP), "no models_generation cases in the manifest"
    assert set(golden.ids(GROUP)) == set(RUNNERS)


@pytest.mark.gpu
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_models_generation_case(golden: GoldenStore, case_id: str, cuda_device: str, tmp_path: Path) -> None:
    RUNNERS[case_id](golden, golden.case(case_id), cuda_device, tmp_path)
