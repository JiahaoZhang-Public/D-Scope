from __future__ import annotations

import gc
import os

import pytest
import torch

from dscope.hooks import HookSpec
from dscope.models.pixart import NitroPixArtAdapter
from dscope.models.sana import SanaSprintAdapter

pytestmark = [pytest.mark.gpu, pytest.mark.slow]
RUN_REAL_MODELS = os.environ.get("DSCOPE_REAL_MODEL_SMOKE") == "1"


def _require_real_models() -> None:
    if not RUN_REAL_MODELS:
        pytest.skip("set DSCOPE_REAL_MODEL_SMOKE=1 to run exact model smokes")
    if not torch.cuda.is_available():
        pytest.fail("strict real-model smoke requires a visible GPU")
    if not torch.cuda.is_bf16_supported():
        pytest.fail("strict real-model smoke requires BF16 support")


def _block_specs(layer: int) -> list[HookSpec]:
    path = f"transformer_blocks.{layer}"
    return [
        HookSpec(name="input", module_path=path, activation_type="visual_resid_pre", io="input", index=0),
        HookSpec(name="output", module_path=path, activation_type="visual_resid_post", io="output"),
        HookSpec(
            name="update",
            module_path=path,
            activation_type="visual_block_update",
            io="output_minus_input",
            input_index=0,
        ),
    ]


def _assert_block_update(activations, *, token_count: int) -> None:
    assert set(activations) == {"input", "output", "update"}
    assert activations["update"].shape == (1, token_count, 1152)
    assert torch.isfinite(activations["update"]).all()
    torch.testing.assert_close(
        activations["update"].float(),
        activations["output"].float() - activations["input"].float(),
        rtol=0,
        atol=0,
    )


def test_sana_sprint_real_block_update_capture() -> None:
    _require_real_models()
    adapter = SanaSprintAdapter()
    adapter.load(
        {
            "checkpoint": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
            "revision": "aa76e7f4f4928f378716b6716a2130fba3caf5b1",
            "dtype": "bf16",
            "resolution": 1024,
            "device": "cuda",
            "local_files_only": True,
        }
    )
    result = adapter.capture_visual_activations(
        ["a red cube on a white background"],
        _block_specs(14),
        {"num_inference_steps": 1, "guidance_scale": 0.0},
    )
    _assert_block_update(result.value, token_count=1024)
    del adapter
    gc.collect()
    torch.cuda.empty_cache()


def test_nitro_pixart_real_block_update_capture() -> None:
    _require_real_models()
    adapter = NitroPixArtAdapter()
    adapter.load(
        {
            "checkpoint": "amd/Nitro-1-PixArt",
            "revision": "c10ef2c0f540640acf07d31d7492dc6aa5e68c09",
            "weight_file": "nitro-1-pixart.safetensors",
            "base_checkpoint": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
            "base_revision": "e102b3591cc82e97071b8b4cb90d834d0c487207",
            "dtype": "bf16",
            "resolution": 1024,
            "device": "cuda",
            "local_files_only": True,
        }
    )
    result = adapter.capture_visual_activations(
        ["a red cube on a white background"],
        _block_specs(14),
        {
            "num_inference_steps": 1,
            "guidance_scale": 0.0,
            "timesteps": [400],
            "clean_caption": False,
            "use_resolution_binning": False,
        },
    )
    _assert_block_update(result.value, token_count=4096)
    del adapter
    gc.collect()
    torch.cuda.empty_cache()
