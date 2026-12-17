from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from dscope.models import (
    NitroPixArtAdapter,
    PixArtSigmaAdapter,
    SanaSprintAdapter,
    SanaTeacherAdapter,
    get_adapter,
    get_visual_adapter,
    pixart,
    register_adapter,
)
from dscope.models._dtype import resolve_torch_dtype
from dscope.models.base import AdapterNotLoadedError
from dscope.models.pixart import build_pixart_call_kwargs, missing_caption_cleaning_packages
from dscope.models.sana import build_sana_sprint_call_kwargs, build_sana_teacher_call_kwargs


class FakeScheduler:
    def __init__(self) -> None:
        self.kwargs = {}
        self.timesteps = [1.0]
        self.config = {"name": "fake"}

    def set_timesteps(self, num_inference_steps, **kwargs) -> None:
        self.num_inference_steps = num_inference_steps
        self.kwargs = kwargs


class FakePipeline:
    def __init__(self) -> None:
        self.scheduler = FakeScheduler()


def test_builtin_adapters_are_registered() -> None:
    assert isinstance(get_adapter("sana-sprint"), SanaSprintAdapter)
    assert isinstance(get_adapter("sana-teacher"), SanaTeacherAdapter)
    assert isinstance(get_adapter("nitro-pixart"), NitroPixArtAdapter)
    assert isinstance(get_adapter("pixart-sigma"), PixArtSigmaAdapter)
    assert isinstance(get_visual_adapter("nitro_pixart"), NitroPixArtAdapter)


def test_gemma_text_adapter_is_not_registered() -> None:
    with pytest.raises(KeyError, match="unknown adapter 'gemma_text_encoder'"):
        get_adapter("gemma_text_encoder")


def test_non_visual_adapter_is_rejected_as_visual() -> None:
    register_adapter("text_only", SimpleNamespace, overwrite=True)

    with pytest.raises(TypeError, match="not visual"):
        get_visual_adapter("text_only")


def test_sana_adapter_requires_load_before_use() -> None:
    adapter = SanaSprintAdapter()
    with pytest.raises(AdapterNotLoadedError):
        adapter.get_timesteps(1)


def test_sana_load_passes_immutable_cache_settings(monkeypatch, tmp_path) -> None:
    calls = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls.append((checkpoint, kwargs))
            return cls()

        def to(self, device):
            self.device = device
            return self

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(SanaSprintPipeline=Pipeline))
    adapter = SanaSprintAdapter()
    adapter.load(
        {
            "checkpoint": "org/model",
            "revision": "a" * 40,
            "cache_dir": str(tmp_path),
            "local_files_only": True,
            "dtype": "bf16",
            "device": "cpu",
        }
    )

    assert calls[0][0] == "org/model"
    assert calls[0][1]["revision"] == "a" * 40
    assert calls[0][1]["cache_dir"] == str(tmp_path)
    assert calls[0][1]["local_files_only"] is True


def test_sana_load_can_skip_vae_for_activation_only_runs(monkeypatch) -> None:
    calls = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls.append((checkpoint, kwargs))
            instance = cls()
            instance.vae = kwargs.get("vae", object())
            return instance

        def to(self, device):
            self.device = device
            return self

        def set_progress_bar_config(self, **kwargs):
            self.progress_bar_kwargs = kwargs

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(SanaSprintPipeline=Pipeline))
    adapter = SanaSprintAdapter()
    adapter.load(
        {
            "checkpoint": "org/model",
            "load_vae": False,
            "progress_bar": False,
            "device": "cpu",
        }
    )

    assert calls[0][1]["vae"] is None
    assert adapter.pipeline.progress_bar_kwargs == {"disable": True}
    with pytest.raises(RuntimeError, match="VAE was not loaded"):
        adapter.decode_latents(None)


def test_sana_get_timesteps_disables_intermediate_for_one_step() -> None:
    adapter = SanaSprintAdapter()
    adapter.pipeline = FakePipeline()

    batch = adapter.get_timesteps(1)

    assert batch.value == [1.0]
    assert adapter.pipeline.scheduler.num_inference_steps == 1
    assert adapter.pipeline.scheduler.kwargs["intermediate_timesteps"] is None


def test_dtype_resolver_accepts_common_names() -> None:
    assert str(resolve_torch_dtype("bf16")) == "torch.bfloat16"
    assert str(resolve_torch_dtype("fp16")) == "torch.float16"


def test_sana_call_kwargs_disable_intermediate_timesteps_for_one_step() -> None:
    kwargs = build_sana_sprint_call_kwargs(
        {"resolution": 1024},
        ["a red car"],
        {"num_inference_steps": 1, "guidance_scale": 0.0},
    )

    assert kwargs["num_inference_steps"] == 1
    assert kwargs["intermediate_timesteps"] is None


def test_sana_call_kwargs_pass_guidance_scale_through() -> None:
    kwargs = build_sana_sprint_call_kwargs(
        {"resolution": 1024},
        ["a red car"],
        {"num_inference_steps": 1, "guidance_scale": 4.5},
    )

    assert kwargs["guidance_scale"] == 4.5


def test_sana_call_kwargs_reject_invalid_intermediate_timesteps() -> None:
    with pytest.raises(ValueError, match="intermediate_timesteps"):
        build_sana_sprint_call_kwargs(
            {"resolution": 1024},
            ["a red car"],
            {"num_inference_steps": 1, "intermediate_timesteps": 1.3},
        )


def test_sana_teacher_call_kwargs_never_include_sprint_scheduler_fields() -> None:
    kwargs = build_sana_teacher_call_kwargs(
        {"resolution": 1024},
        ["a red car"],
        {"num_inference_steps": 20, "guidance_scale": 4.5},
    )

    assert kwargs["num_inference_steps"] == 20
    assert kwargs["guidance_scale"] == 4.5
    assert "max_timesteps" not in kwargs
    assert "intermediate_timesteps" not in kwargs


def test_sana_teacher_adapter_loads_standard_pipeline(monkeypatch) -> None:
    calls = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls.append((checkpoint, kwargs))
            instance = cls()
            instance.transformer = object()
            return instance

        def to(self, device):
            self.device = device
            return self

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(SanaPipeline=Pipeline))
    adapter = SanaTeacherAdapter()
    adapter.load({"checkpoint": "org/sana-teacher", "revision": "a" * 40, "device": "cpu"})

    assert calls[0][0] == "org/sana-teacher"
    assert calls[0][1]["revision"] == "a" * 40
    assert adapter.pipeline.device == torch.device("cpu")


def test_nitro_pixart_adapter_requires_load_before_use() -> None:
    adapter = NitroPixArtAdapter()
    with pytest.raises(AdapterNotLoadedError):
        adapter.visual_transformer()


def test_nitro_load_can_skip_vae_for_activation_only_runs(monkeypatch, tmp_path) -> None:
    calls = []

    class Transformer:
        def load_state_dict(self, state_dict, *, strict):
            self.state_dict = state_dict
            self.strict = strict

    class Pipeline:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls.append((checkpoint, kwargs))
            instance = cls()
            instance.vae = kwargs.get("vae", object())
            instance.transformer = Transformer()
            return instance

        def to(self, device):
            self.device = device
            return self

        def set_progress_bar_config(self, **kwargs):
            self.progress_bar_kwargs = kwargs

    weight_path = tmp_path / "nitro.safetensors"
    weight_path.touch()
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(PixArtSigmaPipeline=Pipeline))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **_: str(weight_path))
    monkeypatch.setattr("safetensors.torch.load_file", lambda *_args, **_kwargs: {"weight": 1})

    adapter = NitroPixArtAdapter()
    adapter.load(
        {
            "checkpoint": "org/nitro",
            "base_checkpoint": "org/pixart",
            "load_vae": False,
            "progress_bar": False,
            "device": "cpu",
        }
    )

    assert calls[0][0] == "org/pixart"
    assert calls[0][1]["vae"] is None
    assert adapter.pipeline.progress_bar_kwargs == {"disable": True}
    with pytest.raises(RuntimeError, match="VAE was not loaded"):
        adapter.decode_latents(None)


def test_pixart_sigma_load_preserves_base_transformer_weights(monkeypatch, tmp_path) -> None:
    calls = []

    class Transformer:
        def load_state_dict(self, _state_dict, *, strict):
            raise AssertionError(f"base-only adapter must not replace transformer weights: strict={strict}")

    class Pipeline:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls.append((checkpoint, kwargs))
            instance = cls()
            instance.vae = object()
            instance.transformer = Transformer()
            return instance

        def to(self, device):
            self.device = device
            return self

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(PixArtSigmaPipeline=Pipeline))

    adapter = PixArtSigmaAdapter()
    adapter.load(
        {
            "checkpoint": "org/pixart-teacher",
            "revision": "a" * 40,
            "cache_dir": str(tmp_path),
            "local_files_only": True,
            "device": "cpu",
        }
    )

    assert calls == [
        (
            "org/pixart-teacher",
            {
                "local_files_only": True,
                "cache_dir": str(tmp_path),
                "revision": "a" * 40,
            },
        )
    ]
    assert adapter.pipeline.device == torch.device("cpu")


def test_caption_cleaning_packages_are_installed() -> None:
    """beautifulsoup4 and ftfy are base dependencies: the PixArt pipeline cleans captions with them."""
    assert missing_caption_cleaning_packages() == []


def _recording_pixart_pipeline(calls: list[str]) -> type:
    class Pipeline:
        @classmethod
        def from_pretrained(cls, checkpoint, **_kwargs):
            calls.append(checkpoint)
            raise AssertionError("the caption-cleaning check must run before the pipeline loads")

    return Pipeline


@pytest.mark.parametrize("adapter_type", [NitroPixArtAdapter, PixArtSigmaAdapter])
@pytest.mark.parametrize(("module", "distribution"), [("bs4", "beautifulsoup4"), ("ftfy", "ftfy")])
def test_pixart_load_fails_before_loading_when_caption_cleaning_is_unavailable(
    monkeypatch, adapter_type, module: str, distribution: str
) -> None:
    calls: list[str] = []
    pipeline = _recording_pixart_pipeline(calls)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(PixArtSigmaPipeline=pipeline))
    monkeypatch.setitem(sys.modules, module, None)  # the import of `module` now fails

    assert missing_caption_cleaning_packages() == [distribution]
    with pytest.raises(ImportError, match=rf"clean_caption.*needs {distribution}\."):
        adapter_type().load({"checkpoint": "org/nitro", "base_checkpoint": "org/pixart", "device": "cpu"})
    assert calls == []


def test_caption_cleaning_packages_need_distribution_metadata(monkeypatch) -> None:
    """diffusers treats a module without installed distribution metadata as unavailable, and so does the check."""
    version = pixart.importlib.metadata.version

    def fake_version(distribution: str) -> str:
        if distribution == "ftfy":
            raise pixart.importlib.metadata.PackageNotFoundError(distribution)
        return version(distribution)

    monkeypatch.setattr(pixart.importlib.metadata, "version", fake_version)
    monkeypatch.setitem(sys.modules, "bs4", None)

    assert missing_caption_cleaning_packages() == ["beautifulsoup4", "ftfy"]
    with pytest.raises(ImportError, match="needs beautifulsoup4 and ftfy"):
        pixart.require_caption_cleaning()


def test_pixart_call_kwargs_preserve_one_step_protocol() -> None:
    kwargs = build_pixart_call_kwargs(
        {"resolution": 1024},
        ["a red car"],
        {
            "num_inference_steps": 1,
            "guidance_scale": 0.0,
            "timesteps": [400],
            "clean_caption": False,
        },
    )

    assert kwargs["num_inference_steps"] == 1
    assert kwargs["guidance_scale"] == 0.0
    assert kwargs["timesteps"] == [400]
    assert kwargs["clean_caption"] is False
    assert kwargs["height"] == 1024
    assert kwargs["width"] == 1024
    assert kwargs["output_type"] == "latent"


def test_nitro_adapter_defaults_to_released_timestep_400() -> None:
    adapter = NitroPixArtAdapter()
    adapter.config = {"resolution": 1024}

    kwargs = adapter._build_call_kwargs(
        ["a red car"],
        {"num_inference_steps": 1, "guidance_scale": 0.0},
    )

    assert kwargs["timesteps"] == [400]


def test_nitro_adapter_rejects_unvalidated_multi_step_schedule() -> None:
    adapter = NitroPixArtAdapter()
    adapter.config = {"resolution": 1024}

    with pytest.raises(ValueError, match="one-step checkpoint"):
        adapter._build_call_kwargs(
            ["a red car"],
            {"num_inference_steps": 4, "guidance_scale": 0.0},
        )


def test_pixart_teacher_does_not_inherit_nitro_timestep() -> None:
    adapter = PixArtSigmaAdapter()
    adapter.config = {"resolution": 1024}

    kwargs = adapter._build_call_kwargs(
        ["a red car"],
        {"num_inference_steps": 4, "guidance_scale": 4.5},
    )

    assert "timesteps" not in kwargs
    assert kwargs["num_inference_steps"] == 4
