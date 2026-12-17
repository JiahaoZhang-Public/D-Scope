from __future__ import annotations

import torch

from dscope.hub.export import sanitize_checkpoint


def test_sanitize_checkpoint_strips_training_state_and_private_paths() -> None:
    checkpoint = {
        "format_version": 1,
        "sae_config": {
            "input_dim": 4,
            "expansion_factor": 2,
            "top_k": 1,
            "decoder_unit_norm": True,
        },
        "sae_state_dict": {"encoder.weight": torch.zeros(8, 4)},
        "normalizer": {
            "config": {"type": "mean_center"},
            "mean": torch.zeros(4),
        },
        "metadata": {
            "activation_source": "visual",
            "auxk_coef": 0.03125,
            "hook_name": "block_14_resid_post",
            "input_statistics": {"outlier_severity_gamma": 2.0},
            "input_transform": "mean_center",
            "layer_id": 14,
            "learning_rate": 3e-5,
            "model_checkpoint": "/srv/private/models/model",
            "model_name": "sana_sprint",
            "prompt_dataset_version": "/srv/private/data/prompts.jsonl",
            "top_k": 64,
        },
        "trainer_state": {
            "steps_completed": 100000,
            "metrics": [{"external_openclip_ms_output_dir": ("/srv/private/runs/eval")}],
        },
        "optimizer_state": {"state": {"private": "training-only"}},
    }

    sanitized = sanitize_checkpoint(checkpoint)

    assert sanitized["optimizer_state"] is None
    assert sanitized["trainer_state"] == {}
    assert sanitized["sae_state_dict"] is checkpoint["sae_state_dict"]
    assert sanitized["normalizer"] is checkpoint["normalizer"]
    assert sanitized["metadata"] == {
        "activation_source": "visual",
        "auxk_coef": 0.03125,
        "hook_name": "block_14_resid_post",
        "input_statistics": {"outlier_severity_gamma": 2.0},
        "input_transform": "mean_center",
        "layer_id": 14,
        "learning_rate": 3e-5,
        "model_name": "sana_sprint",
        "top_k": 64,
    }
