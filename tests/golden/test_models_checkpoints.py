"""Golden equivalence for the model-backed ``models_checkpoints`` group (real layer-14 SAE checkpoints).

Each case loads one released layer-14 SANA-Sprint checkpoint with ``dscope`` and runs
the generator's seeded batch through the model-space transform, the SAE and the
raw-space reconstruction. Needs the checkpoints under
``$DSCOPE_REPRO_DATA/checkpoints/D-Scope-SAE-SANA-Sprint/units/<unit>/best.pt``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from golden_support import GoldenStore

from dscope.evaluate.report import model_space_input, raw_space_reconstruction
from dscope.hub.digest import sha256_file
from dscope.sae.checkpoint import load_checkpoint

GROUP = "models_checkpoints/"
CASE_IDS = GoldenStore(Path(__file__).resolve().parent / "fixtures").ids(GROUP)


@pytest.mark.repro
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_real_checkpoint_matches_legacy(golden: GoldenStore, repro_data_dir: Path, case_id: str) -> None:
    case = golden.case(case_id)
    path = repro_data_dir / "checkpoints" / "D-Scope-SAE-SANA-Sprint" / str(case.params["file"])
    if not path.exists():
        pytest.skip(f"checkpoint not staged: {path}")
    expected_meta = case.outputs("outputs.json")
    assert sha256_file(path) == expected_meta["checkpoint_sha256"]

    bundle = load_checkpoint(path, map_location="cpu")
    sae, normalizer = bundle.sae.float(), bundle.normalizer
    sae.train(False)
    x = case.inputs()["x"]
    with torch.no_grad():
        x_model = model_space_input(normalizer, x)
        output = sae(x_model)
        raw = raw_space_reconstruction(normalizer, output.x_hat)
    acts = output.acts
    nonzero = acts.nonzero(as_tuple=False)
    tensors = {
        "x_model": x_model,
        "x_hat": output.x_hat,
        "acts.indices": nonzero.to(torch.int32),
        "acts.values": acts[nonzero[:, 0], nonzero[:, 1]],
        "preacts.first256": output.preacts[:, :256],
        "preacts.row_max": output.preacts.max(dim=-1).values,
        "decoder_directions.first16": sae.decoder_directions()[:16],
    }
    if raw is not None:
        tensors["raw_reconstruction"] = raw
    golden.check(case, tensors, file="outputs.safetensors")

    assert sae.config.as_dict() == expected_meta["sae_config"]
    assert normalizer.config.as_dict() == expected_meta["normalizer_config"]
    assert sorted(bundle.metadata) == expected_meta["metadata_keys"]
    assert sorted(bundle.trainer_state) == expected_meta["trainer_state_keys"]
    assert int(nonzero.shape[0]) == expected_meta["nonzero_count"]


def test_every_case_is_covered() -> None:
    assert CASE_IDS, "no models_checkpoints cases in the manifest"
