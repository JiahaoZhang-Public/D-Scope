"""Exercise codebook export and feature lookup through the installed CLI."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from dscope.cli import main
from dscope.config import load_config
from dscope.sae.checkpoint import load_checkpoint, resolve_checkpoint_path
from dscope.train.single import run_training


def test_export_keeps_feature_ids(tmp_path):
    config = load_config("examples/configs/minimal_train.yaml")
    run_training(config, output_dir=tmp_path)
    book = tmp_path / "decoder.safetensors"
    assert main(["codebook", "export", "--sae", str(tmp_path), "--out", str(book)]) == 0
    expected = load_checkpoint(resolve_checkpoint_path(tmp_path)).sae.decoder_directions()
    torch.testing.assert_close(load_file(str(book))["decoder"], expected)


def test_neighbors_exclude_self_and_break_ties_by_feature_id(tmp_path, capsys):
    book = tmp_path / "directions.safetensors"
    save_file({"decoder": torch.tensor([[0.0, 3.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])}, str(book))
    args = ["codebook", "neighbors", "--codebook", str(book), "--feature"]
    assert main([*args, "1"]) == 0
    matches = json.loads(capsys.readouterr().out)
    assert [m["feature_id"] for m in matches] == [0, 2, 3]
    assert [m["cosine"] for m in matches] == [0, 0, -1]
    with pytest.raises(SystemExit):
        main([*args, "-1"])
