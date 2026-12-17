from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from scripts.steering_eval.slider_baseline import (
    TextEdit,
    expand_braces,
    positive_phrase,
    subject_word,
    word_spans,
)
from scripts.steering_eval.slider_summary import best_of_sweep, heldout, paired, seed_summary


def test_subject_word_is_the_region_word_or_a_person_noun() -> None:
    assert word_spans("a woman wearing a dress", "man") == []
    assert subject_word("A woman wearing a dress in a park", "dress") == "dress"
    assert subject_word("a portrait of a middle-aged man in a shop", "face") == "man"
    with pytest.raises(ValueError):
        subject_word("a quiet street", "car")


def test_positive_phrase_keeps_prenominal_targets_and_attaches_others() -> None:
    assert positive_phrase("glowing desk lamp", "desk lamp") == "glowing desk lamp"
    assert positive_phrase("rose in full bloom", "rose") == "rose in full bloom"
    assert positive_phrase("full beard", "man") == "man with full beard"


def test_expand_braces_matches_attribute_control_prefix_syntax() -> None:
    prefixes = expand_braces("{,a photo of} a {,beautiful} {,asian}")
    assert len(prefixes) == 8
    assert prefixes[0] == "a" and prefixes[-1] == "a photo of a beautiful asian"


def test_text_edit_changes_only_chosen_tokens_rows_and_calls() -> None:
    delta = torch.ones(2, 4)
    mask = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    edit = TextEdit(delta, mask, torch.tensor([2.0, 0.0]), steps=[1])
    hidden = torch.zeros(2, 3, 4, dtype=torch.bfloat16)
    assert edit(None, (), {"encoder_hidden_states": hidden}) is None  # call 0 untouched
    _, kwargs = edit(None, (), {"encoder_hidden_states": hidden})
    out = kwargs["encoder_hidden_states"]
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[0, 0], torch.zeros(4, dtype=torch.bfloat16))
    assert torch.equal(out[0, 1], torch.full((4,), 2.0, dtype=torch.bfloat16))
    assert torch.equal(out[1], hidden[1])  # alpha 0 leaves the row bit-identical
    assert edit.calls == 2


def frame() -> pd.DataFrame:
    rows = []
    for case, target, fold_gain in [("a1", "a", (1.0, 0.0)), ("b1", "b", (0.0, 1.0))]:
        for seed in (0, 1, 2):
            for method in ("dscope", "ac_all"):
                for strength, gain in zip((0.1, 0.3), fold_gain, strict=True):
                    lift = 0.5 if method == "dscope" else 0.0
                    rows.append(
                        {
                            "method": method,
                            "case_id": case,
                            "target_id": target,
                            "seed": seed,
                            "strength": strength,
                            "region_delta": gain + lift + 0.01 * seed,
                            "clip_delta": gain,
                            "lpips_out": strength,
                            "mse_out": 0.0,
                        }
                    )
    return pd.DataFrame(rows)


def test_best_of_sweep_and_heldout_select_by_region_gain_on_the_other_fold() -> None:
    data = frame()
    best = best_of_sweep(data)
    assert set(best[best["case_id"] == "a1"]["strength"]) == {0.1}
    held, chosen = heldout(data, {"a": 0, "b": 1})
    # fold 0 (case a1) is evaluated at the strength that is best on fold 1 (case b1), and vice versa
    assert set(chosen[chosen["held_out_fold"] == 0]["strength"]) == {0.3}
    assert set(held[held["case_id"] == "a1"]["strength"]) == {0.3}
    assert held.groupby(["method", "case_id"])["strength"].nunique().max() == 1


def test_seed_summary_and_paired_use_per_seed_means_then_sample_sd() -> None:
    data = frame()
    summary = seed_summary(data[data["strength"] == 0.1], ["method"]).set_index("method")
    per_seed = [np.mean([1.5 + 0.01 * s, 0.5 + 0.01 * s]) for s in (0, 1, 2)]
    assert summary.loc["dscope", "region_delta_mean"] == pytest.approx(np.mean(per_seed))
    assert summary.loc["dscope", "region_delta_sd"] == pytest.approx(np.std(per_seed, ddof=1))
    diff = paired(data[data["strength"] == 0.1], "dscope", "ac_all")
    assert diff["region_delta_diff_mean"] == pytest.approx(0.5)
    assert diff["region_delta_diff_sd"] == pytest.approx(0.0)
