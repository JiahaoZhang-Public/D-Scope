"""Rendered figures plot the same values as the paper's figures.

``tests/paper/fixtures/reference/<figure>_marks.csv`` holds every marker, bar
and summary segment of a paper figure PDF in data coordinates (extracted
with ``tests/paper/tools/extract_reference_marks.py``). Each figure module's
``marks()`` must reproduce them. Fig. 4 and Fig. 7 are also checked against
the data tables the paper's figures were drawn from.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from types import ModuleType

import pytest
from paper.datasets import steering_seeds
from paper.figures import (
    broader_uses,
    category_context,
    depth_distributions,
    dictionary_quality,
    sparsity_evidence,
    steering,
    style_configurations,
)
from paper_test_support import PAGE_SIZES, load_marks, mark_mismatches

FIGURES: dict[str, ModuleType] = {
    "fig3": dictionary_quality,
    "fig4": steering,
    "fig5": sparsity_evidence,
    "fig6": depth_distributions,
    "fig7": category_context,
    "fig8a": broader_uses,
    "fig9": style_configurations,
}


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("name", sorted(FIGURES))
def test_plotted_values_match_the_paper_figure(name: str, reference_dir: Path) -> None:
    reference = load_marks(reference_dir / f"{name}_marks.csv")
    assert reference
    assert mark_mismatches(FIGURES[name].marks(), reference) == []


def test_figure_4_per_seed_input_is_the_overall_stratum_of_the_paper_data(reference_dir: Path) -> None:
    reference = {
        (row["environment"], row["method_group"], int(row["seed"])): (
            float(row["region_delta"]),
            float(row["lpips_out"]),
        )
        for row in _csv(reference_dir / "fig4_data" / "per_seed_metrics.csv")
    }
    ours = {
        (row.environment, row.method_group, row.seed): (row.region_delta, row.lpips_out)
        for row in steering_seeds()
        if row.difficulty == row.topic == "all"
    }
    assert len(reference) == 297
    assert ours == reference


def test_figure_4_matches_its_paper_panel_data(reference_dir: Path) -> None:
    data = reference_dir / "fig4_data"
    environments = {"sana_student": "sana_student_default", "nitro": "nitro_student_default"}
    environments["sana_teacher"] = "sana_teacher_default"
    families = {"L1": "vanilla_l1", "TopK": "topk", "JumpReLU": "jumprelu"}
    inputs = {
        "none": "none",
        "mean": "mean_center_mean",
        "geo": "mean_center_geometric_median",
        "layernorm": "layernorm_sqrt_d",
        "rms": "rms",
    }
    values = steering.display_values()
    for row in _csv(data / "steering_sae.csv"):
        environment, family, normalization = environments[row["env"]], families[row["family"]], inputs[row["input"]]
        for retrieval in ("direct", "contrastive"):
            delta, lpips = values[(environment, family, normalization, retrieval)]
            assert (delta, lpips) == (float(row[f"delta_{retrieval}"]), float(row[f"lpips_{retrieval}"]))
    oracles = {"dense": "dense", "prompt": "prompt_rewrite"}
    for row in _csv(data / "steering_oracles.csv"):
        assert values[(environments[row["env"]], oracles[row["oracle"]], "shared", "shared")] == (
            float(row["delta"]),
            float(row["lpips"]),
        )

    points = {(p.environment, p.family, p.normalization, p.retrieval): p for p in steering.tradeoff_points()}
    rows = _csv(data / "panel_b_points.csv")
    assert len(rows) == len(points) == 90
    for row in rows:
        point = points[(environments[row["env"]], families[row["family"]], inputs[row["input"]], row["retrieval"])]
        assert point.x == pytest.approx(float(row["x"]), rel=1e-5)
        assert point.y == pytest.approx(float(row["y"]), rel=1e-5)

    gains = {(g.family, g.centering, g.environment, g.retrieval): g for g in steering.centering_gains()}
    rows = _csv(data / "panel_c_gains.csv")
    assert len(rows) == len(gains) == 36
    for row in rows:
        gain = gains[(families[row["family"]], inputs[row["centering"]], environments[row["env"]], row["retrieval"])]
        assert gain.gain == pytest.approx(float(row["gain"]), abs=1e-9)
        assert gain.x == pytest.approx(float(row["x"]), abs=1e-9)
    medians = steering.centering_medians()
    for row in _csv(data / "panel_c_medians.csv"):
        assert medians[(families[row["family"]], inputs[row["centering"]])] == pytest.approx(float(row["median_gain"]))


def test_figure_7_matches_its_paper_plot_points(reference_dir: Path) -> None:
    points = {
        (p.environment, p.difficulty, p.topic, p.family, p.retrieval): p for p in category_context.category_points()
    }
    rows = _csv(reference_dir / "fig7_plot_points.csv")
    assert len(rows) == len(points) == 180
    for row in rows:
        point = points[
            (row["environment"], row["difficulty_group"], row["topic_group"], row["family"], row["retrieval"])
        ]
        assert point.mean == pytest.approx(float(row["plot_mean_x1000"]), rel=1e-12)
        assert point.sd == pytest.approx(float(row["plot_sd_x1000"]), rel=1e-9)


def test_figure_3_heatmap_outlines_the_two_highest_medians() -> None:
    assert dictionary_quality.top_cells() == [("mean_center_mean", "topk"), ("mean_center_geometric_median", "topk")]


@pytest.mark.parametrize("name", sorted(PAGE_SIZES))
def test_rendered_figure_is_a_pdf_of_the_paper_size(name: str, rendered_dir: Path) -> None:
    data = (rendered_dir / name).read_bytes()
    assert data.startswith(b"%PDF-")
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    assert match is not None
    width, height = (float(value) for value in match.groups())
    assert (width, height) == pytest.approx(PAGE_SIZES[name], abs=0.01)
