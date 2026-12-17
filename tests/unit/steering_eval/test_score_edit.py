"""The standalone scorer compares each edit with the matching source and target."""

import json
import sys

from PIL import Image
from scripts import score_edit


def test_score_uses_prompt_pairs_and_original_mask(tmp_path, monkeypatch):
    mask = Image.new("L", (80, 80))
    mask.paste(255, (30, 30, 50, 50))
    mask.save(tmp_path / "mask.png")
    summary = {
        "mask": {"path": str(tmp_path / "mask.png")},
        "retrieval": {"target": "blue door", "encoder": {"model": "toy", "revision": "test"}},
        "baseline_saved": True,
        "manifest_path": "manifest.jsonl",
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    rows = []
    for i, value in enumerate([10, 60]):
        for kind, blue in [("baseline", value), ("steered", value + 15)]:
            path = tmp_path / f"{i}-{kind}.png"
            Image.new("RGB", (80, 80), (0, 0, blue)).save(path)
            rows.append(dict(kind=kind, prompt_index=i, path=str(path), feature_id=2, rho=0.1))
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    class Scorer:
        def score_many(self, images, texts, *, batch_size):
            assert texts == ["blue door", "blue door"]
            assert all(image.width < 80 for image in images)
            return [image.getpixel((0, 0))[2] for image in images]

    class Distance:
        def outside_lpips(self, source, edited, outside):
            assert not outside[19, 40] and outside[17, 40]
            return 0.125

    monkeypatch.setattr(score_edit, "SiglipScorer", lambda **kwargs: Scorer())
    monkeypatch.setattr(score_edit, "LpipsOutside", Distance)
    monkeypatch.setattr(sys, "argv", ["score_edit", str(tmp_path)])
    score_edit.main()
    results = json.loads((tmp_path / "scores.json").read_text())
    assert [r["region_delta"] for r in results] == [15, 15]
    assert [r["lpips_out"] for r in results] == [0.125, 0.125]
