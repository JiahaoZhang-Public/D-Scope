"""Score a masked, text-retrieved `dscope steer --rho` run from the same working directory."""

import argparse
import json
from pathlib import Path

from PIL import Image

from dscope.bench.metrics.masks import bbox_with_margin, binarize, dilate, load_mask
from dscope.bench.metrics.preservation import LpipsOutside
from dscope.bench.metrics.region_score import SiglipScorer, batched_region_deltas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    if not (summary.get("retrieval") and summary.get("mask") and summary.get("baseline_saved")):
        parser.error("Use --query, --index and --mask and keep the baseline when running dscope steer.")
    rows = [json.loads(line) for line in (args.run / summary["manifest_path"]).read_text().splitlines()]
    sources = {row["prompt_index"]: row["path"] for row in rows if row["kind"] == "baseline"}
    mask = binarize(load_mask(summary["mask"]["path"]))
    box = bbox_with_margin(mask, 0.15)
    outside = ~dilate(mask, 12)
    if not outside.any():
        parser.error("The dilated mask leaves no outside pixels for LPIPS-out.")
    query = summary["retrieval"]
    scorer = SiglipScorer(model_id=query["encoder"]["model"], revision=query["encoder"]["revision"])
    lpips = LpipsOutside()
    scores = []
    for row in rows:
        if row["kind"] != "steered":
            continue
        i = row["prompt_index"]
        with Image.open(sources[i]) as source, Image.open(row["path"]) as edited:
            delta = batched_region_deltas(scorer, [source], [edited], [box], [query["target"]], batch_size=2)[0]
            distance = lpips.outside_lpips(source, edited, outside)
        scores.append(
            {
                "prompt_index": i,
                "feature_id": row["feature_id"],
                "rho": row["rho"],
                "region_delta": delta,
                "lpips_out": distance,
            }
        )
    result = json.dumps(scores, indent=2, allow_nan=False)
    (args.run / "scores.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
