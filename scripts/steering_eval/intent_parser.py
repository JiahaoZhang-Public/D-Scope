"""Intent parsing for multi-edit queries: an LLM turns a source prompt and a free-form edit request into the
(region, target, reference) edit commands that D-Scope takes.

Each command names one region to segment with SAM 3, one target concept, and the reference concept that contrastive
retrieval subtracts from it (``target - reference``, as ``dscope.retrieval.query``: the region with the source
attribute that the edit replaces, otherwise the region noun). A region with two new attributes becomes two
commands. The script sends every query to each model once, records the commands, tokens, cost and latency, and
compares the commands with the hand-written edits used in the multi-edit illustrations. API models go through
OpenRouter (strict JSON schema, low reasoning effort, as the VLM judges). A model given as ``local:<hf id>`` runs on
this machine with transformers (greedy decoding, non-thinking chat template, MPS when available); it has no schema
enforcement, so the instruction also states the JSON format (FORMAT) and the reply is parsed leniently. Rows of the
models run replace their earlier rows in commands.csv; other models' rows are kept.

    python -m scripts.steering_eval.intent_parser \
        --cases configs/steering_eval/cases.csv --queries configs/steering_eval/queries.csv --out <intent_parser/>
    python scripts/steering_eval/intent_parser.py ... --models local:Qwen/Qwen3.5-0.8B
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MODELS = ["openai/gpt-6-luna", "anthropic/claude-haiku-5.5"]
SYSTEM = (
    "You convert an image-editing request into edit commands for a region-wise editor. The editor regenerates the "
    "image from its source prompt and changes one region at a time: for each command it segments the region named "
    "by `region` and pushes it from the concept `reference` towards the concept `target`.\n"
    "Rules:\n"
    "- `region`: the noun for the object or part to change, as named in the source prompt (one or two words).\n"
    "- `target`: one new attribute followed by the region noun, e.g. `red dress`.\n"
    "- `reference`: the region as it is before the edit. If the source prompt gives the region an attribute that the "
    "target replaces (e.g. `blue mailbox` when the target is `yellow mailbox`), write the region with that attribute; "
    "otherwise write the region noun alone.\n"
    "- One command per new attribute: if a region gets two attributes, write two commands with the same region.\n"
    "- Write no command for anything the user wants kept or does not mention."
)
FORMAT = 'Reply with JSON only, no other text: {"edits": [{"region": "...", "target": "...", "reference": "..."}, ...]}'
# One worked example (not one of the six queries), given to local models with --example.
EXAMPLE = (
    "Example.\nSource prompt: a blue mailbox beside a wooden fence\n"
    "Edit request: Make the mailbox yellow and give the fence stripes and a white colour.\n"
    'Reply: {"edits": [{"region": "mailbox", "target": "yellow mailbox", "reference": "blue mailbox"}, '
    '{"region": "fence", "target": "striped fence", "reference": "fence"}, '
    '{"region": "fence", "target": "white fence", "reference": "fence"}]}'
)
SCHEMA = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "region": {"type": "string"},
                    "target": {"type": "string"},
                    "reference": {"type": "string"},
                },
                "required": ["region", "target", "reference"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["edits"],
    "additionalProperties": False,
}


def payload(model: str, prompt: str, query: str) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Source prompt: {prompt}\nEdit request: {query}"},
        ],
        "max_tokens": 1024,
        "reasoning": {"effort": "low"},
        "provider": {"require_parameters": True},
        "response_format": {"type": "json_schema", "json_schema": {"name": "edits", "strict": True, "schema": SCHEMA}},
    }


def normalise(edits: list[dict[str, str]]) -> list[tuple[str, ...]]:
    return sorted(tuple(e[key].strip().lower() for key in ("region", "target", "reference")) for e in edits)


def call(model: str, prompt: str, query: str, key: str) -> dict[str, Any]:
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload(model, prompt, query)).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: " + exc.read().decode()[:300].replace(key, "[REDACTED]")}
    usage = result.get("usage", {})
    text = result["choices"][0]["message"]["content"]
    return {
        "edits": json.loads(text)["edits"],
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cost_usd": usage.get("cost"),
        "seconds": round(time.perf_counter() - started, 2),
        "provider": result.get("provider"),
        "error": None,
    }


def parse_reply(text: str) -> list[dict[str, str]]:
    """The edits in a free-text reply: the outermost JSON object (code fences and prose around it are ignored)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    edits = json.loads(text[start : end + 1])["edits"]
    if not isinstance(edits, list) or not all(
        isinstance(e, dict) and {"region", "target", "reference"} <= set(e) for e in edits
    ):
        raise ValueError("edits do not have the region, target and reference fields")
    return [{key: str(e[key]) for key in ("region", "target", "reference")} for e in edits]


class LocalModel:
    """A small chat model on this machine (transformers; greedy decoding without thinking)."""

    def __init__(self, model_id: str, example: bool = False) -> None:
        self.system = SYSTEM + "\n" + FORMAT + ("\n\n" + EXAMPLE if example else "")
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(self.device)
        self.model.eval()
        self.load_seconds = round(time.perf_counter() - started, 2)

    def __call__(self, prompt: str, query: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"Source prompt: {prompt}\nEdit request: {query}"},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
        ).to(self.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=400, do_sample=False)
        new = output[0, inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        row: dict[str, Any] = {
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "completion_tokens": int(new.shape[0]),
            "cost_usd": 0.0,
            "seconds": round(time.perf_counter() - started, 2),
            "provider": f"local ({self.device})",
            "response_text": text,
        }
        try:
            row.update(edits=parse_reply(text), error=None)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            row.update(edits=None, error=f"{type(exc).__name__}: {exc}")
        return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True, help="multi-edit cases.csv (prompt and the two edits)")
    parser.add_argument("--queries", type=Path, required=True, help="case_id,query")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=MODELS, help="OpenRouter ids, or local:<hf id>")
    parser.add_argument("--example", action="store_true", help="give local models the worked EXAMPLE")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    cases = {row["case_id"]: row for row in csv.DictReader(args.cases.open())}
    queries = list(csv.DictReader(args.queries.open()))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in args.models:
        local = LocalModel(model.removeprefix("local:"), args.example) if model.startswith("local:") else None
        label = model.split("/")[-1] + (" + example" if local and args.example else "")
        if local is not None:
            print(f"{model} loaded in {local.load_seconds} s on {local.device}", flush=True)
        for item in queries:
            case = cases[item["case_id"]]
            # The multi-edit runs subtract the region word (no source prompt gives a replaced attribute).
            expected = normalise(
                [
                    {"region": case[f"region_{k}"], "target": case[f"target_{k}"], "reference": case[f"region_{k}"]}
                    for k in (1, 2)
                ]
            )
            result = local(case["prompt"], item["query"]) if local else call(model, case["prompt"], item["query"], key)
            got = normalise(result["edits"]) if result["error"] is None else None
            rows.append(
                {
                    "model": label,
                    "case_id": item["case_id"],
                    "source_prompt": case["prompt"],
                    "query": item["query"],
                    "edits": json.dumps(result.get("edits")),
                    "matches_hand_written": got == expected,
                    **{k: v for k, v in result.items() if k != "edits"},
                }
            )
            print(model, item["case_id"], result.get("edits") or result["error"], flush=True)
    path = args.out / "commands.csv"
    run = {row["model"] for row in rows}
    kept = [row for row in csv.DictReader(path.open())] if path.exists() else []
    rows = [row for row in kept if row["model"] not in run] + rows
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "instruction.txt").write_text(
        SYSTEM
        + "\n\nLocal models (no schema enforcement) also get this line:\n"
        + FORMAT
        + "\n\nand, with --example (model label '+ example'), this worked example:\n"
        + EXAMPLE
        + "\n"
    )


if __name__ == "__main__":
    main()
