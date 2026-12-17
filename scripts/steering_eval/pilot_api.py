"""Optional visual judging with structured responses and cost reporting."""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

MODELS = ["openai/gpt-6-luna", "anthropic/claude-haiku-5.5"]
ANNOTATOR = (
    "Name one visible concept or low-level pattern shared across these eight image patches. "
    "Write one English noun phrase, ideally 5–15 words and never more than 25. "
    "Use only visible evidence. Do not list the patches separately. "
    "If no coherent pattern is shared, write 'No clear shared visual concept.' "
    "Return JSON only, matching the schema: no Markdown, code fences, or extra text."
)
JUDGE = (
    "Image 1 is the source, image 2 the edit, and image 3 the aligned target mask (white = target). "
    "Score each dimension independently with integers 0, 1, or 2. "
    "target_success: target attribute absent / partial or unclear / clearly present in the edited image. "
    "Judge its presence, even if it already existed in the source. "
    "object_preservation: object identity or structure lost / partly preserved / preserved, "
    "apart from the requested attribute. "
    "outside_preservation: major / minor / no unintended change outside the mask. "
    "Give an English explanation of at most 35 words. "
    "Return JSON only, matching the schema: no Markdown, code fences, or extra text."
)
ANNOTATION_EXAMPLES = [
    (
        "Illustrative example: eight patches show soft round highlights against dark backgrounds.",
        {"description": "Soft, defocused circular light spots against dark backgrounds."},
    ),
    (
        "Illustrative example: the patches contain unrelated objects and textures with no consistent pattern.",
        {"description": "No clear shared visual concept."},
    ),
]
JUDGE_EXAMPLES = [
    (
        "Illustrative example. Query: striped hexagon. The edit adds clear stripes, "
        "preserves the hexagon outline, and leaves the background unchanged.",
        {
            "target_success": 2,
            "object_preservation": 2,
            "outside_preservation": 2,
            "explanation": "The hexagon has clear stripes; its outline and the background are preserved.",
        },
    ),
    (
        "Illustrative example. Query: glowing ring. The ring still does not glow and its shape "
        "is unchanged, but the background is extensively replaced.",
        {
            "target_success": 0,
            "object_preservation": 2,
            "outside_preservation": 0,
            "explanation": "The ring remains intact but does not glow, and the background changes substantially.",
        },
    ),
    (
        "Illustrative example. Query: transparent pyramid. Transparency is faint, the pyramid's "
        "edges are slightly warped, and the background has a small color shift.",
        {
            "target_success": 1,
            "object_preservation": 1,
            "outside_preservation": 1,
            "explanation": "Transparency is partial, with slight shape distortion and a small background color shift.",
        },
    ),
]
ANNOTATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"description": {"type": "string", "description": "English visual description, at most 25 words."}},
    "required": ["description"],
    "additionalProperties": False,
}
JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_success": {"type": "integer", "enum": [0, 1, 2]},
        "object_preservation": {"type": "integer", "enum": [0, 1, 2]},
        "outside_preservation": {"type": "integer", "enum": [0, 1, 2]},
        "explanation": {"type": "string", "description": "English explanation, at most 35 words."},
    },
    "required": ["target_success", "object_preservation", "outside_preservation", "explanation"],
    "additionalProperties": False,
}

CARD_JUDGE = (
    "Judge the visible patches as evidence for the target query beyond its reference concept. "
    "Score independently with integers 0, 1, or 2: attribute_support = absent/opposing, weak/mixed, clear; "
    "reference_support = object/context absent, partial, clear; "
    "evidence_consistency = inconsistent, partially shared, consistently shared. "
    "A color or texture can support the attribute even when the reference object is absent. "
    "Use visible evidence only. English output; explanation at most 35 words. "
    "JSON only; no Markdown, code fences or extra text."
)
CARD_EXAMPLES = [
    (
        "Query: striped hexagon. Reference: hexagon. All patches show stripes on unrelated objects.",
        {
            "attribute_support": 2,
            "reference_support": 0,
            "evidence_consistency": 2,
            "explanation": "Stripes are consistent across patches, but no hexagon is visible.",
        },
    ),
    (
        "Query: transparent pyramid. Reference: pyramid. Solid opaque pyramids appear throughout.",
        {
            "attribute_support": 0,
            "reference_support": 2,
            "evidence_consistency": 2,
            "explanation": "Pyramids are consistently visible, but they appear opaque.",
        },
    ),
]
CARD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{
            name: {"type": "integer", "enum": [0, 1, 2]}
            for name in ("attribute_support", "reference_support", "evidence_consistency")
        },
        "explanation": {"type": "string", "description": "English explanation, at most 35 words."},
    },
    "required": ["attribute_support", "reference_support", "evidence_consistency", "explanation"],
    "additionalProperties": False,
}


def make_payload(job: dict[str, Any], model: str, image_root: Path) -> dict[str, Any]:
    annotation = job["purpose"] == "annotation"
    card = job["purpose"] == "card"
    prompt = ANNOTATOR if annotation else CARD_JUDGE if card else JUDGE
    examples = ANNOTATION_EXAMPLES if annotation else CARD_EXAMPLES if card else JUDGE_EXAMPLES
    messages: list[dict[str, Any]] = [{"role": "system", "content": prompt}]
    for example, answer in examples:
        messages.extend(
            [
                {"role": "user", "content": example},
                {"role": "assistant", "content": json.dumps(answer)},
            ]
        )
    text = "Describe these eight patches." if annotation else "Target query: " + job["query"]
    if card:
        text += "\nReference concept: " + job["reference"]
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for path in job["images"]:
        encoded = base64.b64encode((image_root / path).read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
    messages.append({"role": "user", "content": content})
    return {
        "model": model,
        "messages": messages,
        "max_tokens": 1024,
        "reasoning": {"effort": "low"},
        "provider": {"require_parameters": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": job["purpose"],
                "strict": True,
                "schema": ANNOTATION_SCHEMA if annotation else CARD_SCHEMA if card else JUDGE_SCHEMA,
            },
        },
    }


def validate_output(answer: Any, purpose: str) -> None:
    schema = ANNOTATION_SCHEMA if purpose == "annotation" else CARD_SCHEMA if purpose == "card" else JUDGE_SCHEMA
    if not isinstance(answer, dict) or set(answer) != set(schema["required"]):
        raise ValueError("Response fields do not match the requested schema")
    field, limit = ("description", 25) if purpose == "annotation" else ("explanation", 35)
    text = answer[field]
    if not isinstance(text, str) or not text.strip() or len(text.split()) > limit:
        raise ValueError(f"{field} must be nonempty and no longer than {limit} words")
    if purpose != "annotation" and any(
        type(answer[name]) is not int or answer[name] not in (0, 1, 2)
        for name in schema["required"]
        if name != "explanation"
    ):
        raise ValueError("Judge scores must be integers in 0, 1, 2")


def api_get(path: str, key: str) -> dict[str, Any]:
    request = urllib.request.Request("https://openrouter.ai/api/v1/" + path, headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(request, timeout=30) as response:
        return dict(json.load(response))


def call(job: dict[str, Any], model: str, key: str, image_root: Path, experiment: str = "fewshot") -> dict[str, Any]:
    payload = make_payload(job, model, image_root)
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    row: dict[str, Any] = {
        "task_id": experiment + ":" + model + ":" + job["id"],
        "experiment": experiment,
        "model": model,
        "purpose": job["purpose"],
    }
    for field in ("sae_id", "feature_id", "case_id", "evaluation_id"):
        if field in job:
            row[field] = job[field]
    row["request_started_at"] = time.time()
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
        row.update(response_id=result.get("id"), usage=result.get("usage", {}), error=None)
        cost = row["usage"].get("cost")
        if cost is None and row["response_id"]:
            metadata = api_get("generation?" + urllib.parse.urlencode({"id": row["response_id"]}), key)["data"]
            cost = metadata.get("total_cost")
        row["cost_usd"] = cost
        response_text = result["choices"][0]["message"]["content"]
        row["response_text"] = response_text
        row["finish_reason"] = result["choices"][0].get("finish_reason")
        answer = json.loads(response_text)
        row["output"] = answer
        validate_output(answer, job["purpose"])
    except urllib.error.HTTPError as exc:
        row.update(error=f"HTTP {exc.code}: " + exc.read().decode()[:500].replace(key, "[REDACTED]"), cost_usd=None)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        row.setdefault("cost_usd", None)
    row["wall_seconds"] = time.perf_counter() - started
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers-per-model", type=int, default=32)
    parser.add_argument("--experiment", required=True, help="Separate changed prompts or concurrency trials.")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = args.output / "api_usage.jsonl"
    previous = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    latest = {row["task_id"]: row for row in previous}
    done = {task for task, row in latest.items() if not args.retry_errors or not row.get("error")}
    done.update(
        task
        for task, row in latest.items()
        if str(row.get("error", "")).startswith("HTTP 403:") and "prohibited content" in str(row.get("error", ""))
    )
    baseline = api_get("key", key)["data"]
    baseline_path = args.output / "key_usage_before.json"
    if not baseline_path.exists():
        baseline_path.write_text(json.dumps({k: baseline.get(k) for k in ["usage", "usage_daily", "limit_remaining"]}))
    jobs = json.loads((args.inputs / "jobs.json").read_text())
    started = time.perf_counter()
    batch_rows = []
    known = sum(float(row["cost_usd"]) for row in previous if row.get("cost_usd") is not None)
    pools = {model: ThreadPoolExecutor(max_workers=args.workers_per_model) for model in MODELS}
    try:
        with ledger.open("a") as log:
            futures = [
                pools[model].submit(call, job, model, key, args.inputs, args.experiment)
                for model in MODELS
                for job in jobs
                if args.experiment + ":" + model + ":" + job["id"] not in done
            ]
            for future in as_completed(futures):
                row = future.result()
                log.write(json.dumps(row) + "\n")
                log.flush()
                previous.append(row)
                batch_rows.append(row)
                if row.get("cost_usd") is not None:
                    known += float(row["cost_usd"])
                print(
                    json.dumps(
                        {"completed": len(batch_rows), "cumulative_cost_usd": known, "last_error": row.get("error")}
                    ),
                    flush=True,
                )
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True)
    batch_summary: dict[str, Any] = {
        "experiment": args.experiment,
        "calls": len(batch_rows),
        "wall_seconds": time.perf_counter() - started,
        "workers_per_model": args.workers_per_model,
        "cost_usd": sum(float(row["cost_usd"]) for row in batch_rows if row.get("cost_usd") is not None),
        "errors": sum(bool(row.get("error")) for row in batch_rows),
    }
    for model in MODELS:
        model_rows = [row for row in batch_rows if row["model"] == model]
        events = [(row["request_started_at"], 1) for row in model_rows]
        events += [(row["request_started_at"] + row["wall_seconds"], -1) for row in model_rows]
        active = peak = 0
        for _, delta in sorted(events):
            active += delta
            peak = max(peak, active)
        batch_summary[model] = {
            "calls": len(model_rows),
            "peak_requests": peak,
            "errors": sum(bool(row.get("error")) for row in model_rows),
        }
        latest_model = [
            row
            for row in {r["task_id"]: r for r in previous}.values()
            if row.get("experiment") == args.experiment
            and row["model"] == model
            and row["purpose"] == "annotation"
            and not row.get("error")
        ]
        destination = args.output / "annotations" / args.experiment
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / (model.split("/")[-1] + ".jsonl")).open("w") as output:
            for row in latest_model:
                output.write(
                    json.dumps(
                        {
                            "sae_id": row.get("sae_id"),
                            "feature_id": row.get("feature_id"),
                            "description": row["output"]["description"],
                        }
                    )
                    + "\n"
                )
    (args.output / (args.experiment + "-summary.json")).write_text(json.dumps(batch_summary, indent=2))
    after = api_get("key", key)["data"]
    summary = {
        "calls": len(previous),
        "known_cost_usd": known,
        "unresolved_cost_calls": sum(row.get("cost_usd") is None for row in previous),
        "errors": sum(bool(row.get("error")) for row in previous),
        "wall_seconds": time.perf_counter() - started,
        "workers_per_model": args.workers_per_model,
        "max_total_concurrency": args.workers_per_model * len(MODELS),
        "key_usage_after": after.get("usage"),
        "key_usage_before": json.loads(baseline_path.read_text()).get("usage"),
        "latest_task_errors": sum(bool(row.get("error")) for row in {r["task_id"]: r for r in previous}.values()),
        "last_experiment": args.experiment,
        "prompt_tokens_total": sum(row.get("usage", {}).get("prompt_tokens", 0) for row in previous),
        "completion_tokens_total": sum(row.get("usage", {}).get("completion_tokens", 0) for row in previous),
    }
    (args.output / "api_cost_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
