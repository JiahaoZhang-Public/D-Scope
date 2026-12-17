from __future__ import annotations

import io
import json
import runpy
import urllib.request
from pathlib import Path

import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[3] / "scripts/steering_eval/pilot_api.py"))
call = api["call"]


@pytest.mark.parametrize(
    "answer,has_error",
    [
        ('{"description":"red fabric"}', False),
        ('```json\n{"description":"red fabric"}\n```', True),
        ("invalid json", True),
    ],
)
def test_paid_response_cost_survives_output_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str, has_error: bool
) -> None:
    (tmp_path / "patch.png").write_bytes(b"fixture")
    response = {
        "id": "gen-fixture",
        "usage": {"cost": 0.0123, "prompt_tokens": 20, "completion_tokens": 8},
        "choices": [{"message": {"content": answer}}],
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(json.dumps(response).encode()))
    row = call(
        {"purpose": "annotation", "id": "example", "images": ["patch.png"]}, "example/model", "test-key", tmp_path
    )
    assert row["cost_usd"] == 0.0123
    assert row["response_id"] == "gen-fixture"
    assert row["usage"]["prompt_tokens"] == 20
    assert bool(row["error"]) is has_error


def test_payload_requires_schema_and_blinds_judge(tmp_path: Path) -> None:
    (tmp_path / "image.png").write_bytes(b"fixture")
    job = {
        "purpose": "judge",
        "query": "striped hexagon",
        "images": ["image.png"] * 3,
        "sae_id": "private-sae",
        "method": "private-method",
        "rho": 0.75,
    }
    payload = api["make_payload"](job, api["MODELS"][0], tmp_path)
    output_format = payload["response_format"]
    assert output_format["type"] == "json_schema"
    assert output_format["json_schema"]["strict"] is True
    assert output_format["json_schema"]["schema"]["additionalProperties"] is False
    assert payload["provider"]["require_parameters"] is True
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert sum(message["role"] == "assistant" for message in messages) == 3
    text = json.dumps(messages)
    assert "English" in text and "no Markdown" in text
    assert "private-sae" not in text and "private-method" not in text
    assert "0.75" not in text


def test_annotation_examples_and_removed_sentence(tmp_path: Path) -> None:
    payload = api["make_payload"]({"purpose": "annotation", "images": []}, api["MODELS"][1], tmp_path)
    text = json.dumps(payload["messages"])
    assert "Do not infer benchmark targets" not in text
    assert "discuss steering" not in text
    assert sum(message["role"] == "assistant" for message in payload["messages"]) == 2
    for _, answer in api["ANNOTATION_EXAMPLES"]:
        api["validate_output"](answer, "annotation")
    for _, answer in api["JUDGE_EXAMPLES"]:
        api["validate_output"](answer, "judge")


@pytest.mark.parametrize(
    "answer",
    [
        {"description": "word " * 26},
        {"description": "red fabric", "extra": True},
    ],
)
def test_annotation_rejects_long_or_extra_fields(answer: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        api["validate_output"](answer, "annotation")


def test_judge_rejects_boolean_score() -> None:
    with pytest.raises(ValueError):
        api["validate_output"](
            {
                "target_success": True,
                "object_preservation": 2,
                "outside_preservation": 2,
                "explanation": "The object is preserved.",
            },
            "judge",
        )


def test_resume_preserves_charges_and_exports_both_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = tmp_path / "inputs"
    output = tmp_path / "output"
    inputs.mkdir()
    output.mkdir()
    (inputs / "jobs.json").write_text(json.dumps([{"id": "feature-7", "purpose": "annotation", "images": []}]))
    old = {"task_id": "old", "model": "old", "purpose": "annotation", "cost_usd": 0.5, "error": "invalid JSON"}
    (output / "api_usage.jsonl").write_text(json.dumps(old) + "\n")
    (output / "key_usage_before.json").write_text('{"usage": 0.0}')
    balances = iter([0.5, 0.7])
    globals_ = api["main"].__globals__
    monkeypatch.setitem(globals_, "api_get", lambda *_args: {"data": {"usage": next(balances)}})

    def fake_call(job, model, key, image_root, experiment):
        return {
            "task_id": experiment + ":" + model + ":" + job["id"],
            "experiment": experiment,
            "model": model,
            "purpose": "annotation",
            "sae_id": "sae",
            "feature_id": 7,
            "output": {"description": model},
            "cost_usd": 0.1,
            "error": None,
            "request_started_at": 1.0,
            "wall_seconds": 0.1,
        }

    monkeypatch.setitem(globals_, "call", fake_call)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "sys.argv",
        [
            "pilot_api",
            "--inputs",
            str(inputs),
            "--output",
            str(output),
            "--experiment",
            "new",
            "--workers-per-model",
            "1",
        ],
    )
    api["main"]()
    summary = json.loads((output / "api_cost_summary.json").read_text())
    assert summary["known_cost_usd"] == pytest.approx(0.7)
    assert summary["calls"] == 3
    assert summary["key_usage_before"] == 0.0
    for model in api["MODELS"]:
        path = output / "annotations/new" / (model.split("/")[-1] + ".jsonl")
        record = json.loads(path.read_text())
        assert record == {"sae_id": "sae", "feature_id": 7, "description": model}


def test_retry_does_not_resubmit_provider_content_rejections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "jobs.json").write_text(json.dumps([{"id": "blocked", "purpose": "annotation", "images": []}]))
    rows = [
        {
            "task_id": "trial:" + model + ":blocked",
            "experiment": "trial",
            "model": model,
            "purpose": "annotation",
            "cost_usd": None,
            "error": 'HTTP 403: {"error":{"message":"This request contains prohibited content."}}',
        }
        for model in api["MODELS"]
    ]
    (tmp_path / "api_usage.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    globals_ = api["main"].__globals__
    monkeypatch.setitem(globals_, "api_get", lambda *_args: {"data": {"usage": 0.0}})

    def unexpected_call(*args):
        pytest.fail("A provider content rejection must not be automatically retried")

    monkeypatch.setitem(globals_, "call", unexpected_call)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "sys.argv",
        [
            "pilot_api",
            "--inputs",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--experiment",
            "trial",
            "--retry-errors",
        ],
    )
    api["main"]()
    summary = json.loads((tmp_path / "api_cost_summary.json").read_text())
    assert summary["calls"] == 2
    assert summary["unresolved_cost_calls"] == 2
    assert summary["latest_task_errors"] == 2
