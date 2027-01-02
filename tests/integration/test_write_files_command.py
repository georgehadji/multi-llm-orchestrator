"""`write-files` with the real engine and a fake model."""

from __future__ import annotations

import argparse
import json

import pytest

from orchestrator.commands import write_files
from orchestrator.infrastructure.llm_client import APIResponse, UnifiedClient

pytestmark = pytest.mark.integration

MAP = "advance(x::Float64, k::Float64) = mod2pi(x + k * sin(x))\n"
MAIN = 'include("map.jl")\nprintln("x: ", advance(1.0, 2.0))\n'
SPEC = {
    "description": "A Julia program for the sine map",
    "success_criteria": "It prints x",
    "language": "julia",
    "budget_usd": 0.5,
    "files": [
        {"path": "map.jl", "prompt": "FILE-MAP: define advance"},
        {"path": "main.jl", "prompt": "FILE-MAIN: print one step", "depends_on": ["map.jl"]},
    ],
}


def _run(tmp_path, spec):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    parser = argparse.ArgumentParser()
    write_files.register(parser.add_subparsers())
    args = parser.parse_args(["write-files", str(path), "--output-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as stopped:
        args.func(args)
    return stopped.value.code


@pytest.fixture
def prompts(monkeypatch, tmp_path):
    seen: list[str] = []

    async def call(self, model, prompt, system="", **_):
        seen.append(prompt)
        if "Score this output" in prompt:
            text = '{"score": 0.95, "issues": []}'
        else:
            text = MAIN if "FILE-MAIN" in prompt else MAP
        return APIResponse(text=text, input_tokens=9, output_tokens=9, model=model, cost_usd=0.001)

    monkeypatch.setattr(UnifiedClient, "call", call)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-fake")
    monkeypatch.setenv("ORCH_NO_CHECKPOINT_ACK", "true")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    return seen


def test_writes_exactly_the_files_of_the_spec(tmp_path, prompts):
    assert _run(tmp_path, SPEC) == 0
    out = tmp_path / "out"
    assert {p.name for p in out.glob("*.jl")} == {"map.jl", "main.jl"}
    assert (out / "map.jl").read_text(encoding="utf-8").strip() == MAP.strip()
    assert (out / "main.jl").read_text(encoding="utf-8").strip() == MAIN.strip()
    assert any("FILE-MAIN" in prompt and "mod2pi" in prompt for prompt in prompts)
    report = json.loads((out / write_files.REPORT).read_text(encoding="utf-8"))
    assert [f["path"] for f in report["files"]] == ["map.jl", "main.jl"]
    assert all(f["written"] for f in report["files"])
    assert report["cost_usd"] > 0


def test_without_an_acknowledged_checkpoint_nothing_is_written(tmp_path, prompts, monkeypatch):
    monkeypatch.delenv("ORCH_NO_CHECKPOINT_ACK")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "true")
    assert _run(tmp_path, SPEC) == 1
    assert not prompts
    assert not list((tmp_path / "out").glob("*.jl"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"files": []}, "files"),
        ({"files": [{"path": "../main.jl", "prompt": "x"}]}, "../main.jl"),
        ({"files": [{"path": "/etc/main.jl", "prompt": "x"}]}, "/etc/main.jl"),
        ({"files": [{"path": "a.jl", "prompt": ""}]}, "prompt"),
        ({"files": [{"path": "a.jl", "prompt": "x"}, {"path": "a.jl", "prompt": "y"}]}, "twice"),
        ({"files": [{"path": "a.jl", "prompt": "x", "depends_on": ["b.jl"]}]}, "b.jl"),
        ({"budget_usd": 0}, "budget_usd"),
        ({"budget_usd": None}, "budget_usd"),
        ({"description": ""}, "description"),
    ],
)
def test_a_bad_spec_is_refused_before_any_model_call(tmp_path, prompts, capsys, change, message):
    assert _run(tmp_path, {**SPEC, **change}) == 2
    assert message in capsys.readouterr().err
    assert not prompts
