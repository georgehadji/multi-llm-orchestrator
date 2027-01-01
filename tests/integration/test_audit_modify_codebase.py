"""End-to-end regression test for DA-02: `modify` edits the file or changes nothing."""

from __future__ import annotations

import json

import pytest

from orchestrator.budget import Budget
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager

pytestmark = pytest.mark.integration

ORIGINAL = "def add(a, b):\n    return a - b\n\n\ndef keep():\n    return 1\n"
EDIT = "<<<<<<< SEARCH\n    return a - b\n=======\n    return a + b\n>>>>>>> REPLACE"
PLAN = {
    "tasks": [{"id": "t1", "type": "modify_file", "prompt": "fix add", "target_path": "calc.py"}]
}


@pytest.fixture
async def modify(tmp_path, monkeypatch):
    """Run the real modify flow with a fake model; return the file text and the prompts."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(ORIGINAL, encoding="utf-8")
    orch = Orchestrator(
        budget=Budget(max_usd=5),
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
    )

    async def _run(answer: str):
        prompts = []

        async def call(model=None, prompt="", system="", **_k):
            system = system or ""
            if "modification plan" in system:
                text = json.dumps(PLAN)
            elif "reviewer" in system.lower() or "evaluat" in system.lower():
                text = '{"score": 0.95, "issues": []}'
            else:
                prompts.append(prompt)
                text = answer
            return APIResponse(text, model, 1, 1, 0.0)

        orch.client.call = call
        error = None
        try:
            await orch.modify_codebase(repo, "fix add")
        except RuntimeError as exc:
            error = exc
        return (repo / "calc.py").read_text(encoding="utf-8"), prompts, error

    yield _run
    await orch.state_mgr.close()
    await orch.cache.close()


async def test_modify_shows_the_model_the_file_and_applies_its_edit(modify):
    text, prompts, error = await modify(EDIT)

    assert error is None
    assert text == ORIGINAL.replace("a - b", "a + b")
    assert ORIGINAL.strip() in prompts[0]


async def test_modify_changes_nothing_when_the_answer_holds_no_edit(modify):
    text, _prompts, error = await modify("I cannot make that change.")

    assert error is not None
    assert text == ORIGINAL
