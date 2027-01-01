"""Regression tests for audit findings DA-06, DA-10, DA-11, DA-12 and DA-34."""

from __future__ import annotations


import pytest

from orchestrator.infrastructure import verification_checks as checks

pytestmark = pytest.mark.unit


# ── DA-10: generated code runs without the user's keys or home folder ────────


async def test_build_check_hides_api_keys_from_generated_code(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-CANARY")
    code = "import os\nassert 'OPENROUTER_API_KEY' not in os.environ, 'key visible'\n"

    ok, reason = await checks._make_build_check().run(code)

    assert ok, reason


async def test_build_check_hides_the_home_folder_from_generated_code(monkeypatch, tmp_path):
    (tmp_path / "private.txt").write_text("x", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    code = "import pathlib\nassert not (pathlib.Path.home() / 'private.txt').exists(), 'visible'\n"

    ok, reason = await checks._make_build_check().run(code)

    assert ok, reason
