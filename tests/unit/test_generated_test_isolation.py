"""Code that the pytest validator runs sees no secrets."""

import pytest

from orchestrator.quality import validators

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["AUDIT_FAKE_API_KEY", "DATABASE_URL", "AUDIT_PLAIN_NAME"])
def test_generated_code_does_not_see_the_users_environment(monkeypatch, name):
    monkeypatch.setenv(name, "audit-fake-value")
    code = (
        "import os\n"
        "found = [k for k, v in os.environ.items() if v == 'audit-fake-value']\n"
        "assert not found, found\n"
    )

    result = validators.validate_pytest(code)

    assert result.passed, result.details
    assert "passed" in result.details


def test_generated_code_gets_a_temporary_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "marker").write_text("x")
    code = (
        "import pathlib, tempfile\n"
        "assert not (pathlib.Path.home() / 'marker').exists()\n"
        "tempfile.TemporaryFile().close()\n"
    )

    result = validators.validate_pytest(code)

    assert result.passed, result.details
