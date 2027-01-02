"""A plain `pip install` must bring every package that starting the program imports."""

import re
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

pytestmark = pytest.mark.unit

_PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_packages_of_the_codebase_reader_are_runtime_dependencies() -> None:
    """codebase/reader.py imports networkx at import time; its pagerank needs numpy and scipy."""
    project = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]
    names = {re.match(r"[\w-]+", line)[0] for line in project["dependencies"]}
    assert {"networkx", "numpy", "scipy"} <= names
