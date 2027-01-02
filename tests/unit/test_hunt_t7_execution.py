"""
T7 (execution & filesystem surface) proof-of-defect and no-regression tests.

One VERIFIED DEFECT from docs/hunts/t7-execution/inventory.md:

C1 — orchestrator/appbuilder/verifier.py had silently diverged from the
     canonical orchestrator/app_verifier.py (the module orchestrator/
     appbuilder/builder.py::AppBuilder actually constructs its verifier
     from). The appbuilder/ copy was missing a fix: verify_local() builds
     a `requirements.txt` path and passes it to `subprocess.run(...,
     cwd=output_dir)` for `pip install -r <path>`. If that path is
     relative, the subprocess resolves it a SECOND time against
     `cwd=output_dir`, double-nesting and failing to find the file. The
     canonical module fixes this with `str(req_file.resolve())`; the
     appbuilder/ copy still used the unresolved `str(req_file)`.

     Because orchestrator/appbuilder/__init__.py does
     `from .verifier import *` *after* `from .builder import *`, this
     divergence also meant `orchestrator.appbuilder.AppVerifier` — the
     package's own public name — resolved to the buggy class, even though
     `AppBuilder` itself (in builder.py) always constructed the correct,
     canonical one directly.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from orchestrator.app_detector import AppProfile

pytestmark = pytest.mark.unit


# --- C1 -----------------------------------------------------------------


@pytest.mark.unit
def test_c1_appbuilder_verifier_module_is_canonical():
    from orchestrator.app_verifier import AppVerifier as canonical
    from orchestrator.app_verifier import VerifyReport as canonical_report
    from orchestrator.appbuilder.verifier import AppVerifier as via_appbuilder
    from orchestrator.appbuilder.verifier import VerifyReport as via_appbuilder_report

    assert via_appbuilder is canonical
    assert via_appbuilder_report is canonical_report


@pytest.mark.unit
def test_c1_appbuilder_package_exposes_canonical_appverifier():
    """The core defect: orchestrator.appbuilder's own public AppVerifier name
    (what a caller doing `from orchestrator.appbuilder import AppVerifier`
    would get) must be the same class AppBuilder itself constructs."""
    import orchestrator.appbuilder as appbuilder_pkg
    from orchestrator.app_verifier import AppVerifier as canonical

    assert appbuilder_pkg.AppVerifier is canonical
