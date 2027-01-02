"""The commands of a finished project: its README names them and its check runs them."""

from __future__ import annotations

# `python -m` puts the project's folder on the import path, which plain `alembic` does not.
MIGRATE = "python -m alembic upgrade head"
COMPARE_MIGRATIONS = "python -m alembic check"
MIGRATION_SETTINGS = "alembic.ini"

# A website of plain files.
SERVE_SITE = "python -m http.server 8000"
TEST_SITE = "node --test"
# Starts each finding of the browser check, before the page and the message.
SITE_CHECK_LINE = "FOUND"
# Writes the pages that are made from data, one for each entry.
PAGE_SCRIPT = "scripts/build-pages.js"
