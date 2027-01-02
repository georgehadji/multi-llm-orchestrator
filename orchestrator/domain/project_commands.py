"""The commands of a finished project: its README names them and its check runs them."""

from __future__ import annotations

# `python -m` puts the project's folder on the import path, which plain `alembic` does not.
MIGRATE = "python -m alembic upgrade head"
COMPARE_MIGRATIONS = "python -m alembic check"
MIGRATION_SETTINGS = "alembic.ini"
