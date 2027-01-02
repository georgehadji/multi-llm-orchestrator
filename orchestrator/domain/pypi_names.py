"""Which PyPI packages a set of Python files needs."""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterable, Mapping

# Import name -> requirement, for the names whose package or lowest version matters.
IMPORT_TO_PYPI: dict[str, str] = {
    "fastapi": "fastapi>=0.110.0",
    "uvicorn": "uvicorn[standard]>=0.27.0",
    "pydantic": "pydantic>=2.0.0",
    "sqlalchemy": "sqlalchemy>=2.0.0",
    "alembic": "alembic>=1.13.0",
    "httpx": "httpx>=0.27.0",
    "requests": "requests>=2.31.0",
    "aiohttp": "aiohttp>=3.9.0",
    "click": "click>=8.1.0",
    "typer": "typer>=0.12.0",
    "rich": "rich>=13.0.0",
    "pytest": "pytest>=8.0.0",
    "flask": "flask>=3.0.0",
    "django": "django>=5.0.0",
    "starlette": "starlette>=0.37.0",
    "celery": "celery>=5.3.0",
    "redis": "redis>=5.0.0",
    "boto3": "boto3>=1.34.0",
    "numpy": "numpy>=1.26.0",
    "pandas": "pandas>=2.2.0",
    "PIL": "Pillow>=10.0.0",
    "cv2": "opencv-python>=4.9.0",
    "sklearn": "scikit-learn>=1.4.0",
    "torch": "torch>=2.2.0",
    "transformers": "transformers>=4.40.0",
    "dotenv": "python-dotenv>=1.0.0",
    "yaml": "pyyaml>=6.0.1",
    "toml": "toml>=0.10.2",
    "jwt": "PyJWT>=2.8.0",
    "cryptography": "cryptography>=42.0.0",
    "psycopg2": "psycopg2-binary>=2.9.9",
    "pymongo": "pymongo>=4.6.0",
    "motor": "motor>=3.3.0",
    "beanie": "beanie>=1.25.0",
    "loguru": "loguru>=0.7.0",
    "structlog": "structlog>=24.0.0",
    "tenacity": "tenacity>=8.2.0",
    "anyio": "anyio>=4.3.0",
    "trio": "trio>=0.25.0",
    "jose": "python-jose[cryptography]>=3.3.0",
    "passlib": "passlib[bcrypt]>=1.7.4",
    "bcrypt": "bcrypt>=4.0.0",
    "multipart": "python-multipart>=0.0.9",
    "python_multipart": "python-multipart>=0.0.9",
    "pydantic_settings": "pydantic-settings>=2.0.0",
    "email_validator": "email-validator>=2.0.0",
    "aiosqlite": "aiosqlite>=0.19.0",
    "jinja2": "jinja2>=3.1.0",
    "sqlmodel": "sqlmodel>=0.0.16",
    "slowapi": "slowapi>=0.1.9",
    "argon2": "argon2-cffi>=23.1.0",
    "dateutil": "python-dateutil>=2.8.2",
    "bs4": "beautifulsoup4>=4.12.0",
    "pytest_asyncio": "pytest-asyncio>=0.23.0",
    "freezegun": "freezegun>=1.4.0",
    "google": "google-api-python-client>=2.100.0",
    "serial": "pyserial>=3.5",
    "git": "GitPython>=3.1.0",
}

# Packages that the code needs without importing them: (pattern, requirement).
_IMPLIED: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bEmailStr\b"), "email-validator>=2.0.0"),
    (
        re.compile(r"\b(?:OAuth2PasswordRequestForm|UploadFile)\b|\b(?:Form|File)\("),
        "python-multipart>=0.0.9",
    ),
    (re.compile(r"sqlite\+aiosqlite"), "aiosqlite>=0.19.0"),
    (re.compile(r"\bsqlalchemy\.ext\.asyncio\b"), "sqlalchemy[asyncio]>=2.0.0"),
    (re.compile(r"\bpostgresql://"), "psycopg2-binary>=2.9.9"),
    (re.compile(r"\bfastapi\.testclient\b|\bstarlette\.testclient\b"), "httpx>=0.27.0"),
    (re.compile(r"^\s*(?:from|import) fastapi\b", re.M), "uvicorn[standard]>=0.27.0"),
    # passlib cannot use bcrypt 4.1 and later.
    (re.compile(r"^\s*(?:from|import) passlib\b", re.M), "bcrypt>=4.0.0,<4.1"),
)


def imported_names(source: str) -> set[str]:
    """Return the top-level name of every absolute import in *source*."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names.add(node.module.split(".")[0])
    return names


def requirements_for(sources: Mapping[str, str], local: Iterable[str]) -> list[str]:
    """Return the sorted requirements of the Python files in *sources* (path -> code).

    *local* holds the top-level names that the project itself defines. A name without
    an entry in ``IMPORT_TO_PYPI`` is taken as its package name, with no version: a
    guessed version may not exist.
    """
    code = [text for path, text in sources.items() if path.endswith(".py")]
    names = set().union(*(imported_names(text) for text in code)) - set(local)
    names = {n for n in names if n not in sys.stdlib_module_names and not n.startswith("_")}
    found = [IMPORT_TO_PYPI.get(name, name) for name in names]
    found += [need for pattern, need in _IMPLIED if any(pattern.search(text) for text in code)]
    # One line per package: the later entry is the more specific one.
    by_package = {re.split(r"[\[<>=!~ ]", need)[0].lower(): need for need in found}
    return [by_package[name] for name in sorted(by_package)]
