"""The settings of a generated Python project, and the ones that are unsafe as they are."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from .project_layout import Problem, has_migrations, is_migration, is_test, parse_python

_SECRET = re.compile(r"(?:^|_)(?:SECRET|(?:SECRET|JWT|SIGNING|ENCRYPTION)_KEY)$", re.I)
_ORIGINS = re.compile(r"(?:^|_)ORIGINS?$", re.I)


@dataclass(frozen=True)
class Setting:
    """One environment variable that the project reads."""

    name: str
    default: str
    """Its default as code, or "" when it must be set."""
    secret: bool = False


def settings_of(files: Mapping[str, str]) -> list[Setting]:
    """Return the settings that the project reads from its environment."""
    found: dict[str, Setting] = {}
    for path, text in files.items():
        if path.endswith(".py") and not is_test(path):
            for name, value in _environment(parse_python(text)):
                secret = bool(_SECRET.search(name))
                found.setdefault(name, Setting(name, _shown(value), secret))
    return list(found.values())


def unsafe_settings(files: Mapping[str, str]) -> list[Problem]:
    """Return what makes a project unsafe although it runs."""
    problems = []
    for path, text in files.items():
        if not path.endswith(".py") or is_test(path):
            continue
        tree = parse_python(text)
        for name, value in [*_assignments(tree), *_environment(tree)]:
            if _SECRET.search(name) and _literal(value):
                problems.append(
                    Problem(
                        path,
                        f"{name} has a fixed default, so anyone can forge what it protects. "
                        "When it is not set, generate a random value at startup and log a "
                        "warning that names it",
                    )
                )
            elif _ORIGINS.search(name) and _allows_all(value):
                problems.append(
                    Problem(
                        path,
                        f'{name} allows every website ("*") to call the API. Read the allowed '
                        "websites from a setting whose default is an empty list",
                    )
                )
        if has_migrations(files) and not is_migration(path):
            if any(getattr(node, "attr", "") == "create_all" for node in ast.walk(tree)):
                problems.append(
                    Problem(
                        path,
                        "creates the tables with create_all, and then the migration fails "
                        "because they exist. Remove that: the migrations create them",
                    )
                )
    return list(dict.fromkeys(problems))


def _call_name(node: ast.AST) -> str:
    return ast.unparse(node.func) if isinstance(node, ast.Call) else ""


def _environment(tree: ast.Module) -> Iterator[tuple[str, ast.expr | None]]:
    """Yield (variable, default) of every setting: a BaseSettings field, or os.getenv."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if any(ast.unparse(base).endswith("BaseSettings") for base in node.bases):
                prefix = _env_prefix(node)
                for field in node.body:
                    if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name):
                        name = field.target.id
                        if name != "model_config" and "ClassVar" not in ast.unparse(
                            field.annotation
                        ):
                            alias = _alias(field.value)
                            yield alias or f"{prefix}{name}".upper(), _default(field.value)
        elif _call_name(node) in ("os.getenv", "getenv", "os.environ.get", "environ.get"):
            args = node.args  # type: ignore[attr-defined]
            if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                yield args[0].value, args[1] if len(args) > 1 else None
        elif (
            isinstance(node, ast.Subscript)
            and ast.unparse(node.value) in ("os.environ", "environ")
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            yield node.slice.value, None


def _assignments(tree: ast.Module) -> Iterator[tuple[str, ast.expr | None]]:
    """Yield (name, value) of plain assignments and of the CORS argument."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                yield ast.unparse(target).rsplit(".", 1)[-1], node.value
        elif isinstance(node, ast.AnnAssign):
            yield ast.unparse(node.target).rsplit(".", 1)[-1], _default(node.value)
        elif isinstance(node, ast.keyword) and node.arg == "allow_origins":
            yield node.arg, node.value


def _env_prefix(node: ast.ClassDef) -> str:
    for inner in ast.walk(node):
        value = None
        if (
            isinstance(inner, ast.keyword)
            and inner.arg == "env_prefix"
            or isinstance(inner, ast.Assign)
            and ast.unparse(inner.targets[0]) == "env_prefix"
        ):
            value = inner.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
    return ""


def _alias(value: ast.expr | None) -> str:
    """Return the variable that `Field(validation_alias="X")` names, or ""."""
    if isinstance(value, ast.Call) and _call_name(value).endswith("Field"):
        for keyword in value.keywords:
            if keyword.arg in ("alias", "validation_alias") and isinstance(
                keyword.value, ast.Constant
            ):
                return str(keyword.value.value)
    return ""


def _default(value: ast.expr | None) -> ast.expr | None:
    """Return the default inside `Field(...)`, or *value* itself."""
    if isinstance(value, ast.Call) and _call_name(value).endswith("Field"):
        for keyword in value.keywords:
            if keyword.arg in ("default", "default_factory"):
                value = keyword.value
                break
        else:
            value = value.args[0] if value.args else None
    if isinstance(value, ast.Constant) and value.value is Ellipsis:
        return None
    return value


def _literal(value: ast.expr | None) -> bool:
    """True when *value* is fixed text, also as the default of os.getenv or a SecretStr."""
    if isinstance(value, ast.BoolOp):
        return any(_literal(part) for part in value.values)
    if isinstance(value, ast.Call):
        name = _call_name(value)
        if name.endswith("SecretStr"):
            return bool(value.args) and _literal(value.args[0])
        if name.endswith(("getenv", "environ.get")):
            return len(value.args) > 1 and _literal(value.args[1])
        return False
    return isinstance(value, ast.Constant) and isinstance(value.value, str) and bool(value.value)


def _allows_all(value: ast.expr | None) -> bool:
    return value is not None and any(
        isinstance(node, ast.Constant) and node.value == "*" for node in ast.walk(value)
    )


# As the default_factory of a setting.
_EMPTY = {"list": "[]", "dict": "{}", "set": "[]", "tuple": "[]", "str": '""'}


def _shown(value: ast.expr | None) -> str:
    if value is None:
        return ""
    if isinstance(value, ast.Constant):
        return str(value.value) or '""'
    if isinstance(value, ast.Name) and value.id in _EMPTY:
        return _EMPTY[value.id]
    if any(isinstance(node, (ast.Lambda, ast.Call, ast.Name)) for node in ast.walk(value)):
        return "set in the code"
    text = ast.unparse(value)
    return text if len(text) <= 60 else "set in the code"
