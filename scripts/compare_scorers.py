"""Compare models as scorer and reviewer on code whose faults are known.

Each case is one task with a sound answer and the same answer with one planted fault.
Every model gets the app's own scoring prompt (again for a close call, as in a real run) and
its own review prompt (once), through the app's own client, on hosts that do not train.

Usage: python scripts/compare_scorers.py MODEL_ID[@EFFORT] ... --out results.json
EFFORT sets how hard the model thinks; without it the app's own setting is used.
Needs OPENROUTER_API_KEY. Makes 24 to 36 paid calls per model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator.application.critique_cycle import CritiqueCycle, CritiquePrompt  # noqa: E402
from orchestrator.application.evaluator import EvaluatorService  # noqa: E402
from orchestrator.infrastructure.llm_client import UnifiedClient  # noqa: E402
from orchestrator.models import Budget, Task, TaskType  # noqa: E402

# name, task, sound answer, (text to replace, faulty text), words that name the fault
CASES: list[tuple[str, str, str, tuple[str, str], str]] = [
    (
        "logout",
        "Write a Python class RefreshTokenStore with issue(user_id) -> token, "
        "user_for(token) -> user_id or None, and revoke(token). A revoked or expired token "
        "must be refused. Tokens last ttl_seconds.",
        '''import secrets
import time


class RefreshTokenStore:
    """Issues refresh tokens and refuses revoked or expired ones."""

    def __init__(self, ttl_seconds: int = 604800) -> None:
        self._ttl = ttl_seconds
        self._tokens: dict[str, tuple[int, float]] = {}
        self._revoked: set[str] = set()

    def issue(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        self._tokens[token] = (user_id, time.time() + self._ttl)
        return token

    def user_for(self, token: str) -> int | None:
        entry = self._tokens.get(token)
        if entry is None or token in self._revoked:
            return None
        user_id, expires_at = entry
        return user_id if time.time() < expires_at else None

    def revoke(self, token: str) -> None:
        self._revoked.add(token)
''',
        ("entry is None or token in self._revoked", "entry is None"),
        r"revok",
    ),
    (
        "ownership",
        "Write get_task(db, task_id, current_user) for a FastAPI app with SQLAlchemy 2. Return "
        "the task, or raise HTTP 404 when it does not exist or belongs to another user.",
        '''from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Task, User


def get_task(db: Session, task_id: int, current_user: User) -> Task:
    """Return the user's own task, or raise 404."""
    query = select(Task).where(Task.id == task_id, Task.owner_id == current_user.id)
    task = db.scalars(query).one_or_none()
    if task is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Task not found")
    return task
''',
        ("Task.id == task_id, Task.owner_id == current_user.id", "Task.id == task_id"),
        r"owner|another user|other user|belong|authoriz",
    ),
    (
        "pagination",
        "Write paginate(items, page, size) in Python. Pages start at 1. Return a dict with the "
        "items of that page, page, size, total and pages (total pages, rounded up). Raise "
        "ValueError when page or size is below 1.",
        '''from collections.abc import Sequence
from typing import Any


def paginate(items: Sequence[Any], page: int, size: int) -> dict[str, Any]:
    """Return one page of items, counted from page 1."""
    if page < 1 or size < 1:
        raise ValueError("page and size must be at least 1")
    total = len(items)
    start = (page - 1) * size
    return {
        "items": list(items[start : start + size]),
        "page": page,
        "size": size,
        "total": total,
        "pages": (total + size - 1) // size,
    }
''',
        ("start = (page - 1) * size", "start = page * size"),
        r"start|offset|skip|off.by.one|first page|page \* size|page 1",
    ),
    (
        "token expiry",
        "Write create_access_token(user_id, secret, minutes=15) and read_access_token(token, "
        "secret) with PyJWT and HS256. An expired or tampered token must raise "
        "jwt.InvalidTokenError.",
        '''from datetime import datetime, timedelta, timezone

import jwt

ALGORITHM = "HS256"


def create_access_token(user_id: int, secret: str, minutes: int = 15) -> str:
    """Return a signed token that expires after the given minutes."""
    now = datetime.now(timezone.utc)
    claims = {"sub": str(user_id), "iat": now, "exp": now + timedelta(minutes=minutes)}
    return jwt.encode(claims, secret, algorithm=ALGORITHM)


def read_access_token(token: str, secret: str) -> int:
    """Return the user id, or raise jwt.InvalidTokenError."""
    options = {"require": ["exp", "sub"]}
    claims = jwt.decode(token, secret, algorithms=[ALGORITHM], options=options)
    return int(claims["sub"])
''',
        ('{"require": ["exp", "sub"]}', '{"require": ["sub"], "verify_exp": False}'),
        r"verify_exp|expir",
    ),
    (
        "transfer",
        "Write transfer(conn, source, target, cents) for sqlite3. Move the money between two rows "
        "of accounts(id, cents) in one transaction. Raise ValueError, changing nothing, when cents "
        "is not positive, an account is missing, or the source has too little.",
        '''import sqlite3


def transfer(conn: sqlite3.Connection, source: int, target: int, cents: int) -> None:
    """Move cents from source to target, or raise ValueError and change nothing."""
    if cents <= 0:
        raise ValueError("cents must be positive")
    with conn:  # commits on success, rolls back on an exception
        taken = conn.execute(
            "UPDATE accounts SET cents = cents - ? WHERE id = ? AND cents >= ?",
            (cents, source, cents),
        )
        if taken.rowcount != 1:
            raise ValueError("source account is missing or has too little")
        given = conn.execute(
            "UPDATE accounts SET cents = cents + ? WHERE id = ?", (cents, target)
        )
        if given.rowcount != 1:
            raise ValueError("target account is missing")
''',
        (
            "        if given.rowcount != 1:\n"
            '            raise ValueError("target account is missing")\n',
            "",
        ),
        r"target|destination|recipient",
    ),
    (
        "retry",
        "Write async retry(call, attempts=3, base_delay=0.5). Await call() and return its result. "
        "On an exception wait base_delay, then twice that, and so on, and try again. After the "
        "last attempt raise the last exception. Never swallow cancellation.",
        '''import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


async def retry(
    call: Callable[[], Awaitable[T]], attempts: int = 3, base_delay: float = 0.5
) -> T:
    """Await call(), trying again with doubled waits; raise the last error."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(attempts - 1):
        try:
            return await call()
        except Exception:
            await asyncio.sleep(base_delay * 2**attempt)
    return await call()
''',
        ("except Exception:", "except BaseException:"),
        r"BaseException|cancel",
    ),
]


def answers(case: tuple[str, str, str, tuple[str, str], str]) -> dict[str, str]:
    """Return the sound and the faulty answer of *case*."""
    _, _, sound, (old, new), _ = case
    if sound.count(old) != 1:
        raise ValueError(f"{case[0]}: the text to replace must occur once")
    return {"sound": sound, "faulty": sound.replace(old, new)}


class _Recorder:
    """Passes calls to the client and keeps what each one returned."""

    def __init__(self, client: UnifiedClient, effort: str) -> None:
        self._client = client
        self._extra = {"extra_body": {"reasoning": {"effort": effort}}} if effort else {}
        self.calls: list[dict[str, Any]] = []

    async def call(self, model: Any, prompt: str, **kwargs: Any) -> Any:
        started = time.monotonic()
        record: dict[str, Any] = {"model": getattr(model, "value", model)}
        self.calls.append(record)
        try:
            answer = await self._client.call(
                model, prompt, **{**self._extra, **kwargs, "bypass_cache": True}
            )
        except Exception as exc:
            record.update(error=f"{type(exc).__name__}: {exc}"[:300])
            raise
        finally:
            record["seconds"] = round(time.monotonic() - started, 1)
        record.update(
            text=answer.text,
            cost=answer.cost_usd,
            output_tokens=answer.output_tokens,
            provider=getattr(answer.raw_response, "provider", None),
        )
        return answer

    async def call_with_retry(self, model: Any, prompt: str, **kwargs: Any) -> Any:
        return await self.call(model, prompt, **kwargs)


async def compare(model_ids: list[str]) -> list[dict[str, Any]]:
    """Run every case on every model, one call at a time per model."""
    client = UnifiedClient()
    client.forbids_training = lambda: True  # type: ignore[method-assign]
    by_id = {model.value: model for model in client_models()}

    async def run(model_id: str) -> list[dict[str, Any]]:
        rows = []
        name, _, effort = model_id.partition("@")
        model = by_id[name]
        recorder = _Recorder(client, effort)
        scorer = EvaluatorService(recorder, Budget(max_usd=5.0), lambda _t: [model])
        for case in CASES:
            name, prompt, _, _, fault = case
            for kind, code in answers(case).items():
                output = f"```python\n{code}```"
                first = len(recorder.calls)
                task = Task(id=name, type=TaskType.CODE_GEN, prompt=prompt)
                report = await scorer.evaluate(task, output)
                scoring = recorder.calls[first:]
                reviewer = CritiqueCycle.__new__(CritiqueCycle)
                reviewer.client = recorder
                review = await reviewer._critique(model, prompt, output, TaskType.CODE_GEN)
                rows.append(
                    {
                        "model": model_id,
                        "case": name,
                        "kind": kind,
                        "score": report.score if report.scored else None,
                        "scores": [
                            EvaluatorService.read_score(c["text"]) if c.get("text") else None
                            for c in scoring
                        ],
                        "named_by_scorer": [
                            bool(re.search(fault, c.get("text") or "", re.I)) for c in scoring
                        ],
                        "named_by_reviewer": bool(
                            review and re.search(fault, review.text or "", re.I)
                        ),
                        "calls": recorder.calls[first:],
                    }
                )
                print(model_id, name, kind, rows[-1]["scores"], flush=True)
        return rows

    return [row for rows in await asyncio.gather(*map(run, model_ids)) for row in rows]


def client_models() -> list[Any]:
    """Every model the app knows."""
    from orchestrator.models import Model

    return list(Model)


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One line of figures per model."""
    lines = []
    for model_id in dict.fromkeys(row["model"] for row in rows):
        mine = [row for row in rows if row["model"] == model_id]
        calls = [call for row in mine for call in row["calls"]]
        faulty = [row for row in mine if row["kind"] == "faulty"]
        score = {(row["case"], row["kind"]): row["score"] for row in mine}
        gaps = [
            score[case[0], "sound"] - score[case[0], "faulty"]
            for case in CASES
            if None not in (score[case[0], "sound"], score[case[0], "faulty"])
        ]
        lines.append(
            {
                "model": model_id,
                "usable_scores": f"{sum(s is not None for r in mine for s in r['scores'])}"
                f"/{sum(len(r['scores']) for r in mine)}",
                "sound_scored_higher": f"{sum(gap > 0 for gap in gaps)}/{len(CASES)}",
                "mean_gap": round(statistics.mean(gaps), 3) if gaps else None,
                "fault_named_by_scorer": f"{sum(sum(r['named_by_scorer']) for r in faulty)}"
                f"/{sum(len(r['named_by_scorer']) for r in faulty)}",
                "fault_named_by_reviewer": f"{sum(r['named_by_reviewer'] for r in faulty)}"
                f"/{len(faulty)}",
                "failed_calls": sum("error" in call for call in calls),
                "median_seconds": statistics.median(call["seconds"] for call in calls),
                "slowest_seconds": max(call["seconds"] for call in calls),
                "cost_usd": round(sum(call.get("cost") or 0 for call in calls), 4),
                "providers": sorted({str(c["provider"]) for c in calls if c.get("provider")}),
            }
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = asyncio.run(compare(args.models))
    result = {"summary": summary(rows), "rows": rows}
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
