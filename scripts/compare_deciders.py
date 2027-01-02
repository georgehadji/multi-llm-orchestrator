"""Compare OpenRouter's decision models as requirement checkers.

Every model gets the files of decider_cases.py, sound and with one fault each, and the
app's own question for every requirement. It should say no to the broken one only.

Usage: python scripts/compare_deciders.py --out results.json [MODEL_ID ...]
Without model ids: every decision model that OpenRouter lists. Needs OPENROUTER_API_KEY.
No endpoint that trains on the data is used. One that keeps nothing is asked for first.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from decider_cases import CASES, versions  # noqa: E402
from orchestrator.application.requirement_check import questions_about  # noqa: E402
from orchestrator.constants import OPENROUTER_API_BASE  # noqa: E402
from orchestrator.domain.billing import billed_cost  # noqa: E402

KEEPS_NOTHING = {"data_collection": "deny", "zdr": True}
NO_TRAINING = {"data_collection": "deny"}
MODELS_AT_ONCE = 6


async def ask(http: httpx.AsyncClient, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """Return the reply and its seconds. Tries again when the host is busy."""
    for wait in (2, 8, 20, None):
        started = time.monotonic()
        try:
            response = await http.post(f"{OPENROUTER_API_BASE}/decisions", json=body)
        except httpx.TransportError as exc:
            if wait is None:
                return {"error": type(exc).__name__}, 0.0
        else:
            if response.status_code not in (408, 429, 500, 502, 503, 504) or wait is None:
                try:
                    reply = response.json()
                except ValueError:
                    reply = {}
                if response.status_code != 200 or "answers" not in reply:
                    reply = {"error": f"{response.status_code} {response.text[:300]}"}
                return reply, time.monotonic() - started
        await asyncio.sleep(wait)
    raise AssertionError("unreachable")


async def run(http: httpx.AsyncClient, model: str, slots: asyncio.Semaphore) -> dict[str, Any]:
    """Run every case on one model; stop after the first call if it cannot be used."""
    result: dict[str, Any] = {"model": model, "rows": [], "errors": [], "seconds": [], "cost": 0.0}
    async with slots:
        policy = KEEPS_NOTHING
        for name, file, requirements, *_ in CASES:
            case = next(c for c in CASES if c[0] == name)
            for version, code, broken in versions(case):
                body = {
                    "model": model,
                    "state": {"file": file, "task": "\n".join(requirements), "code": code},
                    "questions": questions_about(requirements),
                    "provider": policy,
                }
                reply, seconds = await ask(http, body)
                if "error" in reply and not result["rows"] and policy is KEEPS_NOTHING:
                    result["errors"].append(reply["error"])
                    policy = NO_TRAINING
                    reply, seconds = await ask(http, {**body, "provider": policy})
                if "error" in reply:
                    result["errors"].append(reply["error"])
                    if not result["rows"]:
                        result["unusable"] = True
                        print(model, "UNUSABLE", reply["error"][:160], flush=True)
                        return result
                    continue
                answers = [
                    reply["answers"].get(f"r{n}", {}).get("noul")
                    for n in range(1, len(requirements) + 1)
                ]
                result["seconds"].append(round(seconds, 2))
                result["cost"] += billed_cost(reply.get("usage")) or 0.0
                result["provider"] = reply.get("provider")
                result["keeps_nothing"] = policy is KEEPS_NOTHING
                result["rows"].append([name, version, broken, answers])
    print(json.dumps(summary(result)), flush=True)
    return result


def summary(result: dict[str, Any]) -> dict[str, Any]:
    """How well a model tells met requirements from broken ones."""
    met, unmet, paired, missing = [], [], [], 0
    sound = {name: answers for name, version, _, answers in result["rows"] if version == "sound"}
    for name, _, broken, answers in result["rows"]:
        for index, value in enumerate(answers):
            if value is None:
                missing += 1
                continue
            (unmet if index == broken else met).append(value)
        if broken is not None and name in sound:
            before, after = sound[name][broken], answers[broken]
            if None not in (before, after):
                paired.append(before - after)
    if not met or not unmet:
        return {"model": result["model"], "answers": len(met) + len(unmet)}
    wins = sum((m > u) + 0.5 * (m == u) for m in met for u in unmet)
    return {
        "model": result["model"],
        # Chance that a met requirement gets a higher answer than a broken one.
        "auc": round(wins / len(met) / len(unmet), 3),
        "faults_found": f"{sum(u < 0.5 for u in unmet)}/{len(unmet)}",
        "false_alarms": f"{sum(m < 0.5 for m in met)}/{len(met)}",
        "fault_lowers_answer": f"{sum(gap > 0.1 for gap in paired)}/{len(paired)}",
        "missing": missing,
        "errors": len(result["errors"]),
        "median_seconds": statistics.median(result["seconds"]),
        "cost_usd": round(result["cost"], 5),
        "keeps_nothing": result["keeps_nothing"],
        "provider": result["provider"],
    }


async def compare(models: list[str]) -> dict[str, Any]:
    from dotenv import load_dotenv
    import os

    load_dotenv()
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    async with httpx.AsyncClient(timeout=60, headers=headers) as http:
        if not models:
            listed = await http.get(
                f"{OPENROUTER_API_BASE}/models", params={"output_modalities": "decisions"}
            )
            # "~" marks a name that only points to another model.
            models = [m["id"] for m in listed.json()["data"] if not m["id"].startswith("~")]
        slots = asyncio.Semaphore(MODELS_AT_ONCE)
        results = await asyncio.gather(*(run(http, model, slots) for model in models))
    ranked = sorted(
        (summary(r) for r in results if r["rows"]), key=lambda s: s.get("auc", 0), reverse=True
    )
    unusable = {r["model"]: r["errors"][-1] for r in results if r.get("unusable")}
    return {"ranked": ranked, "unusable": unusable, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = asyncio.run(compare(args.models))
    args.out.write_text(json.dumps(found, indent=1), encoding="utf-8")
    for line in found["ranked"]:
        print(json.dumps(line))
    print("total cost", round(sum(line.get("cost_usd", 0) for line in found["ranked"]), 4))


if __name__ == "__main__":
    main()
