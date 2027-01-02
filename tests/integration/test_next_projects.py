"""A Next.js project from its plan to its tests in Docker. Only the models are stand-ins."""

from __future__ import annotations

import json
import re
from unittest.mock import AsyncMock

import pytest

from orchestrator.application import web_project as web
from orchestrator.application.plan_check import plan_gaps
from orchestrator.application.project_finisher import ProjectFinisher
from orchestrator.application.project_layout import share_layout
from orchestrator.application.project_runner import _detect_primary_language
from orchestrator.application.web_kinds import web_kind
from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.domain.ports import ProjectProbeResult
from orchestrator.engine import Orchestrator
from orchestrator.entrypoints.cli_dispatch import _closing, _finish_planned
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.sandboxes.docker_sandbox import _docker_available
from orchestrator.infrastructure.sandboxes.project_probe import DockerProjectProbe
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Model, ProjectStatus, Task, TaskType
from orchestrator.output_writer import write_output_dir

from .test_third_trial_faults import _plan, _result, _state

pytestmark = pytest.mark.integration

REQUEST = "Build a Next.js 14 storefront with App Router, TypeScript and Tailwind CSS"
REQUEST_16 = REQUEST.replace("14", "16")
OLD, NEW = web.web_stack(REQUEST), web.web_stack(REQUEST_16)

SHOP = {
    "src/lib/types.ts": """
export interface Product { id: string; name: string; price: number; category: string }
export type CartLine = { product: Product; quantity: number };
""",
    "src/data/products.json": '[{"id": "1", "name": "Blue shirt", "price": 20, "category": "men"}]',
    "src/lib/utils.ts": """
import { type ClassValue, clsx } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
""",
    "src/lib/products.ts": """
import data from '@/data/products.json';
import type { Product } from '@/lib/types';

export const products: Product[] = data;
export const findProduct = (id: string) => products.find((p) => p.id === id);
""",
    "src/lib/cart.ts": """
import type { CartLine } from './types';

export const total = (lines: CartLine[]) =>
  lines.reduce((sum, line) => sum + line.product.price * line.quantity, 0);
""",
    "src/components/ui/button.tsx": """
import * as React from 'react';
import { cn } from '@/lib/utils';

export const Button = React.forwardRef<
  HTMLButtonElement,
  React.ButtonHTMLAttributes<HTMLButtonElement>
>(({ className, ...props }, ref) => (
  <button ref={ref} className={cn('rounded bg-black px-4 py-2 text-white', className)} {...props} />
));
Button.displayName = 'Button';
""",
    "src/components/filters.tsx": """
"use client";

import { useRouter, useSearchParams } from 'next/navigation';
import { Button } from '@/components/ui/button';

export function Filters() {
  const router = useRouter();
  const current = useSearchParams().get('category');
  return <Button onClick={() => router.push('/products?category=men')}>{current ?? 'All'}</Button>;
}
""",
    "src/app/globals.css": "@tailwind base;\n@tailwind components;\n@tailwind utilities;",
    "src/app/layout.tsx": """
import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = { title: 'Shop' };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
""",
    "src/app/page.tsx": """
import Link from 'next/link';
import { products } from '@/lib/products';

export default function Home() {
  return <ul>{products.map((p) => <li key={p.id}><Link href={`/products/${p.id}`}>{p.name}</Link></li>)}</ul>;
}
""",
    "src/app/products/page.tsx": """
import { Suspense } from 'react';
import { Filters } from '@/components/filters';

export default function Products() {
  return <Suspense fallback={null}><Filters /></Suspense>;
}
""",
    "src/app/products/[id]/page.tsx": """
import { notFound } from 'next/navigation';
import { findProduct } from '@/lib/products';

export default function ProductPage({ params }: { params: { id: string } }) {
  const product = findProduct(params.id);
  if (!product) notFound();
  return <h1>{product.name}</h1>;
}
""",
    "tests/cart.test.ts": """
import { total } from '@/lib/cart';
import { products } from '@/lib/products';

test('adds up the cart', () => {
  expect(total([{ product: products[0], quantity: 2 }])).toBe(40);
});
""",
    "tests/button.test.tsx": """
import { render, screen } from '@testing-library/react';
import { Button } from '@/components/ui/button';

test('shows its text', () => {
  render(<Button>Buy</Button>);
  expect(screen.getByRole('button')).toHaveTextContent('Buy');
});
""",
}

# What Next.js 16 and Tailwind CSS 4 want to be written differently.
SHOP_16 = {
    **SHOP,
    "src/app/globals.css": '@import "tailwindcss";\n@theme { --color-brand: #123456; }',
    "src/app/products/[id]/page.tsx": SHOP["src/app/products/[id]/page.tsx"]
    .replace("default function", "default async function")
    .replace("params: { id: string }", "params: Promise<{ id: string }>")
    .replace("params.id", "(await params).id"),
}


def _check(**changes: str) -> list[str]:
    files = {**SHOP, **{k.replace("__", "/"): v for k, v in changes.items()}}
    return [str(problem) for problem in web.check_web_files(files, {}, OLD)]


def test_which_requests_are_next_projects():
    assert web_kind(REQUEST) == OLD
    assert web_kind("FastAPI backend with a Next.js frontend") is None
    assert _detect_primary_language(f"{REQUEST}, responsive layout") == "typescript"


def test_the_versions_fit_together():
    assert (OLD.major, OLD.react, OLD.tailwind) == (14, 18, 3)
    assert (NEW.major, NEW.react, NEW.tailwind) == (16, 19, 4)
    assert web.web_stack("A Next.js shop with Tailwind CSS 3") == web.WebStack(16, 3)
    css = {**SHOP_16, "src/app/globals.css": '@import "tailwindcss";\n@import "tw-animate-css";'}
    made = web.settings_files(css, NEW)
    manifest = json.loads(made["package.json"])
    assert manifest["dependencies"]["tailwind-merge"].startswith("^3")
    assert "tw-animate-css" in manifest["dependencies"]
    assert "@tailwindcss/postcss" in made["postcss.config.js"] and "tailwind.config.ts" not in made
    assert "ignoreBuildErrors" not in "".join(made.values())
    (problem,) = web.check_web_files(SHOP, {}, NEW)
    assert problem.path == "src/app/globals.css"
    assert "are promises" in NEW.layout.writing_rules and "{" not in NEW.layout.writing_rules


def test_a_plan_without_its_pages_is_incomplete_and_paths_get_their_place():
    tasks = {
        p: Task(id=p, type=TaskType.CODE_GEN, prompt="x", target_path=p)
        for p in ("app/layout.tsx", "./components/cart.tsx", "tests/cart.test.ts", "package.json")
    }
    OLD.place(tasks)
    paths = [task.target_path for task in tasks.values()]
    assert paths[:3] == ["src/app/layout.tsx", "src/components/cart.tsx", "tests/cart.test.ts"]
    (gap,) = plan_gaps(tasks, REQUEST, OLD)
    assert "src/app/page.tsx" in gap
    assert share_layout(tasks, REQUEST) and "package.json" not in tasks
    assert "next/font/google" in str(tasks["app/layout.tsx"].context)
    assert "app.database" not in str(tasks["app/layout.tsx"].context)


def test_a_sound_project_has_no_problems():
    assert _check() == []
    assert web.pages(SHOP) == ["/", "/products"]
    manifest = json.loads(web.package_json(SHOP, OLD))
    assert manifest["dependencies"]["tailwind-merge"].startswith("^2")
    assert "framer-motion" not in manifest["dependencies"]


@pytest.mark.parametrize(
    ("code", "said"),
    [
        (
            "import { Cart } from '@/components/cart';",
            "imports @/components/cart, which is no file",
        ),
        ("import { sum } from '@/lib/cart';", "imports sum from @/lib/cart, which exports total"),
        ("import cart from '../lib/cart';", "imports default from ../lib/cart"),
        ("import { Inter } from 'next/font/google';", "no network access"),
        (
            "import Image from 'next/image';\nconst a = 'https://picsum.photos/200';",
            "picsum.photos",
        ),
        ("import {\n  total,\n  type Nope,\n} from '@/lib/cart';", "imports Nope"),
        ("// import { Cart } from '@/components/cart';\nimport '@/app/globals.css';", ""),
        ("import { products as all } from '@/lib/products';\nexport * from '@/lib/cart';", ""),
    ],
)
def test_what_does_not_fit_together_is_found(code, said):
    found = _check(**{"src__app__extra.tsx": code})
    assert any(said in text for text in found) if said else not found


def test_the_compiler_names_every_broken_file():
    log = (
        "src/app/page.tsx(4,10): error TS2322: Type 'string' is not assignable to type 'number'.\n"
        "src/app/products/[id]/page.tsx(1,1): error TS2307: Cannot find module.\n"
        "src/app/page.tsx(9,1): error TS7006: Parameter 'x' implicitly has an 'any' type.\n"
    )
    first, second = web.type_errors(log, SHOP)
    assert (
        first.path == "src/app/page.tsx" and "line 4" in first.message and "line 9" in first.message
    )
    assert second.path == "src/app/products/[id]/page.tsx"
    lost = web.lost_packages("npm error 404  'clsx@latest' is not in this registry.", SHOP)
    assert [p.path for p in lost] == ["src/lib/utils.ts"]


async def test_every_file_with_a_type_error_is_repaired_in_one_round():
    state = _state(SHOP)
    state.project_description = REQUEST
    log = "".join(f"{p}(1,1): error TS1: bad\n" for p in ("src/lib/cart.ts", "src/app/page.tsx"))
    probe = AsyncMock()
    probe.try_out_web.side_effect = [
        ProjectProbeResult(installed=True, built=False, error=log),
        ProjectProbeResult(installed=True, built=True, started=True, tests_ok=True),
    ]
    asked = []

    async def write(task: Task):
        asked.append(task.target_path)
        assert "TypeScript: line 1" in task.revision_context
        assert "src/lib/cart.ts: total" in task.revision_context
        return _result(task.id, SHOP[task.target_path] + "\n// repaired")

    report = await ProjectFinisher(write, Budget(), probe).finish(state)
    assert report.ok and sorted(asked) == ["src/app/page.tsx", "src/lib/cart.ts"]
    assert "Builds: yes" in report.lines()


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
@pytest.mark.parametrize(
    ("path", "code", "expected"),
    [
        (
            "src/lib/cart.ts",
            "export const total = (lines: string[]): number => lines;",
            (False, None),
        ),
        # Only the build sees that a server component uses state.
        (
            "src/app/page.tsx",
            "import { useState } from 'react';\nexport default function P() { const [a] = useState(1); return <p>{a}</p>; }",
            (False, None),
        ),
        (
            "src/app/page.tsx",
            "export const dynamic = 'force-dynamic';\nexport default function P() { throw new Error('boom'); }",
            (True, False),
        ),
    ],
)
async def test_docker_finds_what_is_broken(path, code, expected):
    state = _state({**SHOP, path: code})
    state.project_description = REQUEST
    problems, probe = await ProjectFinisher(AsyncMock(), Budget(), DockerProjectProbe())._look(
        state
    )
    assert probe is not None and (probe.built, probe.started) == expected, probe
    assert path in {problem.path for problem in problems} or "boom" in str(problems[0])


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
@pytest.mark.parametrize(("request_text", "shop"), [(REQUEST, SHOP), (REQUEST_16, SHOP_16)])
async def test_a_shop_is_planned_written_built_started_and_tested(
    request_text, shop, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("ORCH_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.setattr(
        "orchestrator.application.decomposer_service._structured_plan", AsyncMock(return_value={})
    )
    orch = Orchestrator(
        budget=Budget(max_usd=5),
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
    )
    systems = []

    async def answer(*, messages, **_kwargs):
        prompt = "\n".join(message["content"] for message in messages)
        written = re.search(r"You write (\S+)\. Your answer", prompt)
        if "Break down the given project" in prompt:
            assert (
                f"This is one Next.js {web.web_stack(request_text).major} project" in prompt
                and "css code" not in prompt
            )
            text = _plan(*shop)
        elif written and "Judge that file only" not in prompt:
            systems.append(prompt)
            text = f"```{written[1].rsplit('.')[-1]}\n{shop[written[1]].strip()}\n```"
        else:
            text = '{"score": 0.95, "issues": []}'
        return APIResponse(text=text, model=Model.GPT_4O_MINI, cost_usd=0.01)

    orch.client._dispatch = answer
    async with _closing(orch):
        state = await orch.run_project(request_text, "npm run build completes", project_id="p")
    report = orch.delivery
    assert report is not None and report.ok, report and report.lines()
    assert report.probe is not None
    probe = report.probe
    assert (probe.installed, probe.built, probe.started, probe.tests_ok) == (True,) * 4
    assert probe.tests_passed == 2
    assert state.status == ProjectStatus.SUCCESS
    assert not any("MUST be valid" in text for text in systems)
    path = write_output_dir(state, str(tmp_path / "out"), project_id="p", delivery=report)
    await _finish_planned(path, report)
    assert "Builds: yes" in capsys.readouterr().out
    assert "npm run dev" in (path / "README.md").read_text()
    assert {*SHOP, "package.json", "tsconfig.json"} <= {
        str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()
    }
