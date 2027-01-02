"""
Website generation command handler — extracted from cli.py.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from ..design_system import DesignSystem
from ..generators.site_engine import build_site_engine
from ..generators.site_facts import DEFAULT_SECTIONS, gives_contact
from ..generators.website_generator import ClientInfo, WebsiteConfig, WebsiteGenerator


def register(subparsers) -> None:
    """Register the 'website' subcommand arguments."""
    wp = subparsers.add_parser("website", help="Generate a website with design system")
    wp.add_argument("--description", "-d", required=True, help="Website description")
    wp.add_argument("--output-dir", "-o", default="outputs/website", help="Output directory")
    wp.add_argument(
        "--framework",
        "-f",
        default="html",
        choices=["html", "react", "next.js", "svelte", "sveltekit"],
        help="Target framework",
    )
    wp.add_argument(
        "--preset",
        default="modern",
        choices=["modern", "minimalist", "playful", "corporate", "luxury", "tech"],
        help="Design preset",
    )
    wp.add_argument(
        "--image-model",
        default="auto",
        help="OpenRouter image model (default: auto-select; use 'none' for SVG only)",
    )
    wp.add_argument(
        "--image-quality",
        default="balanced",
        choices=["draft", "balanced", "premium"],
        help="Image quality tier (draft=cheapest, balanced=best VFM, premium=best quality)",
    )
    wp.add_argument("--atelier-theme", default="", help="Atelier design theme")
    wp.add_argument(
        "--sections",
        "-s",
        default=",".join(DEFAULT_SECTIONS),
        help="Comma-separated section names",
    )
    wp.add_argument("--company-name", default="", help="Brand/company name")
    wp.add_argument("--industry", default="technology", help="Client industry")
    wp.add_argument(
        "--page-type",
        default="landing",
        choices=["landing", "saas", "portfolio", "ecommerce", "agency", "editorial", "custom"],
        help="Type of page",
    )
    wp.add_argument("--deps", default="", help="Extra npm deps (comma-separated)")
    wp.add_argument(
        "--3d", dest="use_3d", action="store_true", default=False, help="3D FX shorthand"
    )
    wp.add_argument("--source-url", default="", help="Live URL to clone via Playwright")
    wp.add_argument(
        "--site-url",
        default="",
        help="Address the site will have, for canonical and social links (left out when empty)",
    )
    wp.add_argument(
        "--allow-training",
        action="store_true",
        default=False,
        help="Also use providers that may train on what is sent (refused by default)",
    )
    wp.add_argument(
        "--min-quality",
        type=float,
        default=0.0,
        help=(
            "Minimum aggregate quality score (0.0-1.0) for the build to be shippable. "
            "0.0 (default) reports the score without gating. Below the threshold the "
            "command exits 2."
        ),
    )
    wp.add_argument(
        "--require-all-checks",
        action="store_true",
        default=False,
        help="Fail the gate if ANY quality check fails, even when the mean clears --min-quality",
    )
    wp.set_defaults(func=execute)


def execute(args) -> None:
    """Execute website generation — LLM-powered with design-system-driven generation."""
    logger = logging.getLogger(__name__)

    print(f"\n>>> Generating '{args.preset}' LLM-powered website: {args.description[:80]}...")
    print(f"   Framework: {args.framework}")

    design_system = DesignSystem(tone=args.preset)

    company_name = args.company_name or (
        args.description.split()[0][:20] if args.description.split() else "Company"
    )
    sections = [s.strip() for s in args.sections.split(",")]
    extra_deps = [d.strip() for d in args.deps.split(",")] if args.deps else []
    if getattr(args, "use_3d", False):
        extra_deps.extend(["three", "@react-three/fiber", "@react-three/drei"])

    client_info = ClientInfo(
        name=company_name, industry=args.industry, description=args.description
    )
    config = WebsiteConfig(
        framework=args.framework,
        styling="tailwind" if args.framework != "html" else "css",
        page_type=args.page_type,
        sections=sections,
        image_model=args.image_model,
        atelier_theme=args.atelier_theme,
        description=args.description,
        brand_name=company_name,
        dependencies=["react", "react-dom"] + extra_deps,
        image_quality=getattr(args, "image_quality", "balanced"),
        source_url=args.source_url if hasattr(args, "source_url") else "",
        site_url=getattr(args, "site_url", ""),
        allow_training_on_output=getattr(args, "allow_training", False),
        min_quality=getattr(args, "min_quality", 0.0),
        require_all_checks=getattr(args, "require_all_checks", False),
    )
    from ._path_utils import resolve_allowed_path

    _outputs_root = (Path(__file__).parent.parent.parent / "outputs").resolve()
    output_dir = resolve_allowed_path(args.output_dir, outputs_root=_outputs_root)

    print(f"   Sections: {sections}   Page type: {args.page_type}")
    if config.source_url:
        print(f"   Source URL: {config.source_url}")
    elif not gives_contact(args.description):
        print("   [NOTE] No phone or e-mail in the description: visitors cannot get in touch.")

    engine = None
    try:
        engine = build_site_engine(allow_training_on_output=config.allow_training_on_output)
        print("   Engine: LLM-powered (OpenRouter)")
    except Exception as e:
        print(f"   Engine: content-brief fallback ({e})")

    from ..domain.ports import TaskExecutorAdapter

    gen = WebsiteGenerator(
        executor=TaskExecutorAdapter(engine._execute_task) if engine else None,
        orchestrator_engine=engine,
    )

    async def _run():
        try:
            return await gen.generate(
                design_system=design_system,
                client_info=client_info,
                config=config,
                output_dir=output_dir,
            )
        finally:
            await gen.aclose()

    result = asyncio.run(_run())

    _report(result, output_dir)


def _report(result, output_dir: Path) -> None:
    """Print the outcome and exit non-zero when the build is not shippable.

    Exit codes are what makes this usable in a factory pipeline:
      0 - generated, and the quality gate passed (or was not enabled)
      1 - generation failed or a section is missing; what was written is not a whole site
      2 - generated, but the quality gate REJECTED the output or it states invented facts
    """
    import sys

    if not result.success:
        print(f"[FAIL] {'; '.join(result.errors) or 'generation failed'}")
        if (output_dir / "package.json").exists():
            print(f"!  Fallback: cd {output_dir} && npm install && npm run dev")
        elif (output_dir / "index.html").exists():
            print(f"!  Fallback HTML: {(output_dir / 'index.html').stat().st_size} bytes")
        sys.exit(1)

    report = result.quality_report
    score_txt = f"  Quality: {report.score:.2f}" if report is not None else "  Quality: n/a"
    print(
        f"[OK] Website: {output_dir.resolve()}  "
        f"Components: {result.components_generated}  "
        f"Cost: ${result.total_cost:.4f}{score_txt}"
    )

    # Always surface failing checks, even when the gate is disabled — the whole
    # point is that a broken site can no longer look identical to a good one.
    if result.gate_failures:
        print(f"   {len(result.gate_failures)} check(s) not passing:")
        for failure in result.gate_failures:
            print(f"     - {failure}")

    if result.quality_gate_passed is False:
        if result.invented_facts or result.broken_parts:
            print("[GATE FAILED] the site has invented facts or parts that cannot work (see above)")
        elif report is not None:
            print(f"[GATE FAILED] score {report.score:.2f} < required {result.min_quality:.2f}")
        else:
            print("[GATE FAILED]")
        sys.exit(2)

    if result.quality_gate_passed is True:
        print(f"[GATE PASSED] score {report.score:.2f} >= {result.min_quality:.2f}")
