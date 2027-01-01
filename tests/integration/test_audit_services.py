"""Independent services: regression tests for plan PR 11.

Covers audit findings DA-22, DA-31, DA-32, DA-33, DA-37, DA-38, DA-39, DA-47 and DA-49.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from orchestrator import meta_integration as meta
from orchestrator.application.conversation_agent import ConversationAgent
from orchestrator.budget import Budget
from orchestrator.engine_core.container import ServiceContainer
from orchestrator.engine_core.pipeline import TaskPipeline
from orchestrator.generators.wf100.evidence import HttpResponse, SiteEvidence, _urllib_fetch
from orchestrator.infrastructure.llm_client import UnifiedClient
from orchestrator.models import Model, ProjectState, ProjectStatus, TaskResult, TaskStatus
from orchestrator.nash.auto_tuning import AutoTuner, TuningStrategy
from orchestrator.safety.api_keys import KeyStore, KeyStoreError

pytestmark = pytest.mark.integration


# ── DA-22: the chat command ──────────────────────────────────────────────────


def _chat(reply: str) -> tuple[ConversationAgent, object]:
    client = create_autospec(UnifiedClient, instance=True)
    client.call.return_value = SimpleNamespace(text=reply)
    return ConversationAgent(client), client.call


async def test_chat_agent_calls_the_client_with_its_real_signature():
    agent, call = _chat(json.dumps({"message": "Who is it for?"}))
    await agent.start()

    turn = await agent.process_turn("A recipe app")

    assert turn.content == "Who is it for?"
    model, prompt = call.await_args.args
    assert isinstance(model, Model)
    assert "A recipe app" in prompt
    assert "JSON" in call.await_args.kwargs["system"]


@pytest.mark.parametrize(
    ("reply", "shown"),
    [
        ('["a", "b"]', '["a", "b"]'),
        ("42", "42"),
        ('{"message": "Hi", "suggestions": null, "spec_partial": null}', "Hi"),
    ],
)
async def test_chat_survives_an_answer_in_another_shape(reply, shown):
    agent, _ = _chat(reply)

    turn = await agent.process_turn("A recipe app")

    assert (turn.content, turn.suggestions) == (shown, [])


async def test_chat_keeps_spec_values_of_an_unexpected_type():
    first = {"core_features": "login", "tech_stack": ["Vue", "Go"], "budget_usd": 5}
    agent, call = _chat(
        json.dumps({"message": {"t": 1}, "suggestions": "abc", "spec_partial": first})
    )

    turn = await agent.process_turn("A recipe app")
    assert (turn.content, turn.suggestions) == (call.return_value.text, [])

    for partial in ({"core_features": ["search"], "budget_usd": "cheap"}, ["x"]):
        call.return_value.text = json.dumps({"message": "Hi", "spec_partial": partial})
        await agent.process_turn("more")

    spec = agent.spec
    assert (spec.core_features, spec.tech_stack) == (["login", "search"], "Vue, Go")
    assert spec.budget_usd == 5


@pytest.mark.parametrize(("given", "passed"), [("out", Path("out")), ("", None)])
async def test_chat_build_passes_a_path(monkeypatch, given, passed):
    from orchestrator import engine
    from orchestrator.entrypoints import chat_cli

    seen = {}

    class Fake:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return None

        async def run_project(self, **kw):
            seen.update(kw)
            return SimpleNamespace(status=ProjectStatus.SUCCESS)

    monkeypatch.setattr(engine, "Orchestrator", Fake)
    spec = SimpleNamespace(to_orchestrator_args=lambda: {"project": "p", "criteria": "c"})

    await chat_cli._launch_build(spec, budget=1.0, output_dir=given)

    assert seen["output_dir"] == passed


# ── DA-31, DA-32, DA-33: the site audit ──────────────────────────────────────


def _site(pages: dict[str, str], final: dict[str, str] | None = None, down: tuple = ()):
    def fetch(url: str, method: str = "GET", timeout: float = 15.0) -> HttpResponse:
        landed = (final or {}).get(url, url)
        if landed in down:
            return HttpResponse(url, 0, {}, b"connection refused")
        body = pages.get(landed)
        return HttpResponse(url, 200 if body else 404, {}, (body or "").encode(), landed)

    return fetch


@pytest.mark.parametrize(
    ("link", "sent"),
    [
        ("http://x.test/a b/\u03c5.jpg?q=1%202", "http://x.test/a%20b/%CF%85.jpg?q=1%202"),
        ("http://\u03b2.test:8080/", "http://xn--nxa.test:8080/"),
        ("http://x.test/a%20b?c=d&e=f", "http://x.test/a%20b?c=d&e=f"),
    ],
)
def test_links_with_spaces_or_non_ascii_letters_are_fetched(monkeypatch, link, sent):
    requested: list[str] = []

    def urlopen(request, **_k):
        requested.append(request.full_url)
        raise OSError("stop")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    _urllib_fetch(link)

    assert requested == [sent]


@pytest.mark.parametrize("url", ["http://" + "\u03b2" * 70 + ".test/", "http://\u03b2..test/"])
def test_a_link_that_cannot_be_encoded_is_a_failed_fetch(url):
    assert _urllib_fetch(url).status == 0


def test_unreachable_site_is_an_error_not_a_score():
    with pytest.raises(ValueError, match="could not be reached"):
        SiteEvidence.from_url("http://x.test/", fetch=_site({}, down=("http://x.test/",)))


def test_an_unreachable_page_is_not_evidence():
    home = '<h1>Hi</h1><a href="/gone">Gone</a><img src="/gone.png">'
    down = tuple(f"http://x.test/{name}" for name in ("gone", "gone.png", "robots.txt"))

    evidence = SiteEvidence.from_url(
        "http://x.test/", fetch=_site({"http://x.test/": home}, {}, down)
    )

    assert (len(evidence.pages), evidence.assets, evidence.files) == (1, {}, {})


@pytest.mark.parametrize("quote", ['"', ""])
def test_stylesheet_is_found_when_href_comes_before_rel(quote):
    pages = {
        "http://x.test/": f'<link href="/a.css" rel={quote}stylesheet{quote}><h1>Hi</h1>',
        "http://x.test/a.css": "body{color:red}",
    }

    assert "color:red" in SiteEvidence.from_url("http://x.test/", fetch=_site(pages)).styles


def test_inline_styles_are_read_at_the_page_limit():
    pages = {"http://x.test/": "<style>b{top:0}</style><script>go()</script><h1>Hi</h1>"}

    evidence = SiteEvidence.from_url("http://x.test/", fetch=_site(pages), max_pages=1)

    assert (evidence.styles, evidence.scripts) == ("b{top:0}", "go()")


def test_crawl_follows_the_site_it_was_redirected_to():
    pages = {
        "http://www.x.test/": '<h1>Hi</h1><a href="/about">About</a>',
        "http://www.x.test/about": "<h1>About</h1>",
        "http://www.x.test/robots.txt": "User-agent: *",
    }
    fetch = _site(pages, final={"http://x.test/": "http://www.x.test/"})

    evidence = SiteEvidence.from_url("http://x.test/", fetch=fetch)

    assert [page.path for page in evidence.pages] == ["/", "/about"]
    assert "robots.txt" in evidence.files
    assert evidence.http.entry().final_url == "http://www.x.test/"


def test_links_to_the_address_before_the_redirect_are_followed():
    """Both the typed host and the host it redirects to are the site, and no page counts twice."""
    home = (
        '<h1>Hi</h1><a href="http://x.test/about">A</a><a href="/about">A</a>'
        '<a href="https://\u03b2.test/blog">B</a><a href="http://other.test/">C</a>'
    )
    site = "https://xn--nxa.test"
    pages = {f"{site}/": home, f"{site}/about": "<h1>About</h1>", f"{site}/blog": "<h1>Blog</h1>"}
    fetch = _site(pages, final={"http://x.test/": f"{site}/"})

    evidence = SiteEvidence.from_url("http://x.test/", fetch=fetch)

    assert [page.path for page in evidence.pages] == ["/", "/about", "/blog"]


def test_odd_links_do_not_lose_pages_or_stop_the_audit():
    pages = {
        "http://x.test/": '<h1>Hi</h1><a href=" old ">Old</a><img src="http://[bad/x.png">'
        '<a href="http://[bad/">Bad</a>',
        "http://x.test/new/": '<h1>New</h1><a href="next">Next</a>',
        "http://x.test/new/next": "<h1>Next</h1>",
    }
    fetch = _site(pages, final={"http://x.test/old": "http://x.test/new/"})

    evidence = SiteEvidence.from_url("http://x.test/", fetch=fetch)

    assert [page.path for page in evidence.pages] == ["/", "/old", "/new/next"]


def test_site_stored_under_a_folder_with_a_skipped_name_is_read(tmp_path):
    root = tmp_path / ".cache" / "site"
    (root / "node_modules").mkdir(parents=True)
    for name in ("index.html", "node_modules/skipped.html"):
        (root / name).write_text("<h1>Hi</h1>", encoding="utf-8")

    assert len(SiteEvidence.from_directory(root).pages) == 1


# ── DA-37: API keys ──────────────────────────────────────────────────────────


def test_rotated_key_keeps_its_expiry():
    keys = KeyStore()
    _, old = keys.issue("p", ["read"], ttl_seconds=60)
    _, forever = keys.issue("p", ["read"])

    assert keys.rotate(old.key_id)[1].expires_at == pytest.approx(old.expires_at, abs=1)
    assert keys.rotate(forever.key_id)[1].expires_at is None


def test_expired_key_cannot_be_rotated():
    keys = KeyStore()
    _, old = keys.issue("p", ["read"], ttl_seconds=-1)

    with pytest.raises(KeyStoreError, match="expired"):
        keys.rotate(old.key_id)


# ── DA-38, DA-47: Nash ───────────────────────────────────────────────────────


def test_nash_compare_prints_a_comparison(tmp_path, monkeypatch, capsys):
    from orchestrator.commands import nash

    monkeypatch.chdir(tmp_path)
    parser = argparse.ArgumentParser()
    nash.register(parser.add_subparsers())
    first, second = (m.value for m in list(Model)[:2])

    args = parser.parse_args(["nash", "compare", first, second])
    args.func(args)

    assert "MODEL COMPARISON" in capsys.readouterr().out


def test_click_nash_compare_prints_a_comparison(tmp_path, monkeypatch):
    testing = pytest.importorskip("click.testing")
    from orchestrator.cli_nash import nash_cli

    monkeypatch.chdir(tmp_path)
    first, second = (m.value for m in list(Model)[:2])

    result = testing.CliRunner().invoke(nash_cli, ["compare", first, second, "--format", "json"])

    assert json.loads(result.output)["model_a"]["model"] == first


def test_tuned_value_survives_a_restart(tmp_path):
    first = AutoTuner(tmp_path)
    first._parameters["template_exploration_rate"].current_value = 0.22
    first._save_state()

    again = AutoTuner(tmp_path)

    assert again.get_parameter("template_exploration_rate") == 0.22
    assert again.get_parameter("template_ema_alpha") == 0.1


async def test_bandit_parameter_can_be_tuned(tmp_path):
    tuner = AutoTuner(tmp_path)
    tuner.register_parameter("p", 0.5, 0.0, 1.0, strategy=TuningStrategy.BANDIT)

    for _ in range(30):
        await tuner.tune("p", 0.9)

    assert "p" in tuner._bandits


# ── DA-39: the learning archive ──────────────────────────────────────────────


def _state(status: ProjectStatus) -> ProjectState:
    state = ProjectState("d", "c", Budget(), {}, {}, {}, status, [])
    for name, outcome in (("good", TaskStatus.COMPLETED), ("bad", TaskStatus.FAILED)):
        state.results[name] = TaskResult(
            name, "x", 0.95, list(Model)[0], status=outcome, task_type="code_generation"
        )
    return state


@pytest.mark.parametrize(
    ("status", "success"), [(ProjectStatus.SUCCESS, True), (ProjectStatus.SYSTEM_FAILURE, False)]
)
async def test_completed_project_is_archived_with_its_id(tmp_path, status, success):
    wrapper = meta.initialize_meta_optimization(None, None, storage_path=tmp_path)

    await meta.on_project_completed(
        wrapper, _state(status), run_optimization=False, project_id="p1"
    )

    (line,) = (tmp_path / "archive.jsonl").read_text().splitlines()
    saved = json.loads(line)
    assert (saved["project_id"], saved["success"]) == ("p1", success)
    records = saved["task_records"]
    assert [r["success"] for r in records] == [True, False]
    assert {(r["project_id"], r["model_used"]) for r in records} == {("p1", list(Model)[0].value)}


@pytest.mark.parametrize("cost", [0.01, 0.0])
async def test_learning_goes_on_over_many_projects(tmp_path, caplog, cost):
    """Each project gets a new process here, so everything is saved and loaded again."""
    for number in range(40):
        wrapper = meta.initialize_meta_optimization(None, None, storage_path=tmp_path)
        state = _state(ProjectStatus.SUCCESS)
        for i in range(10):
            state.results[f"t{i}"] = TaskResult(
                f"t{i}", "x", 0.95, list(Model)[0], cost_usd=cost, task_type="code_generation"
            )
        await meta.on_project_completed(wrapper, state, project_id=f"p{number}")

    experiments = list(wrapper.meta_v2.ab_testing._experiments.values())
    for started in (experiments, list(wrapper.meta_v2.rollout._rollouts.values())):
        changes = [json.dumps(s.proposal.proposed_config) for s in started]
        assert changes and len(changes) == len(set(changes))
    # Groups are random, so an experiment can end early, but not before each group has
    # 30 results: three projects of 12 tasks each.
    assert min(len(e.outcomes) for e in experiments) >= 72
    assert wrapper.meta_v2.archive.total_projects == 40
    assert not [r.message for r in caplog.records if "Failed" in r.message]


def test_saved_experiment_and_rollout_are_restored(tmp_path):
    from orchestrator.events.ab_testing import Experiment, ExperimentResult, MetricSummary
    from orchestrator.events.ab_testing import Recommendation
    from orchestrator.meta.orchestrator import StrategyProposal, StrategyType
    from orchestrator.operations.gradual_rollout import Rollout

    proposal = StrategyProposal("p", StrategyType.MODEL_ROUTING, "d", {}, {}, 0.1, 0.8, [])
    metrics = MetricSummary.from_samples([0.5, 1.0])
    result = ExperimentResult(
        "e", metrics, metrics, 0.5, 0.5, 0.0, (0.0, 1.0), Recommendation.REJECT, "r"
    )
    experiment = Experiment("e", proposal, 0.1, 30, 0.05, 1.0, result=result)

    for saved in (experiment, Rollout("r", proposal, [], started_at=1.0)):
        assert type(saved).from_dict(json.loads(json.dumps(saved.to_dict()))) == saved


# ── DA-49: profiling ─────────────────────────────────────────────────────────


class _Stage:
    _record_failure_fn = None

    def __init__(self, fail: bool = False):
        self.fail = fail

    async def process(self, ctx):
        if self.fail:
            raise RuntimeError("boom")
        ctx.seen = True
        return ctx


def _context(**kw) -> SimpleNamespace:
    return SimpleNamespace(
        task=SimpleNamespace(id="t"), should_abort=False, abort_reason="", seen=False, **kw
    )


def test_profiles_and_profiling_reach_the_live_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PROFILING", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("ORCH_CACHE_HOME", str(tmp_path))
    from orchestrator.application.model_profile_builder import build_default_profiles
    from orchestrator.infrastructure.nexusscope.pipeline_hook import ProfilingTaskPipeline

    profiles = build_default_profiles()
    container = ServiceContainer.build(budget=Budget(max_usd=1.0), profiles=profiles)

    assert isinstance(container.pipeline, ProfilingTaskPipeline)
    assert container.pipeline_executor._pipeline is container.pipeline
    assert container.pipeline_runner._pipeline is container.pipeline
    assert container.policy_guard._profiles is profiles

    def failed(*_a):
        return None

    container.wire_pipeline_executor(record_failure_fn=failed)
    wired = [s for s in container.pipeline._stages if hasattr(s, "_record_failure_fn")]
    assert wired and all(s._record_failure_fn is failed for s in wired)


async def test_profiled_pipeline_behaves_like_the_plain_one():
    from orchestrator.infrastructure.nexusscope.pipeline_hook import ProfilingTaskPipeline
    from orchestrator.infrastructure.nexusscope.profiler import NexusScopeProfiler

    profiler = NexusScopeProfiler()
    for build in (TaskPipeline, lambda stages: ProfilingTaskPipeline(stages, profiler)):
        ctx = await build([_Stage(), _Stage(fail=True), _Stage()]).run(_context())
        assert (ctx.seen, ctx.abort_reason) == (True, "stage_error:_Stage:boom")

        stopped = _context()
        stopped.should_abort = True
        assert not (await build([_Stage()]).run(stopped)).seen

    assert len(profiler.get_sessions("pipeline.stage._Stage")) == 2


@pytest.mark.parametrize("switch", ["1", "0"])
def test_the_shared_profiler_obeys_the_switch(monkeypatch, switch):
    from orchestrator.infrastructure.nexusscope import profiler

    monkeypatch.setattr(profiler, "_PROFILER_INSTANCE", None)
    monkeypatch.setenv("ORCHESTRATOR_PROFILING", switch)

    assert profiler.get_profiler()._config.enabled is (switch == "1")


def test_a_bad_profiling_setting_does_not_stop_the_app(tmp_path, monkeypatch, caplog):
    from orchestrator.infrastructure.nexusscope import profiler

    monkeypatch.setattr(profiler, "_PROFILER_INSTANCE", None)
    monkeypatch.setenv("ORCHESTRATOR_PROFILING", "1")
    monkeypatch.setenv("NEXUSSCOPE_INTERVAL", "1ms")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("ORCH_CACHE_HOME", str(tmp_path))

    container = ServiceContainer.build(budget=Budget(max_usd=1.0))

    assert type(container.pipeline) is TaskPipeline
    assert "1ms" in caplog.text


async def test_a_profiler_that_cannot_start_does_not_fail_the_stage(monkeypatch):
    from orchestrator.infrastructure.nexusscope.pipeline_hook import ProfilingTaskPipeline
    from orchestrator.infrastructure.nexusscope.profiler import NexusScopeProfiler

    class Busy:
        def __init__(self, **_kw):
            pass

        def start(self):
            raise RuntimeError("There is already a profiler running")

    profiler = NexusScopeProfiler()
    profiler._pyinstrument = SimpleNamespace(Profiler=Busy)
    profiler._import_attempted = True
    monkeypatch.setattr(profiler._config, "enabled", True)

    ctx = await ProfilingTaskPipeline([_Stage()], profiler).run(_context())

    assert (ctx.seen, ctx.abort_reason) == (True, "")
