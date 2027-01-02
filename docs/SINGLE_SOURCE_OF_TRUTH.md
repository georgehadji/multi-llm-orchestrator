# Where each shared fact is defined

Change a fact in its owner and nowhere else. Other code imports it, and other docs link to it.

| Fact | Owner |
|---|---|
| Version | `orchestrator/__init__.py` (`__version__`) |
| Dependencies | `pyproject.toml`. `requirements.txt` and `requirements-dev.txt` are generated from it |
| Model names and prices | `orchestrator/models.py` |
| Which model does which task, and fallbacks | `orchestrator/config/routing.json`, `orchestrator/config/fallbacks.json` |
| Models for steps that have no task type (architecture, splitting, enhancing, detecting) | `orchestrator/domain/step_models.py` |
| The models that answer typed questions (requirement check), and their prices | `orchestrator/domain/decision_model.py` |
| Which models think first, how hard, and the room and time they get | `orchestrator/domain/reasoning_room.py` |
| Which models have a no-retention endpoint | `orchestrator/domain/no_train_models.py` |
| Output limit per task type, testing limits | `orchestrator/config/limits.json` |
| Pass mark per task type | `orchestrator/config/thresholds.json` |
| Default budget and time limit of a run | `BudgetDefaults` in `orchestrator/config.py` |
| `ORCH_*` settings and their defaults | `orchestrator/crosscutting/config.py` |
| Cache, database and log folder (`ORCH_CACHE_HOME`) | `orchestrator/crosscutting/paths.py` |
| What counts as "on" in an opt-in variable | `orchestrator/crosscutting/env.py` |
| Typical token counts for cost estimates | `orchestrator/domain/token_estimates.py` |
| OpenRouter address | `orchestrator/constants.py` |
| Score cap for failing output | `FAIL_SCORE_FLOOR` in `orchestrator/domain/verification.py` |
| Design rules for websites, and where they come from | `orchestrator/design/skills/` (`SOURCE.md`) |
| Colours and fonts that fit a trade | `orchestrator/design/catalogs/ui_ux_pro_max/` |
| CSS variables of a generated HTML site | `_css_tokens` in `orchestrator/generators/website_generator.py` |
| Servers that a generated project can need, such as Redis | `orchestrator/domain/project_services.py` |
| Import boundaries | `.importlinter` |
| Coverage floor | `fail_under` in `pyproject.toml`; CI also passes its own lower `--cov-fail-under` |

A module that exists at both `orchestrator/x.py` and `orchestrator/<package>/x.py` has its code in one
of them. The other only re-exports it.

`tests/contracts/test_single_source_of_truth.py` and `scripts/check_duplicate_pairs.py` enforce this.
