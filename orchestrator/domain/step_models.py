"""
The models for the steps that run before the tasks do.

Tasks get their models from config/routing.json, keyed by task type. These steps have
no task type, so their models are named here and nowhere else. Every one of them has a
zero-data-retention endpoint, or is followed by one that has: the steps must still run
under a no-training policy.
"""

from __future__ import annotations

from ..models import Model

# Chooses the architecture, then a model from another vendor reviews the choice.
ARCHITECTURE_MODEL = Model.CLAUDE_OPUS_5_5
ARCHITECTURE_REVIEW_MODEL = Model.GPT_6_2_SOL

# Lists hidden assumptions. A short answer from a fast, cheap model.
ASSUMPTION_MODEL = Model.CLAUDE_HAIKU_5_5

# Suggests additions to a project description, which the user then accepts or not.
ENHANCEMENT_MODEL = Model.CLAUDE_SONNET_5_6

# Recognises the kind of app, and turns a typed request into a spec. Short answers, so
# fast and cheap models, one per vendor that can be used alone.
CLASSIFIER_MODELS: tuple[Model, ...] = (
    Model.CLAUDE_HAIKU_5_5,
    Model.GPT_6_LUNA,
    Model.DEEPSEEK_V4_1_FLASH,
    Model.DEEPSEEK_V4_FLASH,
)

# Short chores: summarise, compress, classify, chat. Fast and cheap. An OpenAI model, so
# that they still run when only an OpenAI key is set.
HELPER_MODEL = Model.GPT_6_LUNA

# Helpers that read or write code or designs outside a task.
HELPER_CODE_MODEL = Model.CLAUDE_SONNET_5_6

# Splits a project into tasks, best first. Also the stand-in for a task type that has
# no permitted model of its own, so each vendor that can be used alone needs an entry.
DECOMPOSITION_MODELS: tuple[Model, ...] = (
    Model.CLAUDE_OPUS_5_6,
    Model.CLAUDE_OPUS_5_5,
    Model.GPT_6_2_SOL,
    Model.CLAUDE_SONNET_5_6,
    Model.GEMINI_HELIUM,
    Model.DEEPSEEK_V4_1_FLASH,
    Model.CLAUDE_SONNET_5,
    Model.QWEN_3_7_MAX,
    Model.MOONSHOT_KIMI_K2_7_CODE,
    Model.KIMI_K3,
    Model.INKLING,
    Model.DEEPSEEK_V4_FLASH,
    Model.GPT_4O_MINI,
)

# Room for the plan itself. A plan of 20 files took about 17,000 tokens; one that is cut off
# is worthless and paid for all the same. Only what is used is billed.
PLAN_MAX_TOKENS = 32_768
# Writing that much takes minutes.
PLAN_TIMEOUT_SECONDS = 900
