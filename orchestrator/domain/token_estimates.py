"""
Typical token volumes per task type, for estimating cost before a call.

Shared by the planner (model choice) and the cost forecaster, so that a forecast
and the plan it describes use the same numbers.
"""

from __future__ import annotations

from ..models import TaskType

TYPICAL_INPUT_TOKENS: dict[TaskType, int] = {
    TaskType.CODE_GEN: 800,
    TaskType.CODE_REVIEW: 600,
    TaskType.REASONING: 700,
    TaskType.WRITING: 500,
    TaskType.DATA_EXTRACT: 400,
    TaskType.SUMMARIZE: 300,
    TaskType.EVALUATE: 400,
}
TYPICAL_OUTPUT_TOKENS: dict[TaskType, int] = {
    TaskType.CODE_GEN: 1200,
    TaskType.CODE_REVIEW: 900,
    TaskType.REASONING: 900,
    TaskType.WRITING: 800,
    TaskType.DATA_EXTRACT: 600,
    TaskType.SUMMARIZE: 300,
    TaskType.EVALUATE: 400,
}
