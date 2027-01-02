"""
Reasoning phases of the ARA pipelines, and which routed model each one gets.

The models themselves come from config/routing.json. This file names none.
"""

from __future__ import annotations

from enum import Enum


class PhaseType(str, Enum):
    """Types of reasoning phases in ARA pipelines."""

    ANALYSIS = "analysis"  # Initial problem analysis
    GENERATION = "generation"  # Solution/code generation
    CRITIQUE = "critique"  # Critical evaluation
    SYNTHESIS = "synthesis"  # Combining multiple solutions
    DEBATE = "debate"  # Argumentative exchange
    RESEARCH = "research"  # Information gathering
    EVALUATION = "evaluation"  # Scoring/ranking solutions
    REFINEMENT = "refinement"  # Iterative improvement
    VERIFICATION = "verification"  # Final validation


# These phases judge work, so they go to another vendor's model than the one that wrote it.
CRITIC_PHASES: frozenset[PhaseType] = frozenset(
    {PhaseType.CRITIQUE, PhaseType.DEBATE, PhaseType.VERIFICATION}
)
