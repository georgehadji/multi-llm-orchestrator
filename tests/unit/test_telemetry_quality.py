"""TelemetryCollector.record_quality updates the score and nothing else (DA-50)."""

from __future__ import annotations

import pytest

from orchestrator.infrastructure.telemetry import TelemetryCollector
from orchestrator.models import Model

pytestmark = pytest.mark.unit


def test_record_quality_moves_only_the_quality_score():
    collector = TelemetryCollector({})
    model = Model.GPT_4O_MINI
    collector.record_call(model, latency_ms=100.0, cost_usd=0.01)
    profile = collector._profiles[model]
    before = dict(vars(profile))

    collector.record_quality(model, 0.0)

    after = dict(vars(profile))
    assert after.pop("quality_score") < before.pop("quality_score")
    assert after == before


def test_record_quality_ignores_an_unknown_model():
    TelemetryCollector({}).record_quality("no-such-model", 0.5)
