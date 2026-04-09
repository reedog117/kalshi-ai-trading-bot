import pytest

from src.agents.debate import DebateRunner
from src.utils.signal_thresholds import build_signal_thresholds, calculate_news_relevance_floor


async def _weak_news_completion(prompt):
    return """```json
{"sentiment": -0.1, "relevance": 0.15, "key_factors": ["generic"], "impact_direction": "neutral", "reasoning": "weak"}
```"""


async def _weak_trader_completion(prompt):
    return """```json
{"action": "BUY", "side": "YES", "limit_price": 51, "confidence": 0.55, "position_size_pct": 2.0, "reasoning": "barely enough"}
```"""


def test_news_relevance_floor_loops_down_when_article_pool_is_sparse():
    sparse = calculate_news_relevance_floor(0, base=0.30)
    richer = calculate_news_relevance_floor(8, base=0.30)

    assert sparse < 0.30
    assert richer <= 0.30
    assert sparse < richer or sparse == richer  # sparse can be equal at clamp floor


def test_trade_thresholds_become_more_permissive_when_signals_are_strong():
    thresholds = build_signal_thresholds(
        news_summary="News Sentiment for 'Will test event happen?':\n"
        "  Overall sentiment: positive (weighted score: +0.62)\n"
        "  Based on 4 relevant article(s).",
        step_results={
            "forecaster": {"confidence": 0.88},
            "news_analyst": {"relevance": 0.82},
            "risk_manager": {"should_trade": True, "risk_score": 3.8},
            "bull_researcher": {"confidence": 0.79},
            "bear_researcher": {"confidence": 0.42},
        },
        base_trade_confidence=0.60,
    )

    assert thresholds.trader_confidence_floor < 0.60
    assert thresholds.healthy_signals >= 3


def test_trade_thresholds_raise_when_signals_are_sparse():
    thresholds = build_signal_thresholds(
        news_summary="No relevant news articles found for: Will test event happen?. Sentiment: neutral (no signal).",
        step_results={
            "forecaster": {"confidence": 0.52},
            "news_analyst": {"relevance": 0.12},
            "risk_manager": {"should_trade": False, "risk_score": 7.5},
            "bull_researcher": {"confidence": 0.49},
            "bear_researcher": {"confidence": 0.51},
        },
        base_trade_confidence=0.60,
    )

    assert thresholds.trader_confidence_floor > 0.60
    assert thresholds.healthy_signals <= 1
    assert "signal coverage is sparse" in " ".join(thresholds.notes)


@pytest.mark.asyncio
async def test_debate_runner_blocks_weak_trade_when_adaptive_threshold_is_high():
    runner = DebateRunner()

    async def mock_completion_factory(prob, conf, side="yes"):
        async def fn(prompt):
            return f"""```json
{{"probability": {prob}, "confidence": {conf}, "base_rate": 0.5, "side": "{side}", "reasoning": "mock"}}
```"""

        return fn

    completions = {
        "forecaster": await mock_completion_factory(0.55, 0.52),
        "news_analyst": _weak_news_completion,
        "bull_researcher": await mock_completion_factory(0.58, 0.50),
        "bear_researcher": await mock_completion_factory(0.42, 0.51),
        "risk_manager": await mock_completion_factory(0.50, 0.40),
        "trader": _weak_trader_completion,
    }

    result = await runner.run_debate(
        {
            "title": "Will test event happen?",
            "yes_price": 45,
            "no_price": 55,
            "volume": 10000,
            "days_to_expiry": 14,
            "rules": "Resolves YES if event happens.",
            "news_summary": "No relevant news articles found for: Will test event happen?. Sentiment: neutral (no signal).",
        },
        completions,
        context={"portfolio": {"cash": 1000}},
    )

    assert result["action"] == "SKIP"
    assert "adaptive signal gate" in result["reasoning"].lower()
