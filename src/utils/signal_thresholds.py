"""
Adaptive signal-threshold helpers for trading decisions.

The bot has multiple signals that can be healthy, weak, or unavailable.
These helpers keep missing signals from vetoing trades outright while still
raising the bar when evidence is sparse.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping, Optional

from src.config.settings import settings


@dataclass(frozen=True)
class SignalThresholds:
    """Adaptive thresholds used across the trading pipeline."""

    news_relevance_floor: float
    forecaster_confidence_floor: float
    risk_confidence_floor: float
    trader_confidence_floor: float
    healthy_signals: int
    available_signals: int
    missing_signals: int
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict for logging, prompts, and API payloads."""
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data

    def to_prompt_block(self) -> str:
        """Format a compact explanation for model prompts."""
        notes = "; ".join(self.notes) if self.notes else "none"
        return (
            "Adaptive signal thresholds:\n"
            f"- news_relevance_floor={self.news_relevance_floor:.2f}\n"
            f"- forecaster_confidence_floor={self.forecaster_confidence_floor:.2f}\n"
            f"- risk_confidence_floor={self.risk_confidence_floor:.2f}\n"
            f"- trader_confidence_floor={self.trader_confidence_floor:.2f}\n"
            f"- healthy_signals={self.healthy_signals}/{self.available_signals}\n"
            f"- missing_signals={self.missing_signals}\n"
            f"- notes={notes}"
        )


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def calculate_news_relevance_floor(article_count: int, base: Optional[float] = None) -> float:
    """
    Lower the relevance floor slightly when we have a sparse article pool.

    This helps new or narrow markets avoid a hard zero-article outcome while
    still keeping noisy matches out.
    """
    base_threshold = base if base is not None else settings.sentiment.relevance_threshold
    scarcity = max(0, 6 - max(0, article_count))
    adjustment = scarcity * 0.02
    return clamp(base_threshold - adjustment, 0.12, 0.35)


def _extract_number(result: Mapping[str, Any], key: str) -> Optional[float]:
    value = result.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_truthy(value: Any) -> bool:
    return bool(value) and str(value).lower() not in {"false", "0", "none", "null"}


def build_signal_thresholds(
    *,
    market_data: Optional[Mapping[str, Any]] = None,
    step_results: Optional[Mapping[str, Mapping[str, Any]]] = None,
    news_summary: str = "",
    base_trade_confidence: Optional[float] = None,
) -> SignalThresholds:
    """
    Build an adaptive threshold set from the signal evidence currently available.

    Missing signals do not veto a trade by themselves, but they raise the final
    confidence requirement. Strong available signals can lower that floor a bit.
    """
    market_data = market_data or {}
    step_results = step_results or {}
    notes: list[str] = []

    # News relevance floor: lower it slightly when article coverage is thin.
    article_count = None
    if "Based on" in news_summary and "relevant article" in news_summary:
        import re

        match = re.search(r"Based on\s+(\d+)\s+relevant article", news_summary)
        if match:
            article_count = int(match.group(1))
    if article_count is None:
        article_count = int(market_data.get("_news_article_count") or 0)

    news_relevance_floor = calculate_news_relevance_floor(article_count)
    if article_count == 0:
        notes.append("news sparse; lowering relevance floor but requiring stronger trade confidence")
    elif article_count <= 2:
        notes.append("few news articles; keeping relevance floor moderate")

    # Base trade confidence floor. Slightly lower than the repo-wide default,
    # but it rises when signals are missing or weak.
    base_floor = base_trade_confidence if base_trade_confidence is not None else settings.trading.min_confidence_to_trade
    trader_confidence_floor = clamp(max(0.50, base_floor - 0.02), 0.50, 0.80)

    available_signals = 0
    healthy_signals = 0

    # Forecaster
    forecaster = step_results.get("forecaster", {})
    forecaster_conf = _extract_number(forecaster, "confidence")
    if forecaster_conf is not None:
        available_signals += 1
        if forecaster_conf >= max(0.55, base_floor - 0.05):
            healthy_signals += 1
        elif forecaster_conf < 0.50:
            notes.append(f"forecaster confidence weak ({forecaster_conf:.2f})")

    # News analyst
    news = step_results.get("news_analyst", {})
    news_relevance = _extract_number(news, "relevance")
    if news_relevance is not None:
        available_signals += 1
        if news_relevance >= news_relevance_floor:
            healthy_signals += 1
        elif news_relevance < news_relevance_floor:
            notes.append(f"news relevance weak ({news_relevance:.2f} < {news_relevance_floor:.2f})")
    elif news_summary:
        available_signals += 1
        if (
            "No relevant news articles found" in news_summary
            or "neutral (no signal)" in news_summary
            or "News search unavailable" in news_summary
            or "Search timeout" in news_summary
        ):
            notes.append("news unavailable; counting as missing signal")
        elif "Based on" in news_summary or "News Sentiment for" in news_summary or "key signals" in news_summary.lower():
            healthy_signals += 1
        else:
            notes.append("news context present but not clearly grounded; raising final threshold modestly")

    # Risk manager
    risk = step_results.get("risk_manager", {})
    risk_should_trade = risk.get("should_trade")
    risk_score = _extract_number(risk, "risk_score")
    if risk_should_trade is not None or risk_score is not None:
        available_signals += 1
        if _is_truthy(risk_should_trade) and (risk_score is None or risk_score <= 5.5):
            healthy_signals += 1
        else:
            notes.append(
                "risk manager is cautious; trade confidence will be raised accordingly"
            )

    # Bull/bear are directional evidence, but only count them when confident.
    for role, label in (("bull_researcher", "bull"), ("bear_researcher", "bear")):
        result = step_results.get(role, {})
        confidence = _extract_number(result, "confidence")
        if confidence is None:
            continue
        available_signals += 1
        if confidence >= 0.65:
            healthy_signals += 1
        else:
            notes.append(f"{label} confidence weak ({confidence:.2f})")

    missing_signals = max(0, available_signals - healthy_signals)

    # Final decision floor:
    # - fewer healthy signals => higher threshold
    # - stronger healthy support => slightly lower threshold
    # - sparse/no news => raise the bar a bit, but do not block outright
    trader_confidence_floor = clamp(
        trader_confidence_floor
        + (0.05 * missing_signals)
        - (0.02 * max(0, healthy_signals - 2)),
        0.50,
        0.85,
    )

    forecaster_floor = clamp(
        max(0.50, base_floor - 0.05)
        + (0.03 * missing_signals)
        - (0.02 * max(0, healthy_signals - 2)),
        0.50,
        0.75,
    )
    risk_floor = clamp(
        5.5 + (0.5 * missing_signals) - (0.25 * max(0, healthy_signals - 2)),
        4.5,
        8.0,
    )

    if healthy_signals >= 3:
        notes.append("signal coverage is healthy; slightly lower final threshold")
    elif healthy_signals <= 1:
        notes.append("signal coverage is sparse; requiring stronger final conviction")

    return SignalThresholds(
        news_relevance_floor=round(news_relevance_floor, 3),
        forecaster_confidence_floor=round(forecaster_floor, 3),
        risk_confidence_floor=round(risk_floor, 3),
        trader_confidence_floor=round(trader_confidence_floor, 3),
        healthy_signals=healthy_signals,
        available_signals=available_signals,
        missing_signals=missing_signals,
        notes=tuple(notes),
    )
