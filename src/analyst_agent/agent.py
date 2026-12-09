import copy
import json
import math
import re

import pandas as pd
from src.analyst_agent.indicators import (
    IndicatorInputError,
    compute_indicators,
    last_closed_candle_open_time,
    _interval_ms,
    _to_utc_naive,
    _utc_now,
)
from src.analyst_agent.ollama_client import OllamaClientError
from src.analyst_agent.schemas import (
    MAX_SUMMARY_LENGTH,
    SchemaValidationError,
    TREND_VALUES,
    build_analysis,
    build_fallback_llm_output,
    validate_llm_output,
)


MAX_SYMBOL_LENGTH = 20
MAX_TIMEFRAME_LENGTH = 10
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]+$")
TIMEFRAME_PATTERN = re.compile(r"^[1-9][0-9]*[mhdwM]$")


def _utc_now_agent() -> str:
    """Current UTC time as an ISO 8601 string (monkeypatchable for tests)."""
    return _utc_now().isoformat()


def rule_based_volume_signal(indicators: dict) -> str:
    """Heuristic rule for volume_signal (not a prediction).

    volume_change_pct >= 25  -> "increasing"
    volume_change_pct <= -25 -> "decreasing"
    otherwise                -> "normal"
    """
    vcp = indicators["volume_change_pct"]
    if vcp >= 25:
        return "increasing"
    if vcp <= -25:
        return "decreasing"
    return "normal"


def rule_based_momentum(indicators: dict) -> str:
    """Heuristic rule for momentum (not a prediction).

    "strong" if (rsi_14 >= 60 and macd.histogram > 0)
             or (rsi_14 <= 40 and macd.histogram < 0)
    "neutral" if 45 <= rsi_14 <= 55
    otherwise "weak"
    """
    rsi = indicators["rsi_14"]
    histogram = indicators["macd"]["histogram"]

    if 45 <= rsi <= 55:
        return "neutral"
    if (rsi >= 60 and histogram > 0) or (rsi <= 40 and histogram < 0):
        return "strong"
    return "weak"


def rule_based_trend(indicators: dict) -> str:
    """Determine a rule-based trend from indicator values.

    Rules:
      - bullish if close > sma_50 AND macd.histogram > 0 AND rsi_14 >= 50
      - bearish if close < sma_50 AND macd.histogram < 0 AND rsi_14 <= 50
      - otherwise sideways
    """
    close = indicators["close"]
    sma_50 = indicators["sma_50"]
    histogram = indicators["macd"]["histogram"]
    rsi_14 = indicators["rsi_14"]

    if close > sma_50 and histogram > 0 and rsi_14 >= 50:
        return "bullish"
    if close < sma_50 and histogram < 0 and rsi_14 <= 50:
        return "bearish"
    return "sideways"


def build_prompt(
    symbol: str,
    timeframe: str,
    indicators: dict,
    rule_trend: str,
) -> tuple[str, str]:
    """Build the system and user prompts for the LLM.

    Sends ONLY the computed numbers. No raw DataFrame, no price predictions.
    """
    system = (
        "You interpret the numeric market data given below. "
        "Never invent or recalculate values. "
        "Do not claim indicators predict future prices. "
        "Do not state uncertainty, confidence, or probabilities in summary; "
        "describe only trend, momentum and volume. "
        "volume_signal must follow volume_change_pct: strongly negative means decreasing. "
        "momentum \"strong\" only when RSI is far from 50 (>=60 or <=40) with matching MACD histogram. "
        "Reply ONLY with a JSON object with exactly the keys: "
        "trend, momentum, volume_signal, uncertainty, summary. "
        "Allowed values: trend in {bullish, bearish, sideways, unknown}; "
        "momentum in {strong, weak, neutral}; "
        "volume_signal in {increasing, decreasing, normal}; "
        "uncertainty in {low, medium, high}. "
        "summary must be a short plain-text string."
    )

    user = (
        f"Symbol: {symbol}\n"
        f"Timeframe: {timeframe}\n"
        f"Rule-based trend: {rule_trend}\n"
        f"Close: {indicators['close']}\n"
        f"SMA 20: {indicators['sma_20']}\n"
        f"SMA 50: {indicators['sma_50']}\n"
        f"EMA 20: {indicators['ema_20']}\n"
        f"RSI 14: {indicators['rsi_14']}\n"
        f"MACD line: {indicators['macd']['line']}\n"
        f"MACD signal: {indicators['macd']['signal']}\n"
        f"MACD histogram: {indicators['macd']['histogram']}\n"
        f"Volume change pct: {indicators['volume_change_pct']}\n"
    )
    return system, user


_FORBIDDEN_SUMMARY_WORDS = re.compile(
    r"\b(?:uncertain(?:ty)?|confiden(?:ce|t)|certain(?:ty)?|probability|probable|likely|chance)\b",
    re.IGNORECASE,
)
_FORBIDDEN_PERCENT = re.compile(r"\d+\s*%", re.IGNORECASE)


def _strip_forbidden_clauses(text: str) -> str:
    """Remove clauses containing forbidden words or percentages.

    Splits on commas, drops any clause containing a forbidden word or
    percentage, then rejoins with clean punctuation.
    """
    clauses = text.split(",")
    kept_clauses = []
    for clause in clauses:
        clause_stripped = clause.strip()
        if not clause_stripped:
            continue
        if _FORBIDDEN_SUMMARY_WORDS.search(clause_stripped):
            continue
        if _FORBIDDEN_PERCENT.search(clause_stripped):
            continue
        kept_clauses.append(clause_stripped)
    result = ", ".join(kept_clauses)
    result = re.sub(r"\s+", " ", result).strip()
    if result and result[-1] not in ".!?":
        result += "."
    return result


def sanitize_summary(text: str, indicators: dict) -> str:
    """Remove uncertainty/confidence/probability mentions from LLM summary.

    Drops clauses containing forbidden words or percentages. If nothing
    meaningful remains, returns a neutral short text built from the final
    enum values only (trend, momentum, volume_signal). Never invents numbers.
    """
    if not isinstance(text, str):
        text = ""
    cleaned = _strip_forbidden_clauses(text)
    if cleaned:
        return cleaned

    trend = indicators.get("trend", "unknown")
    momentum = indicators.get("momentum", "neutral")
    volume = indicators.get("volume_signal", "normal")
    return f"{trend} trend, {momentum} momentum, {volume} volume."


def _ensure_sentence_end(text: str) -> str:
    """Ensure text ends with sentence punctuation."""
    text = text.strip()
    if not text:
        return text
    if text[-1] in ".!?":
        return text
    return text + "."


def _build_note(disagreed: list[str], used_fallback: bool) -> str:
    """Build the Python-generated note with correct grammar."""
    if used_fallback:
        return "Note: fallback used; no LLM analysis."
    if not disagreed:
        return None
    if len(disagreed) == 1:
        return f"Note: {disagreed[0]} differs from rule-based check."
    if len(disagreed) == 2:
        return f"Note: {disagreed[0]} and {disagreed[1]} differ from rule-based check."
    return f"Note: {', '.join(disagreed[:-1])} and {disagreed[-1]} differ from rule-based check."


def _validate_symbol_timeframe(symbol: str, timeframe: str) -> None:
    if not isinstance(symbol, str) or not SYMBOL_PATTERN.match(symbol):
        raise SchemaValidationError(
            f"symbol must be alphanumeric uppercase, got {symbol!r}"
        )
    if len(symbol) > MAX_SYMBOL_LENGTH:
        raise SchemaValidationError(f"symbol too long (max {MAX_SYMBOL_LENGTH})")
    if not isinstance(timeframe, str) or not TIMEFRAME_PATTERN.match(timeframe):
        raise SchemaValidationError(
            f"timeframe must be like '1h', '15m', '1d', got {timeframe!r}"
        )
    if len(timeframe) > MAX_TIMEFRAME_LENGTH:
        raise SchemaValidationError(f"timeframe too long (max {MAX_TIMEFRAME_LENGTH})")


class MarketAnalystAgent:
    """Orchestrates market data analysis: indicators + LLM + cross-check."""

    def __init__(
        self,
        client,
        prompt_version: str = "v2",
        max_retries: int = 2,
    ):
        if not hasattr(client, "generate_json"):
            raise SchemaValidationError(
                "client must have a generate_json(prompt, system=None) method"
            )
        if not isinstance(prompt_version, str) or not prompt_version.strip():
            raise SchemaValidationError("prompt_version must be a non-empty string")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise SchemaValidationError("max_retries must be a non-negative integer")

        self.client = client
        self.prompt_version = prompt_version.strip()
        self.max_retries = max_retries

    def _get_client_attr(self, name: str, default: str = "unknown") -> str:
        try:
            value = getattr(self.client, name, default)
        except Exception:
            value = default
        return str(value) if value is not None else default

    def analyze(
        self,
        df,
        symbol: str = "BTCUSDT",
        timeframe: str = "1h",
        now=None,
    ) -> dict:
        """Run the full analysis pipeline and return a JSON-serializable dict."""
        _validate_symbol_timeframe(symbol, timeframe)

        # Single clock value used everywhere in this call
        now_resolved = _to_utc_naive(now) if now is not None else _utc_now()

        # Step 1: compute indicators (IndicatorInputError propagates)
        indicators = compute_indicators(df, interval=timeframe, now=now_resolved)

        # Step 2: candle close time from last closed candle
        last_closed_open = last_closed_candle_open_time(
            df, interval=timeframe, now=now_resolved
        )
        interval_ms = _interval_ms(timeframe)
        candle_close_time = pd.Timestamp(last_closed_open) + pd.Timedelta(
            milliseconds=interval_ms
        )

        # Step 3: rule-based trend
        rule_trend = rule_based_trend(indicators)

        # Step 4: build prompt
        system_prompt, user_prompt = build_prompt(
            symbol, timeframe, indicators, rule_trend
        )

        # Step 5: call LLM with retries
        llm_output = None
        attempts = 0
        used_fallback = False
        last_error = None

        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            try:
                raw = self.client.generate_json(user_prompt, system=system_prompt)
                parsed = json.loads(raw)
                llm_output = validate_llm_output(parsed)
                last_error = None
                break
            except (OllamaClientError, json.JSONDecodeError, SchemaValidationError) as exc:
                last_error = exc
                continue

        if llm_output is None:
            used_fallback = True
            fallback_reason = (
                f"LLM failed after {attempts} attempt(s): {type(last_error).__name__}"
                if last_error is not None
                else "LLM failed after retries"
            )
            llm_output = build_fallback_llm_output(fallback_reason)

        # Step 6: cross-check
        rule_volume = rule_based_volume_signal(indicators)
        rule_momentum = rule_based_momentum(indicators)

        llm_trend = llm_output["trend"]
        llm_volume = llm_output["volume_signal"]
        llm_momentum = llm_output["momentum"]

        trend_agrees = llm_trend == rule_trend
        volume_agrees = llm_volume == rule_volume
        momentum_agrees = llm_momentum == rule_momentum

        mismatch_count = sum(
            [not trend_agrees, not volume_agrees, not momentum_agrees]
        )

        # Existing trend rule: trend mismatch -> at least medium, both
        # trend and another mismatch -> high
        if not trend_agrees:
            if llm_trend in ("bullish", "bearish") and rule_trend in ("bullish", "bearish"):
                llm_output["uncertainty"] = "high"
            elif llm_trend == "sideways" and rule_trend in ("bullish", "bearish"):
                if llm_output["uncertainty"] == "low":
                    llm_output["uncertainty"] = "medium"

        # Volume or momentum mismatch -> at least medium
        if not volume_agrees or not momentum_agrees:
            if llm_output["uncertainty"] == "low":
                llm_output["uncertainty"] = "medium"

        # Two or more mismatches -> high
        if mismatch_count >= 2:
            llm_output["uncertainty"] = "high"

        if used_fallback:
            trend_agrees = False
            volume_agrees = False
            momentum_agrees = False
            llm_output["uncertainty"] = "high"

        # Append Python-generated note to summary when any check disagreed
        if used_fallback:
            note = _build_note([], used_fallback=True)
        elif mismatch_count > 0:
            disagreed = []
            if not trend_agrees:
                disagreed.append("trend")
            if not volume_agrees:
                disagreed.append("volume")
            if not momentum_agrees:
                disagreed.append("momentum")
            note = _build_note(disagreed, used_fallback=False)
        else:
            note = None

        if note is not None:
            # Sanitize the LLM part first (never touch the note)
            llm_summary = sanitize_summary(llm_output["summary"], llm_output)
            llm_summary = _ensure_sentence_end(llm_summary)

            note_len = len(note)
            max_llm_len = MAX_SUMMARY_LENGTH - note_len - 1  # space for separator
            if len(llm_summary) + 1 + note_len > MAX_SUMMARY_LENGTH:
                truncate_to = MAX_SUMMARY_LENGTH - note_len - 1 - 3
                llm_summary = llm_summary[:truncate_to].rstrip() + "..."
            llm_output["summary"] = llm_summary + " " + note

        # Step 7: meta
        client_model = self._get_client_attr("model", "unknown")
        client_temperature = self._get_client_attr("temperature", None)
        try:
            temperature = float(client_temperature)
        except (TypeError, ValueError):
            temperature = None

        client_seed = self._get_client_attr("seed", None)
        try:
            seed = int(client_seed) if client_seed not in (None, "unknown") else None
        except (TypeError, ValueError):
            seed = None

        meta = {
            "model": client_model,
            "prompt_version": self.prompt_version,
            "temperature": temperature,
            "seed": seed,
            "attempts": attempts,
            "used_fallback": used_fallback,
            "rule_volume_signal": rule_volume,
            "rule_momentum": rule_momentum,
            "volume_agrees": volume_agrees,
            "momentum_agrees": momentum_agrees,
        }

        # Step 8: assemble
        return build_analysis(
            symbol=symbol,
            timeframe=timeframe,
            candle_close_time=candle_close_time,
            analyzed_at=now_resolved,
            indicators=indicators,
            llm_output=llm_output,
            rule_based_trend=rule_trend,
            llm_agrees_with_rules=trend_agrees,
            meta=meta,
        )
