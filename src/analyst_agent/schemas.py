import copy
import datetime as _dt
import json
from typing import Any


TREND_VALUES = frozenset({"bullish", "bearish", "sideways", "unknown"})
MOMENTUM_VALUES = frozenset({"strong", "weak", "neutral"})
VOLUME_SIGNAL_VALUES = frozenset({"increasing", "decreasing", "normal"})
UNCERTAINTY_VALUES = frozenset({"low", "medium", "high"})

LLM_OUTPUT_KEYS = frozenset(
    {"trend", "momentum", "volume_signal", "uncertainty", "summary"}
)

MAX_SUMMARY_LENGTH = 600
MAX_REASON_LENGTH = MAX_SUMMARY_LENGTH - 80  # leave room for the prefix text


class SchemaValidationError(Exception):
    """Raised when LLM output or analysis assembly fails validation."""


def _iso8601(value: Any) -> str:
    """Convert str, pd.Timestamp, or datetime to an ISO 8601 UTC string with Z suffix.

    tz-aware values are converted to UTC; tz-naive values are treated as UTC.
    Strings already ending in Z are returned as-is. No microseconds.
    """
    if isinstance(value, str):
        if value.endswith("Z"):
            return value
        return value + "Z"

    ts = None
    if isinstance(value, _dt.datetime):
        ts = value
    else:
        try:
            import pandas as pd

            if isinstance(value, pd.Timestamp):
                ts = value.to_pydatetime()
        except ImportError:  # pragma: no cover - pandas is a hard dependency
            pass

    if ts is None:
        raise SchemaValidationError(
            f"timestamp must be str, datetime, or pd.Timestamp, got {type(value).__name__}"
        )

    if ts.tzinfo is not None:
        ts = ts.astimezone(_dt.timezone.utc)
    else:
        ts = ts.replace(tzinfo=_dt.timezone.utc)

    ts = ts.replace(microsecond=0)
    return ts.isoformat().replace("+00:00", "Z")


def _normalize_enum(value: Any, field: str, allowed: frozenset) -> str:
    """Normalize an enum field: must be str, strip, lowercase, validate."""
    if not isinstance(value, str):
        raise SchemaValidationError(
            f"{field} must be a string, got {type(value).__name__}"
        )
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise SchemaValidationError(
            f"{field} must be one of {sorted(allowed)}, got {value!r}"
        )
    return normalized


def validate_llm_output(data: Any) -> dict:
    """Validate and normalize only the fields the LLM generates.

    Returns a new dict with exactly the five allowed keys. Extra keys are
    dropped. Enum fields are case-insensitive and normalized to lowercase.
    Raises SchemaValidationError on any invalid input.
    """
    if not isinstance(data, dict):
        raise SchemaValidationError(
            f"llm_output must be a dict, got {type(data).__name__}"
        )

    missing = [key for key in LLM_OUTPUT_KEYS if key not in data]
    if missing:
        raise SchemaValidationError(
            f"missing required keys: {sorted(missing)}"
        )

    result: dict[str, Any] = {}
    result["trend"] = _normalize_enum(data["trend"], "trend", TREND_VALUES)
    result["momentum"] = _normalize_enum(data["momentum"], "momentum", MOMENTUM_VALUES)
    result["volume_signal"] = _normalize_enum(
        data["volume_signal"], "volume_signal", VOLUME_SIGNAL_VALUES
    )
    result["uncertainty"] = _normalize_enum(
        data["uncertainty"], "uncertainty", UNCERTAINTY_VALUES
    )

    summary = data["summary"]
    if not isinstance(summary, str):
        raise SchemaValidationError(
            f"summary must be a string, got {type(summary).__name__}"
        )
    summary = summary.strip()
    if not summary:
        raise SchemaValidationError("summary must be a non-empty string")
    if len(summary) > MAX_SUMMARY_LENGTH:
        raise SchemaValidationError(
            f"summary must be at most {MAX_SUMMARY_LENGTH} characters, got {len(summary)}"
        )
    result["summary"] = summary

    return result


def build_fallback_llm_output(reason: str) -> dict:
    """Build a safe fallback LLM output with a truncated reason in the summary."""
    if not isinstance(reason, str):
        reason = str(reason)
    reason = reason.strip()
    prefix = "Fallback: "
    suffix = " — using defaults."
    max_reason = MAX_REASON_LENGTH
    if len(reason) > max_reason:
        reason = reason[: max_reason - 3].rstrip() + "..."
    summary = f"{prefix}{reason}{suffix}"
    if len(summary) > MAX_SUMMARY_LENGTH:
        summary = summary[:MAX_SUMMARY_LENGTH]
    return {
        "trend": "unknown",
        "momentum": "neutral",
        "volume_signal": "normal",
        "uncertainty": "high",
        "summary": summary,
    }


def build_analysis(
    symbol: str,
    timeframe: str,
    candle_close_time: Any,
    analyzed_at: Any,
    indicators: dict,
    llm_output: dict,
    rule_based_trend: str,
    llm_agrees_with_rules: bool,
    meta: dict,
) -> dict:
    """Assemble the final JSON-serializable analysis dict.

    Deep-copies ``indicators`` and ``meta`` so inputs are never mutated.
    Verifies JSON serializability with ``allow_nan=False``.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise SchemaValidationError("symbol must be a non-empty string")
    if not isinstance(timeframe, str) or not timeframe.strip():
        raise SchemaValidationError("timeframe must be a non-empty string")

    rule_based_trend = _normalize_enum(
        rule_based_trend, "rule_based_trend", TREND_VALUES
    )

    if llm_agrees_with_rules is not True and llm_agrees_with_rules is not False:
        raise SchemaValidationError(
            f"llm_agrees_with_rules must be a bool, got {type(llm_agrees_with_rules).__name__}"
        )

    validated_llm = validate_llm_output(llm_output)

    analysis: dict[str, Any] = {
        "symbol": symbol.strip(),
        "timeframe": timeframe.strip(),
        "candle_close_time": _iso8601(candle_close_time),
        "analyzed_at": _iso8601(analyzed_at),
        "indicators": copy.deepcopy(indicators),
        "llm_output": validated_llm,
        "rule_based_trend": rule_based_trend,
        "llm_agrees_with_rules": bool(llm_agrees_with_rules),
        "meta": copy.deepcopy(meta),
    }

    try:
        json.dumps(analysis, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(
            f"analysis is not JSON-serializable: {exc}"
        ) from exc

    return analysis
