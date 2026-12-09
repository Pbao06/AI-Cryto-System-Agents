import copy
import json
import math
import unittest
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.analyst_agent.schemas import (
    SchemaValidationError,
    build_analysis,
    build_fallback_llm_output,
    validate_llm_output,
)


def _valid_llm_output():
    return {
        "trend": "bullish",
        "momentum": "strong",
        "volume_signal": "increasing",
        "uncertainty": "low",
        "summary": "BTCUSDT shows strong bullish momentum with increasing volume.",
    }


def _valid_indicators():
    return {
        "close": 45000.0,
        "sma_20": 44900.0,
        "sma_50": 44800.0,
        "ema_20": 44950.0,
        "rsi_14": 65.5,
        "macd": {"line": 12.5, "signal": 10.2, "histogram": 2.3},
        "volume_change_pct": 5.0,
    }


def _valid_meta():
    return {"source": "binance", "latency_ms": 42}


class TestValidateLLMOutput(unittest.TestCase):
    def test_valid_output_passes(self):
        result = validate_llm_output(_valid_llm_output())
        self.assertEqual(result["trend"], "bullish")
        self.assertEqual(result["momentum"], "strong")
        self.assertEqual(result["volume_signal"], "increasing")
        self.assertEqual(result["uncertainty"], "low")
        self.assertEqual(result["summary"], "BTCUSDT shows strong bullish momentum with increasing volume.")
        self.assertEqual(set(result.keys()), {"trend", "momentum", "volume_signal", "uncertainty", "summary"})

    def test_case_normalization(self):
        data = _valid_llm_output()
        data["trend"] = " Bullish "
        data["momentum"] = "WEAK"
        data["volume_signal"] = "Decreasing"
        data["uncertainty"] = "HIGH"
        result = validate_llm_output(data)
        self.assertEqual(result["trend"], "bullish")
        self.assertEqual(result["momentum"], "weak")
        self.assertEqual(result["volume_signal"], "decreasing")
        self.assertEqual(result["uncertainty"], "high")

    def test_extra_keys_are_dropped(self):
        data = _valid_llm_output()
        data["close"] = 45000.0
        data["sma_20"] = 44900.0
        data["extra_field"] = "should be dropped"
        result = validate_llm_output(data)
        self.assertEqual(set(result.keys()), {"trend", "momentum", "volume_signal", "uncertainty", "summary"})
        self.assertNotIn("close", result)
        self.assertNotIn("extra_field", result)

    def test_missing_key_raises(self):
        data = _valid_llm_output()
        del data["summary"]
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_llm_output(data)
        self.assertIn("summary", str(ctx.exception))

    def test_not_a_dict_raises(self):
        with self.assertRaises(SchemaValidationError):
            validate_llm_output("not a dict")
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(None)
        with self.assertRaises(SchemaValidationError):
            validate_llm_output([1, 2, 3])

    def test_enum_non_string_raises(self):
        data = _valid_llm_output()
        data["trend"] = 123
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)
        data["trend"] = None
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)
        data["trend"] = ["bullish"]
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)
        data["trend"] = True
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)

    def test_enum_invalid_value_raises(self):
        data = _valid_llm_output()
        data["trend"] = "mooning"
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)
        data["trend"] = "bullish"
        data["momentum"] = "very_strong"
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)

    def test_summary_non_string_raises(self):
        data = _valid_llm_output()
        data["summary"] = 123
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)
        data["summary"] = None
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)

    def test_summary_empty_raises(self):
        data = _valid_llm_output()
        data["summary"] = ""
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)
        data["summary"] = "   "
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)

    def test_summary_too_long_raises(self):
        data = _valid_llm_output()
        data["summary"] = "x" * 601
        with self.assertRaises(SchemaValidationError):
            validate_llm_output(data)

    def test_summary_exactly_600_passes(self):
        data = _valid_llm_output()
        data["summary"] = "x" * 600
        result = validate_llm_output(data)
        self.assertEqual(len(result["summary"]), 600)


class TestBuildFallbackLLMOutput(unittest.TestCase):
    def test_fallback_output(self):
        result = build_fallback_llm_output("api timeout")
        self.assertEqual(result["trend"], "unknown")
        self.assertEqual(result["momentum"], "neutral")
        self.assertEqual(result["volume_signal"], "normal")
        self.assertEqual(result["uncertainty"], "high")
        self.assertIn("api timeout", result["summary"])
        self.assertEqual(set(result.keys()), {"trend", "momentum", "volume_signal", "uncertainty", "summary"})

    def test_fallback_passes_validation(self):
        result = build_fallback_llm_output("any reason")
        validated = validate_llm_output(result)
        self.assertEqual(validated["trend"], "unknown")

    def test_long_reason_truncated(self):
        long_reason = "x" * 1000
        result = build_fallback_llm_output(long_reason)
        validated = validate_llm_output(result)
        self.assertLessEqual(len(validated["summary"]), 600)


class TestBuildAnalysis(unittest.TestCase):
    def _valid_kwargs(self):
        return {
            "symbol": "BTCUSDT",
            "timeframe": "1h",
            "candle_close_time": "2023-01-01T10:00:00",
            "analyzed_at": "2023-01-01T10:05:00",
            "indicators": _valid_indicators(),
            "llm_output": _valid_llm_output(),
            "rule_based_trend": "bullish",
            "llm_agrees_with_rules": True,
            "meta": _valid_meta(),
        }

    def test_build_analysis_passes(self):
        result = build_analysis(**self._valid_kwargs())
        self.assertEqual(result["symbol"], "BTCUSDT")
        self.assertEqual(result["timeframe"], "1h")
        self.assertEqual(result["candle_close_time"], "2023-01-01T10:00:00Z")
        self.assertEqual(result["analyzed_at"], "2023-01-01T10:05:00Z")
        self.assertEqual(result["rule_based_trend"], "bullish")
        self.assertTrue(result["llm_agrees_with_rules"])
        self.assertEqual(result["indicators"]["close"], 45000.0)
        self.assertEqual(result["meta"]["source"], "binance")

    def test_output_json_serializable(self):
        result = build_analysis(**self._valid_kwargs())
        json.dumps(result, allow_nan=False)

    def test_rule_based_trend_invalid_raises(self):
        kwargs = self._valid_kwargs()
        kwargs["rule_based_trend"] = "mooning"
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)

    def test_rule_based_trend_case_normalized(self):
        kwargs = self._valid_kwargs()
        kwargs["rule_based_trend"] = " BULLISH "
        result = build_analysis(**kwargs)
        self.assertEqual(result["rule_based_trend"], "bullish")

    def test_llm_agrees_with_rules_non_bool_raises(self):
        kwargs = self._valid_kwargs()
        kwargs["llm_agrees_with_rules"] = "yes"
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)
        kwargs["llm_agrees_with_rules"] = 1
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)
        kwargs["llm_agrees_with_rules"] = None
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)

    def test_llm_output_invalid_raises(self):
        kwargs = self._valid_kwargs()
        kwargs["llm_output"] = {"trend": "invalid"}
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)

    def test_nan_in_indicators_raises(self):
        kwargs = self._valid_kwargs()
        kwargs["indicators"] = copy.deepcopy(_valid_indicators())
        kwargs["indicators"]["close"] = float("nan")
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)

    def test_inf_in_indicators_raises(self):
        kwargs = self._valid_kwargs()
        kwargs["indicators"] = copy.deepcopy(_valid_indicators())
        kwargs["indicators"]["close"] = float("inf")
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)

    def test_indicators_not_mutated(self):
        kwargs = self._valid_kwargs()
        indicators_copy = copy.deepcopy(kwargs["indicators"])
        build_analysis(**kwargs)
        self.assertEqual(kwargs["indicators"], indicators_copy)

    def test_meta_not_mutated(self):
        kwargs = self._valid_kwargs()
        meta_copy = copy.deepcopy(kwargs["meta"])
        build_analysis(**kwargs)
        self.assertEqual(kwargs["meta"], meta_copy)

    def test_candle_close_time_datetime(self):
        kwargs = self._valid_kwargs()
        kwargs["candle_close_time"] = datetime(2023, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        result = build_analysis(**kwargs)
        self.assertIsInstance(result["candle_close_time"], str)

    def test_candle_close_time_pandas_timestamp(self):
        kwargs = self._valid_kwargs()
        kwargs["candle_close_time"] = pd.Timestamp("2023-01-01T10:00:00")
        result = build_analysis(**kwargs)
        self.assertIsInstance(result["candle_close_time"], str)

    def test_analyzed_at_datetime(self):
        kwargs = self._valid_kwargs()
        kwargs["analyzed_at"] = datetime(2023, 1, 1, 10, 5, 0, tzinfo=timezone.utc)
        result = build_analysis(**kwargs)
        self.assertIsInstance(result["analyzed_at"], str)

    def test_iso8601_z_suffix_on_naive_datetime(self):
        kwargs = self._valid_kwargs()
        kwargs["candle_close_time"] = datetime(2023, 1, 1, 10, 0, 0)
        result = build_analysis(**kwargs)
        self.assertEqual(result["candle_close_time"], "2023-01-01T10:00:00Z")

    def test_iso8601_no_microseconds(self):
        kwargs = self._valid_kwargs()
        kwargs["candle_close_time"] = datetime(2023, 1, 1, 10, 0, 0, 500000, tzinfo=timezone.utc)
        result = build_analysis(**kwargs)
        self.assertEqual(result["candle_close_time"], "2023-01-01T10:00:00Z")

    def test_iso8601_string_with_z_not_doubled(self):
        kwargs = self._valid_kwargs()
        kwargs["candle_close_time"] = "2023-01-01T10:00:00Z"
        result = build_analysis(**kwargs)
        self.assertEqual(result["candle_close_time"], "2023-01-01T10:00:00Z")

    def test_iso8601_string_without_z_gets_z(self):
        kwargs = self._valid_kwargs()
        kwargs["candle_close_time"] = "2023-01-01T10:00:00"
        result = build_analysis(**kwargs)
        self.assertEqual(result["candle_close_time"], "2023-01-01T10:00:00Z")

    def test_iso8601_tz_aware_converted_to_utc(self):
        kwargs = self._valid_kwargs()
        kwargs["candle_close_time"] = datetime(2023, 1, 1, 15, 0, 0, tzinfo=timezone(timedelta(hours=5)))
        result = build_analysis(**kwargs)
        self.assertEqual(result["candle_close_time"], "2023-01-01T10:00:00Z")

    def test_empty_symbol_raises(self):
        kwargs = self._valid_kwargs()
        kwargs["symbol"] = ""
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)

    def test_empty_timeframe_raises(self):
        kwargs = self._valid_kwargs()
        kwargs["timeframe"] = "   "
        with self.assertRaises(SchemaValidationError):
            build_analysis(**kwargs)


if __name__ == "__main__":
    unittest.main()
