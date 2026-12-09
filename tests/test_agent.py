import copy
import json
import math
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from src.analyst_agent.agent import (
    MarketAnalystAgent,
    rule_based_trend,
    rule_based_volume_signal,
    rule_based_momentum,
    sanitize_summary,
    build_prompt,
    _validate_symbol_timeframe,
)
from src.analyst_agent.indicators import (
    IndicatorInputError,
    compute_indicators,
    last_closed_candle_open_time,
)
from src.analyst_agent.schemas import (
    SchemaValidationError,
    validate_llm_output,
    build_fallback_llm_output,
)
from src.analyst_agent.ollama_client import OllamaClientError


def _make_ohlcv_df(rows=120, start="2023-01-01", close_start=45000.0):
    times = pd.date_range(start, periods=rows, freq="1h")
    data = {
        "open_time": times,
        "open": [close_start + i * 10 for i in range(rows)],
        "high": [close_start + i * 10 + 100 for i in range(rows)],
        "low": [close_start + i * 10 - 100 for i in range(rows)],
        "close": [close_start + i * 10 for i in range(rows)],
        "volume": [100.0 + i for i in range(rows)],
    }
    return pd.DataFrame(data)


def _make_indicators(close=45500.0, sma_50=45000.0, histogram=5.0, rsi=60.0):
    return {
        "close": close,
        "sma_20": 45400.0,
        "sma_50": sma_50,
        "ema_20": 45450.0,
        "rsi_14": rsi,
        "macd": {"line": 10.0, "signal": 5.0, "histogram": histogram},
        "volume_change_pct": 3.0,
    }


def _make_valid_llm_output():
    return {
        "trend": "bullish",
        "momentum": "strong",
        "volume_signal": "increasing",
        "uncertainty": "low",
        "summary": "Strong bullish momentum detected.",
    }


class _FakeClient:
    """Injectable fake client for tests."""

    def __init__(self, responses=None, model="test-model", temperature=0.1,
                 should_fail=False, fail_count=0):
        self._responses = responses or []
        self._call_count = 0
        self.model = model
        self.temperature = temperature
        self.should_fail = should_fail
        self.fail_count = fail_count
        self.calls = []

    def generate_json(self, prompt, system=None):
        self.calls.append((prompt, system))
        self._call_count += 1

        if self.should_fail and self._call_count <= self.fail_count:
            raise OllamaClientError("simulated failure")

        if self._responses:
            return self._responses.pop(0)

        return json.dumps(_make_valid_llm_output())


class TestRuleBasedTrend(unittest.TestCase):
    def test_bullish(self):
        ind = _make_indicators(close=45500, sma_50=45000, histogram=5.0, rsi=60.0)
        self.assertEqual(rule_based_trend(ind), "bullish")

    def test_bearish(self):
        ind = _make_indicators(close=44500, sma_50=45000, histogram=-5.0, rsi=40.0)
        self.assertEqual(rule_based_trend(ind), "bearish")

    def test_sideways(self):
        ind = _make_indicators(close=45000, sma_50=45000, histogram=0.0, rsi=50.0)
        self.assertEqual(rule_based_trend(ind), "sideways")

    def test_rsi_exactly_50_bullish(self):
        ind = _make_indicators(close=45500, sma_50=45000, histogram=5.0, rsi=50.0)
        self.assertEqual(rule_based_trend(ind), "bullish")

    def test_rsi_exactly_50_bearish(self):
        ind = _make_indicators(close=44500, sma_50=45000, histogram=-5.0, rsi=50.0)
        self.assertEqual(rule_based_trend(ind), "bearish")

    def test_histogram_exactly_zero_sideways(self):
        ind = _make_indicators(close=45500, sma_50=45000, histogram=0.0, rsi=60.0)
        self.assertEqual(rule_based_trend(ind), "sideways")


class TestRuleBasedVolumeSignal(unittest.TestCase):
    def _ind(self, vcp):
        ind = _make_indicators()
        ind["volume_change_pct"] = vcp
        return ind

    def test_increasing(self):
        ind = self._ind(30.0)
        self.assertEqual(rule_based_volume_signal(ind), "increasing")

    def test_decreasing(self):
        ind = self._ind(-30.0)
        self.assertEqual(rule_based_volume_signal(ind), "decreasing")

    def test_normal(self):
        ind = self._ind(10.0)
        self.assertEqual(rule_based_volume_signal(ind), "normal")

    def test_boundary_25_increasing(self):
        ind = self._ind(25.0)
        self.assertEqual(rule_based_volume_signal(ind), "increasing")

    def test_boundary_24_9_normal(self):
        ind = self._ind(24.9)
        self.assertEqual(rule_based_volume_signal(ind), "normal")

    def test_boundary_minus_25_decreasing(self):
        ind = self._ind(-25.0)
        self.assertEqual(rule_based_volume_signal(ind), "decreasing")

    def test_boundary_minus_24_9_normal(self):
        ind = self._ind(-24.9)
        self.assertEqual(rule_based_volume_signal(ind), "normal")


class TestRuleBasedMomentum(unittest.TestCase):
    def test_strong_positive(self):
        ind = _make_indicators(rsi=60.0, histogram=5.0)
        self.assertEqual(rule_based_momentum(ind), "strong")

    def test_strong_negative(self):
        ind = _make_indicators(rsi=40.0, histogram=-5.0)
        self.assertEqual(rule_based_momentum(ind), "strong")

    def test_neutral_55(self):
        ind = _make_indicators(rsi=55.0)
        self.assertEqual(rule_based_momentum(ind), "neutral")

    def test_neutral_45(self):
        ind = _make_indicators(rsi=45.0)
        self.assertEqual(rule_based_momentum(ind), "neutral")

    def test_momentum_gap_rsi_58_weak(self):
        # RSI 58 with histogram > 0 -> weak (not strong, because RSI < 60)
        ind = _make_indicators(rsi=58.0, histogram=5.0)
        self.assertEqual(rule_based_momentum(ind), "weak")

    def test_momentum_gap_rsi_42_weak(self):
        # RSI 42 with histogram < 0 -> weak (not strong, because RSI > 40)
        ind = _make_indicators(rsi=42.0, histogram=-5.0)
        self.assertEqual(rule_based_momentum(ind), "weak")

    def test_neutral_rsi_50_histogram_zero(self):
        ind = _make_indicators(rsi=50.0, histogram=0.0)
        self.assertEqual(rule_based_momentum(ind), "neutral")


class TestSanitizeSummary(unittest.TestCase):
    def _ind(self):
        ind = _make_indicators()
        ind["trend"] = "bullish"
        ind["momentum"] = "strong"
        ind["volume_signal"] = "increasing"
        return ind

    def test_removes_low_uncertainty(self):
        result = sanitize_summary("Bullish trend, low uncertainty.", self._ind())
        self.assertEqual(result, "Bullish trend.")

    def test_removes_confidence_percent(self):
        result = sanitize_summary("Strong momentum, confidence 80%.", self._ind())
        self.assertEqual(result, "Strong momentum.")

    def test_removes_high_probability(self):
        result = sanitize_summary("High probability of gain.", self._ind())
        self.assertEqual(result, self._neutral_text())

    def test_removes_likely(self):
        result = sanitize_summary("Price is likely to rise.", self._ind())
        self.assertEqual(result, self._neutral_text())

    def test_removes_percent(self):
        result = sanitize_summary("Volume up 80%.", self._ind())
        self.assertEqual(result, self._neutral_text())

    def test_keeps_clean_text(self):
        result = sanitize_summary("Bullish trend, strong momentum.", self._ind())
        self.assertEqual(result, "Bullish trend, strong momentum.")

    def test_empty_after_sanitize_uses_neutral(self):
        result = sanitize_summary("Uncertain. Confidence 90%.", self._ind())
        self.assertEqual(result, self._neutral_text())

    def test_no_leftover_commas_or_spaces(self):
        result = sanitize_summary("Bullish trend, low uncertainty, strong momentum.", self._ind())
        self.assertEqual(result, "Bullish trend, strong momentum.")

    def test_note_not_altered_by_sanitize(self):
        # sanitize_summary only receives the LLM part, never the note
        result = sanitize_summary("Bullish trend, low uncertainty.", self._ind())
        self.assertNotIn("Note:", result)
        self.assertNotIn("differs", result)

    def _neutral_text(self):
        ind = self._ind()
        return f"{ind['trend']} trend, {ind['momentum']} momentum, {ind['volume_signal']} volume."


class TestBuildPrompt(unittest.TestCase):
    def test_prompt_contains_numbers_and_no_dataframe(self):
        ind = _make_indicators()
        system, user = build_prompt("BTCUSDT", "1h", ind, "bullish")

        self.assertIn("45500", system + user)
        self.assertIn("predict", system.lower())
        self.assertIn("JSON object", system)
        self.assertNotIn("DataFrame", system + user)
        self.assertIn("bullish", user)

    def test_system_prompt_instruction(self):
        system, _ = build_prompt("BTCUSDT", "1h", _make_indicators(), "sideways")
        self.assertIn("never invent", system.lower())
        self.assertIn("recalculate", system.lower())


class TestValidateSymbolTimeframe(unittest.TestCase):
    def test_valid(self):
        _validate_symbol_timeframe("BTCUSDT", "1h")
        _validate_symbol_timeframe("ETHUSDT", "15m")

    def test_invalid_symbol(self):
        with self.assertRaises(SchemaValidationError):
            _validate_symbol_timeframe("btcusdt", "1h")  # lowercase
        with self.assertRaises(SchemaValidationError):
            _validate_symbol_timeframe("BTC-USDT", "1h")  # hyphen
        with self.assertRaises(SchemaValidationError):
            _validate_symbol_timeframe("", "1h")

    def test_invalid_timeframe(self):
        with self.assertRaises(SchemaValidationError):
            _validate_symbol_timeframe("BTCUSDT", "invalid")
        with self.assertRaises(SchemaValidationError):
            _validate_symbol_timeframe("BTCUSDT", "")


class TestMarketAnalystAgentInit(unittest.TestCase):
    def test_valid_init(self):
        client = _FakeClient()
        agent = MarketAnalystAgent(client=client, prompt_version="v2", max_retries=3)
        self.assertEqual(agent.client, client)
        self.assertEqual(agent.prompt_version, "v2")
        self.assertEqual(agent.max_retries, 3)

    def test_defaults(self):
        client = _FakeClient()
        agent = MarketAnalystAgent(client=client)
        self.assertEqual(agent.prompt_version, "v2")
        self.assertEqual(agent.max_retries, 2)

    def test_client_without_generate_json(self):
        with self.assertRaises(SchemaValidationError):
            MarketAnalystAgent(client=object())

    def test_invalid_max_retries(self):
        client = _FakeClient()
        with self.assertRaises(SchemaValidationError):
            MarketAnalystAgent(client=client, max_retries=-1)
        with self.assertRaises(SchemaValidationError):
            MarketAnalystAgent(client=client, max_retries=True)


class TestMarketAnalystAgentAnalyze(unittest.TestCase):
    def setUp(self):
        self.df = _make_ohlcv_df(rows=120)
        self.now = pd.Timestamp("2023-01-06T12:00:00")

    def test_valid_flow_first_attempt(self):
        client = _FakeClient()
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, symbol="BTCUSDT", timeframe="1h", now=self.now)

        self.assertEqual(client._call_count, 1)
        self.assertEqual(result["meta"]["attempts"], 1)
        self.assertFalse(result["meta"]["used_fallback"])
        self.assertTrue(result["llm_agrees_with_rules"])
        json.dumps(result)  # JSON-serializable

    def test_attempts_one_failure_then_success(self):
        responses = ["invalid json", json.dumps(_make_valid_llm_output())]
        client = _FakeClient(responses=responses)
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertEqual(client._call_count, 2)
        self.assertEqual(result["meta"]["attempts"], 2)
        self.assertFalse(result["meta"]["used_fallback"])

    def test_always_invalid_falls_back(self):
        client = _FakeClient(responses=["bad", "also bad", "worse"], should_fail=False)
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertEqual(client._call_count, 3)  # max_retries + 1
        self.assertEqual(result["meta"]["attempts"], 3)
        self.assertTrue(result["meta"]["used_fallback"])
        self.assertFalse(result["llm_agrees_with_rules"])
        self.assertEqual(result["llm_output"]["trend"], "unknown")
        self.assertEqual(result["llm_output"]["uncertainty"], "high")

    def test_client_raises_ollama_error_then_fallback(self):
        client = _FakeClient(should_fail=True, fail_count=3)
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertEqual(client._call_count, 3)
        self.assertTrue(result["meta"]["used_fallback"])
        self.assertFalse(result["llm_agrees_with_rules"])

    def test_llm_contradicts_rules_uncertainty_high(self):
        # LLM says bullish but rules say bearish
        llm_output = dict(_make_valid_llm_output())
        llm_output["trend"] = "bullish"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        # Make indicators bearish: decreasing prices
        df = _make_ohlcv_df(rows=120, close_start=46000.0)
        for i in range(len(df)):
            df.at[i, "close"] = 46000.0 - i  # steadily decreasing
            df.at[i, "open"] = 46000.0 - i
            df.at[i, "high"] = 46005.0 - i
            df.at[i, "low"] = 45995.0 - i

        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(df, now=self.now)

        self.assertFalse(result["llm_agrees_with_rules"])
        self.assertEqual(result["llm_output"]["uncertainty"], "high")

    def test_llm_sideways_vs_bullish_rule_uncertainty_medium(self):
        # LLM says sideways but rules say bullish; volume matches rule (normal)
        llm_output = dict(_make_valid_llm_output())
        llm_output["trend"] = "sideways"
        llm_output["volume_signal"] = "normal"
        llm_output["uncertainty"] = "low"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertFalse(result["llm_agrees_with_rules"])
        self.assertTrue(result["meta"]["volume_agrees"])
        self.assertEqual(result["llm_output"]["uncertainty"], "medium")

    def test_volume_mismatch_raises_uncertainty_to_medium(self):
        # LLM volume_signal doesn't match rule -> at least medium
        llm_output = dict(_make_valid_llm_output())
        llm_output["uncertainty"] = "low"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        # volume_change_pct=3.0 -> rule says "normal", LLM says "increasing"
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertFalse(result["meta"]["volume_agrees"])
        self.assertEqual(result["llm_output"]["uncertainty"], "medium")

    def test_two_mismatches_force_high(self):
        # trend mismatch + volume mismatch -> high
        llm_output = dict(_make_valid_llm_output())
        llm_output["trend"] = "sideways"  # mismatch with rule (bullish)
        llm_output["volume_signal"] = "decreasing"  # mismatch with rule (normal)
        llm_output["uncertainty"] = "low"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertFalse(result["meta"]["volume_agrees"])
        self.assertFalse(result["llm_agrees_with_rules"])
        self.assertEqual(result["llm_output"]["uncertainty"], "high")

    def test_three_mismatches_force_high(self):
        # trend + volume + momentum mismatch -> high
        llm_output = dict(_make_valid_llm_output())
        llm_output["trend"] = "sideways"
        llm_output["volume_signal"] = "decreasing"
        llm_output["momentum"] = "weak"
        llm_output["uncertainty"] = "low"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertFalse(result["meta"]["volume_agrees"])
        self.assertFalse(result["meta"]["momentum_agrees"])
        self.assertFalse(result["llm_agrees_with_rules"])
        self.assertEqual(result["llm_output"]["uncertainty"], "high")

    def test_uncertainty_never_lowered(self):
        # LLM says uncertainty "high" and matches all rules -> stays "high"
        llm_output = dict(_make_valid_llm_output())
        llm_output["volume_signal"] = "normal"
        llm_output["uncertainty"] = "high"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertTrue(result["meta"]["volume_agrees"])
        self.assertTrue(result["meta"]["momentum_agrees"])
        self.assertTrue(result["llm_agrees_with_rules"])
        self.assertEqual(result["llm_output"]["uncertainty"], "high")

    def test_fallback_volume_momentum_disagree(self):
        # Fallback: volume_agrees=False, momentum_agrees=False, uncertainty="high"
        client = _FakeClient(responses=["bad", "also bad", "worse"], should_fail=False)
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertTrue(result["meta"]["used_fallback"])
        self.assertFalse(result["meta"]["volume_agrees"])
        self.assertFalse(result["meta"]["momentum_agrees"])
        self.assertFalse(result["llm_agrees_with_rules"])
        self.assertEqual(result["llm_output"]["uncertainty"], "high")

    def test_system_prompt_says_no_uncertainty_in_summary(self):
        ind = _make_indicators()
        system, _ = build_prompt("BTCUSDT", "1h", ind, "bullish")
        self.assertIn("uncertainty", system.lower())
        self.assertIn("summary", system.lower())

    def test_summary_note_appended_on_volume_mismatch(self):
        # LLM volume_signal doesn't match rule -> note appended
        llm_output = dict(_make_valid_llm_output())
        llm_output["uncertainty"] = "low"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        # volume_change_pct=3.0 -> rule says "normal", LLM says "increasing"
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertFalse(result["meta"]["volume_agrees"])
        self.assertIn("Note:", result["llm_output"]["summary"])
        self.assertIn("volume", result["llm_output"]["summary"])

    def test_summary_note_appended_on_fallback(self):
        client = _FakeClient(responses=["bad", "also bad", "worse"], should_fail=False)
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertTrue(result["meta"]["used_fallback"])
        self.assertIn("Note: fallback used; no LLM analysis.", result["llm_output"]["summary"])

    def test_summary_note_truncates_llm_part_not_note(self):
        # LLM summary is 600 chars; note must still fit intact
        long_summary = "x" * 600
        llm_output = dict(_make_valid_llm_output())
        llm_output["summary"] = long_summary
        client = _FakeClient(responses=[json.dumps(llm_output)])

        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        summary = result["llm_output"]["summary"]
        self.assertLessEqual(len(summary), 600)
        self.assertIn("Note:", summary)
        # The note must be intact at the end
        self.assertTrue(summary.endswith("volume differs from rule-based check."))

    def test_meta_contains_expected_keys(self):
        llm_output = dict(_make_valid_llm_output())
        llm_output["close"] = 99999.0
        llm_output["sma_50"] = 88888.0
        llm_output["extra"] = "dropped"
        client = _FakeClient(responses=[json.dumps(llm_output)])

        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertNotIn("close", result["llm_output"])
        self.assertNotIn("sma_50", result["llm_output"])
        self.assertNotIn("extra", result["llm_output"])
        self.assertEqual(result["llm_output"]["trend"], "bullish")

    def test_indicator_input_error_propagates(self):
        client = _FakeClient()
        agent = MarketAnalystAgent(client=client, max_retries=2)
        bad_df = _make_ohlcv_df(rows=50)  # too few

        with self.assertRaises(IndicatorInputError):
            agent.analyze(bad_df, now=self.now)

    def test_prompt_contains_numbers_not_dataframe(self):
        client = _FakeClient()
        agent = MarketAnalystAgent(client=client, max_retries=2)
        agent.analyze(self.df, now=self.now)

        prompt_text = client.calls[0][0]
        system_text = client.calls[0][1]

        self.assertIn("46190.0", prompt_text)  # close price
        self.assertIn("predict", system_text.lower())
        self.assertNotIn("open_time", prompt_text)
        self.assertNotIn("DataFrame", prompt_text + system_text)

    def test_output_json_serializable(self):
        client = _FakeClient()
        agent = MarketAnalystAgent(client=client, max_retries=2)
        result = agent.analyze(self.df, now=self.now)
        json.dumps(result)

    def test_meta_contains_expected_keys(self):
        client = _FakeClient(model="test-model", temperature=0.5)
        agent = MarketAnalystAgent(client=client, prompt_version="v2", max_retries=2)
        result = agent.analyze(self.df, now=self.now)

        self.assertEqual(result["meta"]["model"], "test-model")
        self.assertEqual(result["meta"]["prompt_version"], "v2")
        self.assertEqual(result["meta"]["temperature"], 0.5)
        self.assertEqual(result["meta"]["attempts"], 1)
        self.assertFalse(result["meta"]["used_fallback"])
        self.assertIn("rule_volume_signal", result["meta"])
        self.assertIn("rule_momentum", result["meta"])
        self.assertIn("volume_agrees", result["meta"])
        self.assertIn("momentum_agrees", result["meta"])
        self.assertIn("seed", result["meta"])

    def test_df_not_mutated(self):
        client = _FakeClient()
        agent = MarketAnalystAgent(client=client, max_retries=2)
        df_copy = copy.deepcopy(self.df)
        agent.analyze(self.df, now=self.now)
        pd.testing.assert_frame_equal(self.df, df_copy)


class TestLastClosedCandleOpenTimeAgreesWithComputeIndicators(unittest.TestCase):
    def test_both_agree_on_exclusion(self):
        df = _make_ohlcv_df(rows=121)
        now = pd.Timestamp("2023-01-06T00:30:00")  # inside last candle hour

        t1 = last_closed_candle_open_time(df, interval="1h", now=now)
        t2 = last_closed_candle_open_time(df, interval="1h", now=now)
        self.assertEqual(t1, t2)

        # compute_indicators should also exclude the same candle
        indicators = compute_indicators(df, interval="1h", now=now)
        last_closed_close = indicators["close"]
        expected_close = float(df["close"].iloc[-2])  # second to last
        self.assertEqual(last_closed_close, expected_close)


if __name__ == "__main__":
    unittest.main()
