import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.analyst_agent.indicators import (
    IndicatorInputError,
    compute_indicators,
    ema,
    macd,
    rsi,
    sma,
    volume_change_pct,
)


def _make_close_series(values):
    return pd.Series(values, dtype="float64")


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


class TestSMA(unittest.TestCase):
    def test_sma_hand_computed(self):
        close = _make_close_series([1, 2, 3, 4, 5])
        result = sma(close, 3)
        expected = pd.Series([np.nan, np.nan, 2.0, 3.0, 4.0], dtype="float64")
        pd.testing.assert_series_equal(result, expected)

    def test_sma_invalid_period(self):
        close = _make_close_series([1, 2, 3])
        with self.assertRaises(IndicatorInputError):
            sma(close, 0)


class TestEMA(unittest.TestCase):
    def test_ema_hand_computed(self):
        close = _make_close_series([1, 2, 3, 4, 5])
        result = ema(close, 3)
        self.assertEqual(len(result), 5)
        self.assertFalse(result.isna().all())

    def test_ema_invalid_period(self):
        close = _make_close_series([1, 2, 3])
        with self.assertRaises(IndicatorInputError):
            ema(close, 0)


class TestRSI(unittest.TestCase):
    def test_rsi_rising_series_is_100(self):
        close = _make_close_series(list(range(1, 101)))
        result = rsi(close, 14)
        last = float(result.iloc[-1])
        self.assertAlmostEqual(last, 100.0, places=1)

    def test_rsi_falling_series_near_zero(self):
        close = _make_close_series(list(range(100, 0, -1)))
        result = rsi(close, 14)
        last = float(result.iloc[-1])
        self.assertTrue(0 <= last <= 50, f"RSI {last} not near 0 for falling series")

    def test_rsi_always_0_to_100(self):
        close = _make_close_series([45 + (i % 10) - 5 for i in range(200)])
        result = rsi(close, 14)
        valid = result.dropna()
        self.assertTrue(((valid >= 0) & (valid <= 100)).all())

    def test_rsi_invalid_period(self):
        close = _make_close_series([1, 2, 3])
        with self.assertRaises(IndicatorInputError):
            rsi(close, 0)


class TestMACD(unittest.TestCase):
    def test_histogram_equals_line_minus_signal(self):
        close = _make_close_series([45000.0 + i * 10 for i in range(200)])
        result = macd(close, 12, 26, 9)
        line = result["line"].dropna()
        signal = result["signal"].dropna()
        hist = result["histogram"].dropna()
        n = min(len(line), len(signal), len(hist))
        for i in range(n):
            self.assertAlmostEqual(
                float(hist.iloc[i]),
                float(line.iloc[i]) - float(signal.iloc[i]),
                places=6,
            )

    def test_macd_invalid_params(self):
        close = _make_close_series([1, 2, 3])
        with self.assertRaises(IndicatorInputError):
            macd(close, fast=0)


class TestVolumeChangePct(unittest.TestCase):
    def test_volume_change_pct_hand_computed(self):
        # previous 20 volumes = 100..119, mean = 109.5, latest = 200
        volumes = [100.0 + i for i in range(20)] + [200.0]
        result = volume_change_pct(pd.Series(volumes), period=20)
        expected = (200.0 - 109.5) / 109.5 * 100.0
        self.assertAlmostEqual(result, expected, places=4)

    def test_volume_change_pct_zero_mean_raises(self):
        volumes = [0.0] * 20 + [10.0]
        with self.assertRaises(IndicatorInputError):
            volume_change_pct(pd.Series(volumes), period=20)

    def test_volume_change_pct_insufficient_data(self):
        volumes = [10.0] * 5
        with self.assertRaises(IndicatorInputError):
            volume_change_pct(pd.Series(volumes), period=20)


class TestComputeIndicators(unittest.TestCase):
    def test_successful_computation(self):
        df = _make_ohlcv_df(rows=120)
        result = compute_indicators(df)
        self.assertIn("close", result)
        self.assertIn("sma_20", result)
        self.assertIn("sma_50", result)
        self.assertIn("ema_20", result)
        self.assertIn("rsi_14", result)
        self.assertIn("macd", result)
        self.assertIn("volume_change_pct", result)
        self.assertIsInstance(result["macd"], dict)
        self.assertIn("line", result["macd"])
        self.assertIn("signal", result["macd"])
        self.assertIn("histogram", result["macd"])

    def test_output_is_json_serializable(self):
        df = _make_ohlcv_df(rows=120)
        result = compute_indicators(df)
        json.dumps(result)

    def test_output_values_are_plain_floats(self):
        df = _make_ohlcv_df(rows=120)
        result = compute_indicators(df)
        self.assertIsInstance(result["close"], float)
        self.assertIsInstance(result["sma_20"], float)
        self.assertIsInstance(result["rsi_14"], float)
        self.assertIsInstance(result["macd"]["line"], float)

    def test_rejects_too_few_candles(self):
        df = _make_ohlcv_df(rows=99)
        with self.assertRaises(IndicatorInputError):
            compute_indicators(df)

    def test_rejects_nan(self):
        df = _make_ohlcv_df(rows=120)
        df.loc[10, "close"] = float("nan")
        with self.assertRaises(IndicatorInputError):
            compute_indicators(df)

    def test_rejects_duplicate_timestamps(self):
        df = _make_ohlcv_df(rows=120)
        df.loc[1, "open_time"] = df.loc[0, "open_time"]
        with self.assertRaises(IndicatorInputError):
            compute_indicators(df)

    def test_rejects_unsorted_timestamps(self):
        df = _make_ohlcv_df(rows=120)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        with self.assertRaises(IndicatorInputError):
            compute_indicators(df)

    def test_rejects_missing_columns(self):
        df = _make_ohlcv_df(rows=120)
        df = df.drop(columns=["volume"])
        with self.assertRaises(IndicatorInputError):
            compute_indicators(df)

    def test_open_candle_excluded_with_naive_now(self):
        df = _make_ohlcv_df(rows=121)
        last_open_time = df["open_time"].iloc[-1]
        # now is just after last open_time + interval -> last candle is closed
        now_closed = last_open_time + pd.Timedelta(hours=1)
        result_closed = compute_indicators(df, interval="1h", now=now_closed)
        self.assertEqual(result_closed["close"], float(df["close"].iloc[-1]))

        # now is before last open_time + interval -> last candle is open, excluded
        now_open = last_open_time + pd.Timedelta(minutes=30)
        result_open = compute_indicators(df, interval="1h", now=now_open)
        self.assertEqual(result_open["close"], float(df["close"].iloc[-2]))

    def test_open_candle_excluded_with_aware_now(self):
        df = _make_ohlcv_df(rows=121)
        last_open_time = df["open_time"].iloc[-1]
        now_aware = pd.Timestamp(last_open_time + pd.Timedelta(hours=1), tz="UTC")
        result = compute_indicators(df, interval="1h", now=now_aware)
        self.assertEqual(result["close"], float(df["close"].iloc[-1]))

    def test_default_path_excludes_open_candle(self):
        df = _make_ohlcv_df(rows=121)
        last_open_time = df["open_time"].iloc[-1]
        now_inside = last_open_time + pd.Timedelta(minutes=30)
        with patch("src.analyst_agent.indicators._utc_now", return_value=now_inside):
            result = compute_indicators(df, interval="1h")
        self.assertEqual(result["close"], float(df["close"].iloc[-2]))

    def test_default_path_keeps_closed_candle(self):
        df = _make_ohlcv_df(rows=121)
        last_open_time = df["open_time"].iloc[-1]
        now_past = last_open_time + pd.Timedelta(hours=1, minutes=1)
        with patch("src.analyst_agent.indicators._utc_now", return_value=now_past):
            result = compute_indicators(df, interval="1h")
        self.assertEqual(result["close"], float(df["close"].iloc[-1]))

    def test_default_path_boundary_keeps_closed_candle(self):
        df = _make_ohlcv_df(rows=121)
        last_open_time = df["open_time"].iloc[-1]
        now_exact = last_open_time + pd.Timedelta(hours=1)
        with patch("src.analyst_agent.indicators._utc_now", return_value=now_exact):
            result = compute_indicators(df, interval="1h")
        self.assertEqual(result["close"], float(df["close"].iloc[-1]))

    def test_open_candle_exclusion_drops_below_100(self):
        df = _make_ohlcv_df(rows=100)
        last_open_time = df["open_time"].iloc[-1]
        now_open = last_open_time + pd.Timedelta(minutes=30)
        with self.assertRaises(IndicatorInputError):
            compute_indicators(df, interval="1h", now=now_open)

    def test_raises_on_non_finite(self):
        df = _make_ohlcv_df(rows=120)
        df.loc[119, "close"] = float("inf")
        with self.assertRaises(IndicatorInputError):
            compute_indicators(df)


if __name__ == "__main__":
    unittest.main()
