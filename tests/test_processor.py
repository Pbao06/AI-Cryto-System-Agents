import unittest

from src.data_agent.processor import (
    MarketDataProcessor,
    MarketDataProcessorError,
    MarketDataValidationError,
)

BASE_KLINE = {
    "open_time": 1700000000000,
    "open": "45000.00",
    "high": "46000.00",
    "low": "44000.00",
    "close": "45500.00",
    "volume": "100.5",
    "close_time": 1700003600000,
    "quote_asset_volume": "4550000.00",
    "number_of_trades": 1500,
    "taker_buy_base_asset_volume": "50.25",
    "taker_buy_quote_asset_volume": "2275000.00",
    "ignore": "0",
}


def _make_klines(count=3, start_ms=1700000000000, step_ms=3600000):
    klines = []
    for i in range(count):
        kline = dict(BASE_KLINE)
        kline["open_time"] = start_ms + i * step_ms
        kline["close_time"] = kline["open_time"] + step_ms - 1
        klines.append(kline)
    return klines


class TestMarketDataProcessorSuccess(unittest.TestCase):
    def test_successful_processing(self):
        processor = MarketDataProcessor()
        df = processor.process(_make_klines(3))

        self.assertEqual(len(df), 3)
        self.assertIsInstance(df.columns, pd_index_like())
        self.assertIn("open_time", df.columns)
        self.assertIn("open", df.columns)
        self.assertIn("high", df.columns)
        self.assertIn("low", df.columns)
        self.assertIn("close", df.columns)
        self.assertIn("volume", df.columns)

    def test_open_time_converted_to_datetime(self):
        processor = MarketDataProcessor()
        df = processor.process(_make_klines(1))

        import pandas as pd
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["open_time"]))
        self.assertEqual(df["open_time"].iloc[0], pd.Timestamp("2023-11-14 22:13:20"))

    def test_price_columns_are_numeric(self):
        processor = MarketDataProcessor()
        df = processor.process(_make_klines(2))

        import pandas as pd
        for col in ["open", "high", "low", "close", "volume"]:
            self.assertTrue(pd.api.types.is_numeric_dtype(df[col]), f"{col} is not numeric")

    def test_extra_columns_preserved(self):
        processor = MarketDataProcessor()
        df = processor.process(_make_klines(1))

        self.assertIn("close_time", df.columns)
        self.assertIn("number_of_trades", df.columns)

    def test_exception_hierarchy(self):
        self.assertTrue(issubclass(MarketDataValidationError, MarketDataProcessorError))


class TestMarketDataProcessorValidation(unittest.TestCase):
    def test_missing_required_column(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        for k in klines:
            del k["volume"]

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("volume", str(ctx.exception))

    def test_missing_value_in_required_column(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["open"] = None

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("open", str(ctx.exception))
        self.assertIn("missing", str(ctx.exception))

    def test_invalid_numeric_value(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["open"] = "not_a_number"

        with self.assertRaises(MarketDataValidationError):
            processor.process(klines)

    def test_negative_volume(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["volume"] = "-10.0"

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("volume", str(ctx.exception))
        self.assertIn("negative", str(ctx.exception))

    def test_zero_volume_is_valid(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["volume"] = "0.0"

        df = processor.process(klines)
        self.assertEqual(len(df), 1)

    def test_high_less_than_low(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["high"] = "40000.00"
        klines[0]["low"] = "44000.00"

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("high < low", str(ctx.exception))

    def test_high_less_than_open(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["high"] = "44000.00"
        klines[0]["open"] = "45000.00"

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("high < open", str(ctx.exception))

    def test_high_less_than_close(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["high"] = "45000.00"
        klines[0]["close"] = "46000.00"

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("high < close", str(ctx.exception))

    def test_low_greater_than_open(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["low"] = "46000.00"
        klines[0]["open"] = "45000.00"

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("low > open", str(ctx.exception))

    def test_low_greater_than_close(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["open"] = "46000.00"
        klines[0]["high"] = "46000.00"
        klines[0]["low"] = "45800.00"
        klines[0]["close"] = "45500.00"

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("low > close", str(ctx.exception))

    def test_non_positive_open(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["open"] = "0.0"

        with self.assertRaises(MarketDataValidationError):
            processor.process(klines)

    def test_non_positive_close(self):
        processor = MarketDataProcessor()
        klines = _make_klines(1)
        klines[0]["close"] = "-100.0"

        with self.assertRaises(MarketDataValidationError):
            processor.process(klines)

    def test_duplicate_timestamps(self):
        processor = MarketDataProcessor()
        klines = _make_klines(2)
        klines[1]["open_time"] = klines[0]["open_time"]

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("duplicate", str(ctx.exception))

    def test_unsorted_timestamps(self):
        processor = MarketDataProcessor()
        klines = _make_klines(3)
        klines[0], klines[1] = klines[1], klines[0]

        with self.assertRaises(MarketDataValidationError) as ctx:
            processor.process(klines)

        self.assertIn("chronological", str(ctx.exception))

    def test_empty_input(self):
        processor = MarketDataProcessor()

        with self.assertRaises(MarketDataValidationError):
            processor.process([])

    def test_non_list_input(self):
        processor = MarketDataProcessor()

        with self.assertRaises(MarketDataProcessorError):
            processor.process({"not": "a list"})


def pd_index_like():
    import pandas as pd
    return pd.Index


if __name__ == "__main__":
    unittest.main()
