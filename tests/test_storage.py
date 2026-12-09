import os
import unittest
import tempfile
import shutil
from unittest.mock import patch

import pandas as pd

from src.data_agent.storage import (
    MarketDataStorage,
    MarketDataStorageError,
    MarketDataStorageInputError,
    MarketDataStorageFileError,
)


def _make_df(rows=3, start="2023-01-01", symbol="BTCUSDT", interval="1h"):
    """Create a synthetic validated-style DataFrame."""
    times = pd.date_range(start, periods=rows, freq="1h")
    data = {
        "open_time": times,
        "open": [45000.0 + i * 10 for i in range(rows)],
        "high": [46000.0 + i * 10 for i in range(rows)],
        "low": [44000.0 + i * 10 for i in range(rows)],
        "close": [45500.0 + i * 10 for i in range(rows)],
        "volume": [100.5 + i for i in range(rows)],
    }
    return pd.DataFrame(data)


class TestMarketDataStorageInit(unittest.TestCase):
    def test_default_base_dir(self):
        storage = MarketDataStorage(symbol="BTCUSDT", interval="1h")
        self.assertEqual(storage.symbol, "BTCUSDT")
        self.assertEqual(storage.interval, "1h")
        expected_suffix = os.path.join("data", "market_data", "BTCUSDT_1h.csv")
        self.assertTrue(storage.file_path.endswith(expected_suffix))

    def test_symbol_normalized_uppercase(self):
        storage = MarketDataStorage(symbol="btcusdt", interval="1h")
        self.assertEqual(storage.symbol, "BTCUSDT")

    def test_custom_base_dir(self):
        storage = MarketDataStorage(symbol="ETHUSDT", interval="15m", base_dir="/tmp/custom")
        self.assertTrue(storage.file_path.startswith("/tmp/custom"))
        self.assertTrue(storage.file_path.endswith("ETHUSDT_15m.csv"))

    def test_invalid_symbol_empty(self):
        with self.assertRaises(MarketDataStorageInputError):
            MarketDataStorage(symbol="", interval="1h")

    def test_invalid_symbol_whitespace(self):
        with self.assertRaises(MarketDataStorageInputError):
            MarketDataStorage(symbol="   ", interval="1h")

    def test_invalid_interval_empty(self):
        with self.assertRaises(MarketDataStorageInputError):
            MarketDataStorage(symbol="BTCUSDT", interval="")

    def test_invalid_symbol_non_string(self):
        with self.assertRaises(MarketDataStorageInputError):
            MarketDataStorage(symbol=123, interval="1h")

    def test_exception_hierarchy(self):
        self.assertTrue(issubclass(MarketDataStorageInputError, MarketDataStorageError))
        self.assertTrue(issubclass(MarketDataStorageFileError, MarketDataStorageError))


class TestMarketDataStorageSave(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _storage(self, symbol="BTCUSDT", interval="1h"):
        return MarketDataStorage(symbol=symbol, interval=interval, base_dir=self.temp_dir)

    def test_save_new_dataframe(self):
        storage = self._storage()
        df = _make_df(3)
        total = storage.save(df)

        self.assertEqual(total, 3)
        self.assertTrue(os.path.exists(storage.file_path))

    def test_save_first_time_returns_row_count(self):
        storage = self._storage()
        df = _make_df(5)
        total = storage.save(df)

        self.assertEqual(total, 5)
        self.assertTrue(os.path.exists(storage.file_path))

    def test_save_creates_missing_directories(self):
        nested_dir = os.path.join(self.temp_dir, "deep", "nested", "dir")
        storage = MarketDataStorage(symbol="BTCUSDT", interval="1h", base_dir=nested_dir)
        df = _make_df(2)
        storage.save(df)
        self.assertTrue(os.path.exists(storage.file_path))
        self.assertTrue(os.path.isdir(nested_dir))

    def test_save_invalid_input_type(self):
        storage = self._storage()
        with self.assertRaises(MarketDataStorageInputError):
            storage.save("not a dataframe")

    def test_save_none_input(self):
        storage = self._storage()
        with self.assertRaises(MarketDataStorageInputError):
            storage.save(None)

    def test_save_empty_dataframe(self):
        storage = self._storage()
        with self.assertRaises(MarketDataStorageInputError):
            storage.save(pd.DataFrame())

    def test_save_missing_required_columns(self):
        storage = self._storage()
        df = pd.DataFrame({"open_time": pd.date_range("2023-01-01", periods=2, freq="1h")})
        with self.assertRaises(MarketDataStorageInputError) as ctx:
            storage.save(df)
        self.assertIn("open", str(ctx.exception))

    def test_load_after_save(self):
        storage = self._storage()
        df = _make_df(3)
        storage.save(df)

        loaded = storage.load()
        self.assertEqual(len(loaded), 3)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(loaded["open_time"]))

    def test_save_updates_existing_csv(self):
        storage = self._storage()
        df1 = _make_df(3, start="2023-01-01")
        storage.save(df1)

        df2 = _make_df(2, start="2023-01-03")
        storage.save(df2)

        loaded = storage.load()
        self.assertEqual(len(loaded), 5)
        self.assertEqual(loaded["open_time"].iloc[0], pd.Timestamp("2023-01-01 00:00:00"))
        self.assertEqual(loaded["open_time"].iloc[-1], pd.Timestamp("2023-01-03 01:00:00"))

    def test_save_identical_twice_no_duplicates(self):
        storage = self._storage()
        df = _make_df(3)
        first_count = storage.save(df)
        second_count = storage.save(df.copy())
        self.assertEqual(second_count, first_count)
        loaded = storage.load()
        self.assertEqual(len(loaded), first_count)
        self.assertEqual(loaded["open_time"].nunique(), len(loaded))

    def test_duplicate_timestamps_keep_newest(self):
        storage = self._storage()
        df1 = _make_df(3, start="2023-01-01")
        storage.save(df1)

        # Overlapping first timestamp with new data
        df2 = _make_df(2, start="2023-01-01")
        df2.at[0, "open"] = 99999.0
        storage.save(df2)

        loaded = storage.load()
        self.assertEqual(len(loaded), 3)
        # The overlapping timestamp (2023-01-01 00:00) should have the new value
        first_row = loaded[loaded["open_time"] == pd.Timestamp("2023-01-01 00:00:00")]
        self.assertEqual(first_row["open"].iloc[0], 99999.0)

    def test_historical_records_preserved(self):
        storage = self._storage()
        df_old = _make_df(3, start="2023-01-01")
        storage.save(df_old)

        df_new = _make_df(2, start="2023-01-10")
        storage.save(df_new)

        loaded = storage.load()
        self.assertEqual(len(loaded), 5)
        # Old records should still be there
        old_times = loaded[loaded["open_time"] < pd.Timestamp("2023-01-05")]
        self.assertEqual(len(old_times), 3)

    def test_chronological_ordering(self):
        storage = self._storage()
        # Save out-of-order data
        df = pd.DataFrame({
            "open_time": pd.to_datetime(["2023-01-03", "2023-01-01", "2023-01-02"]),
            "open": [45030.0, 45000.0, 45010.0],
            "high": [46030.0, 46000.0, 46010.0],
            "low": [44030.0, 44000.0, 44010.0],
            "close": [45530.0, 45500.0, 45510.0],
            "volume": [103.0, 100.0, 101.0],
        })
        storage.save(df)

        loaded = storage.load()
        times = loaded["open_time"].tolist()
        self.assertEqual(times, sorted(times))

    def test_file_exists(self):
        storage = self._storage()
        self.assertFalse(storage.file_exists())
        storage.save(_make_df(1))
        self.assertTrue(storage.file_exists())


class TestMarketDataStorageLoad(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_missing_file(self):
        storage = MarketDataStorage(symbol="BTCUSDT", interval="1h", base_dir=self.temp_dir)
        with self.assertRaises(MarketDataStorageFileError):
            storage.load()

    def test_load_malformed_csv(self):
        storage = MarketDataStorage(symbol="BTCUSDT", interval="1h", base_dir=self.temp_dir)
        with open(storage.file_path, "w") as f:
            f.write('"unbalanced,quote\n1,2,3')

        with self.assertRaises(MarketDataStorageFileError):
            storage.load()

    def test_load_preserves_columns(self):
        storage = MarketDataStorage(symbol="BTCUSDT", interval="1h", base_dir=self.temp_dir)
        df = _make_df(3)
        storage.save(df)

        loaded = storage.load()
        self.assertIn("open_time", loaded.columns)
        self.assertIn("open", loaded.columns)
        self.assertIn("high", loaded.columns)
        self.assertIn("low", loaded.columns)
        self.assertIn("close", loaded.columns)
        self.assertIn("volume", loaded.columns)

    def test_load_missing_required_columns(self):
        storage = MarketDataStorage(symbol="BTCUSDT", interval="1h", base_dir=self.temp_dir)
        with open(storage.file_path, "w") as f:
            f.write("open_time,open,high\n")
            f.write("2023-01-01,45000,46000\n")

        with self.assertRaises(MarketDataStorageFileError) as ctx:
            storage.load()

        self.assertIn("missing required columns", str(ctx.exception))

    def test_load_zero_byte_csv(self):
        storage = MarketDataStorage(symbol="BTCUSDT", interval="1h", base_dir=self.temp_dir)
        with open(storage.file_path, "w") as f:
            pass  # 0-byte file

        with self.assertRaises(MarketDataStorageFileError):
            storage.load()


class TestMarketDataStorageCorruptionHandling(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _storage(self, symbol="BTCUSDT", interval="1h"):
        return MarketDataStorage(symbol=symbol, interval=interval, base_dir=self.temp_dir)

    def test_corrupted_existing_csv_raises_on_load(self):
        storage = self._storage()
        with open(storage.file_path, "w") as f:
            f.write('"unbalanced,quote\n1,2,3')

        with self.assertRaises(MarketDataStorageFileError):
            storage.load()

    def test_corrupted_existing_csv_raises_on_save(self):
        storage = self._storage()
        # Write a valid CSV first
        storage.save(_make_df(3))
        # Corrupt it
        with open(storage.file_path, "w") as f:
            f.write('"unbalanced,quote\n1,2,3')

        # Saving new data should fail because loading the corrupted file fails
        with self.assertRaises(MarketDataStorageFileError):
            storage.save(_make_df(2))

        # Original corrupted file should still exist (not overwritten)
        self.assertTrue(os.path.exists(storage.file_path))

    def test_save_preserves_original_on_temp_write_failure(self):
        storage = self._storage()
        original_df = _make_df(3, start="2023-01-01")
        storage.save(original_df)

        # Read original file content to verify it's preserved
        with open(storage.file_path, "r") as f:
            original_content = f.read()

        # Force os.replace to fail to simulate a failed atomic swap
        with patch("os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(MarketDataStorageFileError):
                storage.save(_make_df(2, start="2023-01-10"))

        # Original file should be unchanged
        with open(storage.file_path, "r") as f:
            after_content = f.read()
        self.assertEqual(original_content, after_content)

    def test_temp_file_cleaned_up_after_failure(self):
        storage = self._storage()
        storage.save(_make_df(3))

        # Force to_csv to fail after temp file is created
        original_to_csv = pd.DataFrame.to_csv
        def failing_to_csv(self, *args, **kwargs):
            raise OSError("disk full")

        with patch.object(pd.DataFrame, "to_csv", failing_to_csv):
            with self.assertRaises(MarketDataStorageFileError):
                storage.save(_make_df(2, start="2023-01-10"))

        # No temp files should remain after failure
        temp_files_after = [f for f in os.listdir(self.temp_dir) if f.startswith(".tmp_")]
        self.assertEqual(len(temp_files_after), 0)

    def test_load_raises_on_nonexistent_file(self):
        storage = self._storage()
        with self.assertRaises(MarketDataStorageFileError):
            storage.load()


if __name__ == "__main__":
    unittest.main()

