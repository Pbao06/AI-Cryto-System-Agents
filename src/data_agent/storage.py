import os
import tempfile
import pandas as pd

BASE_DIR = os.path.join("data", "market_data")
REQUIRED_COLUMNS = ["open_time", "open", "high", "low", "close", "volume"]


class MarketDataStorageError(Exception):
    """Base error for market data storage failures."""
    pass


class MarketDataStorageInputError(MarketDataStorageError):
    """Raised when storage input is invalid."""
    pass


class MarketDataStorageFileError(MarketDataStorageError):
    """Raised when a storage file operation fails."""
    pass


class MarketDataStorage:
    """Persists and loads validated OHLCV market data to/from CSV files."""

    def __init__(self, symbol, interval, base_dir=BASE_DIR):
        if not isinstance(symbol, str) or not symbol.strip():
            raise MarketDataStorageInputError("symbol must be a non-empty string")
        if not isinstance(interval, str) or not interval.strip():
            raise MarketDataStorageInputError("interval must be a non-empty string")
        if not isinstance(base_dir, str) or not base_dir.strip():
            raise MarketDataStorageInputError("base_dir must be a non-empty string")

        self.symbol = symbol.strip().upper()
        self.interval = interval.strip()
        self.base_dir = base_dir.strip()
        self.file_path = os.path.join(self.base_dir, f"{self.symbol}_{self.interval}.csv")

    def save(self, df):
        """Save a validated DataFrame to CSV with safe upsert behavior.

        If the file exists, existing records are loaded, combined with the
        incoming data, deduplicated on open_time (newest record wins), sorted
        chronologically, and written back. Historical records are preserved.

        The write is performed atomically: the combined data is first written
        to a temporary file in the same directory, then os.replace() swaps it
        into place. If any step fails, the original CSV is preserved and the
        temporary file is cleaned up.

        Args:
            df: A pandas DataFrame with validated market data.

        Raises:
            MarketDataStorageInputError: If df is invalid or missing columns.
            MarketDataStorageFileError: If the file cannot be read or written.
        """
        if not isinstance(df, pd.DataFrame):
            raise MarketDataStorageInputError(
                f"df must be a pandas DataFrame, got {type(df).__name__}"
            )
        if len(df) == 0:
            raise MarketDataStorageInputError(
                "df is empty; no candles to save"
            )

        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise MarketDataStorageInputError(
                f"missing required columns: {missing}"
            )

        df = df.copy()
        try:
            df["open_time"] = pd.to_datetime(df["open_time"])
        except (ValueError, TypeError) as exc:
            raise MarketDataStorageInputError(
                f"failed to convert open_time to datetime: {exc}"
            ) from exc

        os.makedirs(self.base_dir, exist_ok=True)

        existing = self._load_if_exists()
        if existing is not None and len(existing) > 0:
            combined = pd.concat([existing, df], ignore_index=True)
        else:
            combined = df.copy()

        combined = combined.drop_duplicates(subset=["open_time"], keep="last")
        combined = combined.sort_values("open_time").reset_index(drop=True)

        temp_path = None
        try:
            fd, temp_path = tempfile.mkstemp(
                dir=self.base_dir, prefix=".tmp_", suffix=".csv"
            )
            os.close(fd)
            combined.to_csv(temp_path, index=False)
            os.replace(temp_path, self.file_path)
            temp_path = None
        except OSError as exc:
            raise MarketDataStorageFileError(
                f"failed to write CSV to {self.file_path}: {exc}"
            ) from exc
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

        return len(combined)

    def load(self):
        """Load the stored CSV file into a pandas DataFrame.

        Returns:
            A pandas DataFrame with open_time converted to datetime.

        Raises:
            MarketDataStorageFileError: If the file does not exist or is malformed.
        """
        if not os.path.exists(self.file_path):
            raise MarketDataStorageFileError(
                f"no data file found at {self.file_path}"
            )

        try:
            df = pd.read_csv(self.file_path)
        except (OSError, pd.errors.ParserError, ValueError, pd.errors.EmptyDataError) as exc:
            raise MarketDataStorageFileError(
                f"failed to read CSV from {self.file_path}: {exc}"
            ) from exc

        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise MarketDataStorageFileError(
                f"CSV at {self.file_path} is missing required columns: {missing}"
            )

        if len(df) == 0:
            return df

        try:
            df["open_time"] = pd.to_datetime(df["open_time"])
        except (ValueError, TypeError) as exc:
            raise MarketDataStorageFileError(
                f"failed to parse open_time column in {self.file_path}: {exc}"
            ) from exc

        return df

    def _load_if_exists(self):
        """Load existing CSV if the file exists, otherwise return None.

        If the CSV exists but cannot be read or parsed, the error is
        propagated so a corrupted file is never silently treated as missing.
        """
        if not os.path.exists(self.file_path):
            return None
        return self.load()

    def file_exists(self):
        """Return True if the CSV file already exists."""
        return os.path.exists(self.file_path)
