import pandas as pd

REQUIRED_COLUMNS = ["open_time", "open", "high", "low", "close", "volume"]

PRICE_COLUMNS = ["open", "high", "low", "close"]
VOLUME_COLUMNS = ["volume"]


class MarketDataProcessorError(Exception):
    """Base error for market data processing failures."""
    pass


class MarketDataValidationError(MarketDataProcessorError):
    """Raised when market data fails quality validation."""
    pass


class MarketDataProcessor:
    """Processes and validates raw OHLCV market data into a clean Pandas DataFrame."""

    def process(self, raw_data):
        """Convert raw collector data into a validated DataFrame.

        Args:
            raw_data: List of dicts as returned by BinanceKlinesCollector.fetch().

        Returns:
            A validated pandas DataFrame with typed columns.

        Raises:
            MarketDataProcessorError: If input is not a list.
            MarketDataValidationError: If data fails any quality rule.
        """
        if not isinstance(raw_data, list):
            raise MarketDataProcessorError(
                f"raw_data must be a list of dicts, got {type(raw_data).__name__}"
            )
        if len(raw_data) == 0:
            raise MarketDataValidationError(
                "raw_data is empty; no candles to process"
            )

        df = pd.DataFrame(raw_data)

        self._validate_required_columns(df)
        self._convert_types(df)
        self._validate_no_missing_values(df)
        self._validate_positive_prices(df)
        self._validate_non_negative_volume(df)
        self._validate_ohlc_relationships(df)
        self._validate_no_duplicate_timestamps(df)
        self._validate_chronological_order(df)

        return df

    def _validate_required_columns(self, df):
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise MarketDataValidationError(
                f"missing required columns: {missing}"
            )

    def _convert_types(self, df):
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", errors="coerce")
        for col in PRICE_COLUMNS + VOLUME_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    def _validate_no_missing_values(self, df):
        for col in REQUIRED_COLUMNS:
            null_count = int(df[col].isna().sum())
            if null_count > 0:
                raise MarketDataValidationError(
                    f"column '{col}' has {null_count} missing value(s)"
                )

    def _validate_positive_prices(self, df):
        for col in PRICE_COLUMNS:
            invalid_count = int((df[col] <= 0).sum())
            if invalid_count > 0:
                raise MarketDataValidationError(
                    f"column '{col}' has {invalid_count} non-positive value(s); "
                    "open, high, low, and close must be positive"
                )

    def _validate_non_negative_volume(self, df):
        invalid_count = int((df["volume"] < 0).sum())
        if invalid_count > 0:
            raise MarketDataValidationError(
                f"column 'volume' has {invalid_count} negative value(s); "
                "volume must not be negative"
            )

    def _validate_ohlc_relationships(self, df):
        invalid = int((df["high"] < df["low"]).sum())
        if invalid > 0:
            raise MarketDataValidationError(
                f"{invalid} row(s) have high < low; high must be >= low"
            )

        invalid = int((df["high"] < df["open"]).sum())
        if invalid > 0:
            raise MarketDataValidationError(
                f"{invalid} row(s) have high < open; high must be >= open"
            )

        invalid = int((df["high"] < df["close"]).sum())
        if invalid > 0:
            raise MarketDataValidationError(
                f"{invalid} row(s) have high < close; high must be >= close"
            )

        invalid = int((df["low"] > df["open"]).sum())
        if invalid > 0:
            raise MarketDataValidationError(
                f"{invalid} row(s) have low > open; low must be <= open"
            )

        invalid = int((df["low"] > df["close"]).sum())
        if invalid > 0:
            raise MarketDataValidationError(
                f"{invalid} row(s) have low > close; low must be <= close"
            )

    def _validate_no_duplicate_timestamps(self, df):
        duplicates = int(df["open_time"].duplicated().sum())
        if duplicates > 0:
            raise MarketDataValidationError(
                f"{duplicates} duplicate candle timestamp(s) found"
            )

    def _validate_chronological_order(self, df):
        if not df["open_time"].is_monotonic_increasing:
            raise MarketDataValidationError(
                "candle timestamps are not in chronological order"
            )
