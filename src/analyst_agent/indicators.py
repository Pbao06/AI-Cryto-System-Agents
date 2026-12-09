import math

import numpy as np
import pandas as pd


REQUIRED_OHLCV_COLUMNS = ["open_time", "open", "high", "low", "close", "volume"]


class IndicatorInputError(Exception):
    """Raised when indicator input data is invalid or insufficient."""


def _interval_ms(interval: str) -> int:
    """Return the interval duration in milliseconds."""
    unit = interval[-1]
    try:
        value = int(interval[:-1])
    except ValueError as exc:
        raise IndicatorInputError(f"invalid interval: {interval}") from exc
    multipliers = {
        "m": 60_000,
        "h": 3_600_000,
        "d": 86_400_000,
        "w": 604_800_000,
        "M": 2_592_000_000,
    }
    if unit not in multipliers or value <= 0:
        raise IndicatorInputError(f"invalid interval: {interval}")
    return value * multipliers[unit]


def _utc_now() -> pd.Timestamp:
    """Current UTC time as a tz-naive timestamp (monkeypatchable for tests)."""
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _to_utc_naive(now: pd.Timestamp | None) -> pd.Timestamp:
    """Normalize an injectable ``now`` to a tz-naive UTC timestamp."""
    if now is None:
        return _utc_now()
    ts = pd.Timestamp(now)
    if ts.tz is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    else:
        ts = ts.tz_localize(None)
    return ts


def sma(close: pd.Series, period: int) -> pd.Series:
    """Simple moving average of ``close`` over ``period`` candles."""
    if not isinstance(period, int) or period < 1:
        raise IndicatorInputError("period must be a positive integer")
    return close.rolling(window=period, min_periods=period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    """Exponential moving average using ``ewm(span=period, adjust=False)``."""
    if not isinstance(period, int) or period < 1:
        raise IndicatorInputError("period must be a positive integer")
    return close.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI with Wilder smoothing (``ewm(alpha=1/period, adjust=False)``).

    Returns 100 when average loss is zero (no division by zero).
    """
    if not isinstance(period, int) or period < 1:
        raise IndicatorInputError("period must be a positive integer")

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = (-delta).clip(lower=0)

    avg_gain = gains.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    result = result.fillna(100.0)
    return result


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD line, signal line, and histogram."""
    if not isinstance(fast, int) or fast < 1:
        raise IndicatorInputError("fast must be a positive integer")
    if not isinstance(slow, int) or slow < 1:
        raise IndicatorInputError("slow must be a positive integer")
    if not isinstance(signal, int) or signal < 1:
        raise IndicatorInputError("signal must be a positive integer")

    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    signal_line = line.ewm(span=signal, adjust=False).mean()
    histogram = line - signal_line
    return {"line": line, "signal": signal_line, "histogram": histogram}


def volume_change_pct(volume: pd.Series, period: int = 20) -> float:
    """Latest volume vs mean of the previous ``period`` candles, in percent.

    Raises IndicatorInputError if the reference mean is zero.
    """
    if not isinstance(period, int) or period < 1:
        raise IndicatorInputError("period must be a positive integer")
    if len(volume) < period + 1:
        raise IndicatorInputError(
            f"volume has {len(volume)} rows, need at least {period + 1}"
        )

    reference_mean = volume.iloc[-(period + 1) : -1].mean()
    if reference_mean == 0:
        raise IndicatorInputError("reference volume mean is zero")

    latest = volume.iloc[-1]
    return float((latest - reference_mean) / reference_mean * 100.0)


def _validate_input(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing:
        raise IndicatorInputError(f"missing required columns: {missing}")

    if len(df) == 0:
        raise IndicatorInputError("DataFrame is empty")

    ohlcv = df[REQUIRED_OHLCV_COLUMNS[1:]]
    if ohlcv.isna().any().any():
        raise IndicatorInputError("OHLCV contains NaN values")

    if df["open_time"].duplicated().any():
        raise IndicatorInputError("open_time contains duplicate values")

    if not df["open_time"].is_monotonic_increasing:
        raise IndicatorInputError("open_time is not in chronological order")


def _exclude_open_candle(work: pd.DataFrame, interval_ms: int, now_naive: pd.Timestamp) -> pd.DataFrame:
    """Exclude the last candle if it is still open.

    A candle is still open when ``open_time + interval > now``.
    Returns a new DataFrame (never mutates the input).
    """
    if len(work) == 0:
        return work
    last_open_time = pd.Timestamp(work["open_time"].iloc[-1])
    if last_open_time.tz is not None:
        last_open_time = last_open_time.tz_convert("UTC").tz_localize(None)
    if last_open_time + pd.Timedelta(milliseconds=interval_ms) > now_naive:
        return work.iloc[:-1]
    return work


def last_closed_candle_open_time(
    df: pd.DataFrame,
    interval: str = "1h",
    now: pd.Timestamp | None = None,
) -> pd.Timestamp:
    """Return the open_time of the last closed candle as a tz-naive UTC Timestamp.

    Applies the same open-candle exclusion rule as compute_indicators.
    Raises IndicatorInputError if fewer than 1 closed candle remains.
    """
    if not isinstance(df, pd.DataFrame):
        raise IndicatorInputError(
            f"df must be a pandas DataFrame, got {type(df).__name__}"
        )

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing:
        raise IndicatorInputError(f"missing required columns: {missing}")

    work = df[REQUIRED_OHLCV_COLUMNS].copy()
    _validate_input(work)

    interval_ms = _interval_ms(interval)
    now_naive = _to_utc_naive(now)

    work = _exclude_open_candle(work, interval_ms, now_naive)

    if len(work) == 0:
        raise IndicatorInputError("no closed candles remain")

    return pd.Timestamp(work["open_time"].iloc[-1]).tz_localize(None)


def compute_indicators(
    df: pd.DataFrame,
    interval: str = "1h",
    now: pd.Timestamp | None = None,
) -> dict:
    """Compute the latest indicator values from an OHLCV DataFrame.

    The last candle is excluded if it is still open
    (``open_time + interval > now``). Returns plain Python floats.
    """
    if not isinstance(df, pd.DataFrame):
        raise IndicatorInputError(
            f"df must be a pandas DataFrame, got {type(df).__name__}"
        )

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing:
        raise IndicatorInputError(f"missing required columns: {missing}")

    work = df[REQUIRED_OHLCV_COLUMNS].copy()
    _validate_input(work)

    interval_ms = _interval_ms(interval)
    now_naive = _to_utc_naive(now)

    work = _exclude_open_candle(work, interval_ms, now_naive)

    if len(work) < 100:
        raise IndicatorInputError(
            f"need at least 100 closed candles, got {len(work)}"
        )

    close = work["close"]
    volume = work["volume"]

    sma_20_series = sma(close, 20)
    sma_50_series = sma(close, 50)
    ema_20_series = ema(close, 20)
    rsi_14_series = rsi(close, 14)
    macd_result = macd(close, 12, 26, 9)

    result = {
        "close": float(close.iloc[-1]),
        "sma_20": float(sma_20_series.iloc[-1]),
        "sma_50": float(sma_50_series.iloc[-1]),
        "ema_20": float(ema_20_series.iloc[-1]),
        "rsi_14": float(rsi_14_series.iloc[-1]),
        "macd": {
            "line": float(macd_result["line"].iloc[-1]),
            "signal": float(macd_result["signal"].iloc[-1]),
            "histogram": float(macd_result["histogram"].iloc[-1]),
        },
        "volume_change_pct": volume_change_pct(volume, 20),
    }

    for key, value in result.items():
        if key == "macd":
            for sub_key, sub_value in value.items():
                if not math.isfinite(sub_value):
                    raise IndicatorInputError(
                        f"macd.{sub_key} is not finite: {sub_value}"
                    )
        elif not math.isfinite(value):
            raise IndicatorInputError(f"{key} is not finite: {value}")

    return result
