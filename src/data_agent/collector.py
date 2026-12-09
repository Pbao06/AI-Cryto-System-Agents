import requests

BASE_URL = "https://api.binance.com/api/v3/klines"
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_INTERVAL = "1h"
DEFAULT_LIMIT = 500
REQUEST_TIMEOUT = 10

VALID_INTERVALS = {
    "1m", "3m", "5m", "15m", "30m",
    "1h", "2h", "4h", "6h", "8h", "12h",
    "1d", "3d", "1w", "1M",
}

KLINE_FIELDS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "ignore",
]

KLINE_FIELD_COUNT = len(KLINE_FIELDS)

#exceptions
class BinanceKlinesError(Exception):
    """Base error for Binance klines collection failures."""
    pass


class BinanceKlinesValidationError(BinanceKlinesError):
    """Raised when input parameters are invalid."""
    pass


class BinanceKlinesRequestError(BinanceKlinesError):
    """Raised when the Binance request fails."""
    pass


def _validate_symbol(symbol):
    if not isinstance(symbol, str) or not symbol.strip():
        raise BinanceKlinesValidationError("symbol must be a non-empty string")
    return symbol.strip().upper()


def _validate_interval(interval):
    if not isinstance(interval, str) or interval not in VALID_INTERVALS:
        raise BinanceKlinesValidationError(
            f"interval must be one of {sorted(VALID_INTERVALS)}"
        )
    return interval


def _validate_limit(limit):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 1000:
        raise BinanceKlinesValidationError("limit must be an integer between 1 and 1000")
    return limit


def _validate_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise BinanceKlinesValidationError("timeout must be a positive number")
    return timeout


def _validate_base_url(base_url):
    if not isinstance(base_url, str) or not base_url.strip():
        raise BinanceKlinesValidationError("base_url must be a non-empty string")
    return base_url.strip()


def _parse_klines(raw_klines):
    if not isinstance(raw_klines, list):
        raise BinanceKlinesRequestError(
            f"expected a list of klines from Binance, got {type(raw_klines).__name__}"
        )
    structured = []
    for index, kline in enumerate(raw_klines):
        if not isinstance(kline, list):
            raise BinanceKlinesRequestError(
                f"kline at index {index} must be a list, got {type(kline).__name__}"
            )
        if len(kline) != KLINE_FIELD_COUNT:
            raise BinanceKlinesRequestError(
                f"kline at index {index} has {len(kline)} fields, expected {KLINE_FIELD_COUNT}"
            )
        structured.append(dict(zip(KLINE_FIELDS, kline)))
    return structured


class BinanceKlinesCollector:
    """Retrieves historical candlestick (kline) data from Binance's public REST API."""

    def __init__(self, symbol=DEFAULT_SYMBOL, interval=DEFAULT_INTERVAL, limit=DEFAULT_LIMIT,
                 base_url=BASE_URL, timeout=REQUEST_TIMEOUT):
        self.symbol = _validate_symbol(symbol)
        self.interval = _validate_interval(interval)
        self.limit = _validate_limit(limit)
        self.base_url = _validate_base_url(base_url)
        self.timeout = _validate_timeout(timeout)

    def fetch(self):
        """Fetch klines from Binance and return structured Python data."""
        params = {
            "symbol": self.symbol,
            "interval": self.interval,
            "limit": self.limit,
        }
        try:
            response = requests.get(self.base_url, params=params, timeout=self.timeout)
        except requests.Timeout as exc:
            raise BinanceKlinesRequestError(f"request timed out after {self.timeout}s") from exc
        except requests.RequestException as exc:
            raise BinanceKlinesRequestError(f"request failed: {exc}") from exc

        if response.status_code != 200:
            raise BinanceKlinesRequestError(
                f"Binance API returned HTTP {response.status_code}: {response.text}"
            )

        try:
            raw_klines = response.json()
        except ValueError as exc:
            raise BinanceKlinesRequestError(f"failed to parse JSON response: {exc}") from exc

        return _parse_klines(raw_klines)
