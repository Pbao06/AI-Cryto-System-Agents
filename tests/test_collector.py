import unittest
from unittest.mock import MagicMock, patch

import requests

from src.data_agent.collector import (
    BinanceKlinesCollector,
    BinanceKlinesError,
    BinanceKlinesRequestError,
    BinanceKlinesValidationError,
)


class TestBinanceKlinesCollectorValidation(unittest.TestCase):
    def test_defaults(self):
        collector = BinanceKlinesCollector()
        self.assertEqual(collector.symbol, "BTCUSDT")
        self.assertEqual(collector.interval, "1h")
        self.assertEqual(collector.limit, 500)
        self.assertEqual(collector.timeout, 10)
        self.assertEqual(collector.base_url, "https://api.binance.com/api/v3/klines")

    def test_valid_limit_500(self):
        collector = BinanceKlinesCollector(limit=500)
        self.assertEqual(collector.limit, 500)

    def test_valid_custom_params(self):
        collector = BinanceKlinesCollector(
            symbol="ETHUSDT",
            interval="15m",
            limit=100,
            base_url="https://api.binance.com/api/v3/klines",
            timeout=30,
        )
        self.assertEqual(collector.symbol, "ETHUSDT")
        self.assertEqual(collector.interval, "15m")
        self.assertEqual(collector.limit, 100)
        self.assertEqual(collector.timeout, 30)

    def test_symbol_normalized_uppercase(self):
        collector = BinanceKlinesCollector(symbol="btcusdt")
        self.assertEqual(collector.symbol, "BTCUSDT")

    def test_symbol_stripped(self):
        collector = BinanceKlinesCollector(symbol="  btcusdt  ")
        self.assertEqual(collector.symbol, "BTCUSDT")

    def test_invalid_symbol_empty(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(symbol="")

    def test_invalid_symbol_whitespace_only(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(symbol="   ")

    def test_invalid_symbol_non_string(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(symbol=123)

    def test_invalid_symbol_none(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(symbol=None)

    def test_invalid_interval(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(interval="invalid")

    def test_invalid_limit_zero(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(limit=0)

    def test_invalid_limit_negative(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(limit=-5)

    def test_invalid_limit_too_large(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(limit=1001)

    def test_invalid_limit_bool(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(limit=True)

    def test_invalid_limit_float(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(limit=10.5)

    def test_invalid_limit_non_numeric(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(limit="10")

    def test_invalid_timeout_zero(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(timeout=0)

    def test_invalid_timeout_negative(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(timeout=-5)

    def test_invalid_timeout_bool(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(timeout=True)

    def test_invalid_timeout_non_number(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(timeout="10")

    def test_invalid_timeout_none(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(timeout=None)

    def test_invalid_base_url_empty(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(base_url="")

    def test_invalid_base_url_whitespace_only(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(base_url="   ")

    def test_invalid_base_url_non_string(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(base_url=123)

    def test_invalid_base_url_none(self):
        with self.assertRaises(BinanceKlinesValidationError):
            BinanceKlinesCollector(base_url=None)

    def test_exception_hierarchy(self):
        self.assertTrue(issubclass(BinanceKlinesValidationError, BinanceKlinesError))
        self.assertTrue(issubclass(BinanceKlinesRequestError, BinanceKlinesError))


class TestBinanceKlinesCollectorFetch(unittest.TestCase):
    def _mock_response(self, status_code=200, json_data=None, json_exc=None):
        mock_response = MagicMock()
        mock_response.status_code = status_code
        if json_exc is not None:
            mock_response.json.side_effect = json_exc
        else:
            mock_response.json.return_value = json_data
        return mock_response

    @patch("src.data_agent.collector.requests.get")
    def test_successful_fetch(self, mock_get):
        klines_data = [[
            1700000000000, "45000.00", "46000.00", "44000.00", "45500.00",
            "100.5", 1700003600000, "4550000.00", 1500, "50.25", "2275000.00", "0"
        ]]
        mock_get.return_value = self._mock_response(json_data=klines_data)

        collector = BinanceKlinesCollector(symbol="BTCUSDT", interval="1h", limit=1)
        result = collector.fetch()

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["open_time"], 1700000000000)
        self.assertEqual(result[0]["open"], "45000.00")
        self.assertEqual(result[0]["high"], "46000.00")
        self.assertEqual(result[0]["low"], "44000.00")
        self.assertEqual(result[0]["close"], "45500.00")
        self.assertEqual(result[0]["volume"], "100.5")
        self.assertEqual(result[0]["close_time"], 1700003600000)
        self.assertEqual(result[0]["quote_asset_volume"], "4550000.00")
        self.assertEqual(result[0]["number_of_trades"], 1500)
        self.assertEqual(result[0]["taker_buy_base_asset_volume"], "50.25")
        self.assertEqual(result[0]["taker_buy_quote_asset_volume"], "2275000.00")
        self.assertEqual(result[0]["ignore"], "0")

        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        self.assertEqual(kwargs["params"]["symbol"], "BTCUSDT")
        self.assertEqual(kwargs["params"]["interval"], "1h")
        self.assertEqual(kwargs["params"]["limit"], 1)
        self.assertEqual(kwargs["timeout"], 10)

    @patch("src.data_agent.collector.requests.get")
    def test_http_error_status(self, mock_get):
        mock_get.return_value = self._mock_response(
            status_code=400, json_data={"code": -1121, "msg": "Invalid symbol."}
        )

        collector = BinanceKlinesCollector()
        with self.assertRaises(BinanceKlinesRequestError) as ctx:
            collector.fetch()

        self.assertIn("HTTP 400", str(ctx.exception))

    @patch("src.data_agent.collector.requests.get")
    def test_request_timeout(self, mock_get):
        mock_get.side_effect = requests.Timeout("timed out")

        collector = BinanceKlinesCollector(timeout=5)
        with self.assertRaises(BinanceKlinesRequestError) as ctx:
            collector.fetch()

        self.assertIn("timed out after 5s", str(ctx.exception))

    @patch("src.data_agent.collector.requests.get")
    def test_request_connection_error(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("network down")

        collector = BinanceKlinesCollector()
        with self.assertRaises(BinanceKlinesRequestError):
            collector.fetch()

    @patch("src.data_agent.collector.requests.get")
    def test_malformed_response_not_a_list(self, mock_get):
        mock_get.return_value = self._mock_response(json_data={"error": "bad response"})

        collector = BinanceKlinesCollector()
        with self.assertRaises(BinanceKlinesRequestError) as ctx:
            collector.fetch()

        self.assertIn("expected a list", str(ctx.exception))

    @patch("src.data_agent.collector.requests.get")
    def test_malformed_kline_wrong_field_count(self, mock_get):
        klines_data = [[1700000000000, "45000.00", "46000.00"]]
        mock_get.return_value = self._mock_response(json_data=klines_data)

        collector = BinanceKlinesCollector()
        with self.assertRaises(BinanceKlinesRequestError) as ctx:
            collector.fetch()

        self.assertIn("fields", str(ctx.exception))
        self.assertIn("expected 12", str(ctx.exception))

    @patch("src.data_agent.collector.requests.get")
    def test_malformed_kline_not_a_list(self, mock_get):
        klines_data = [{"not": "a list"}]
        mock_get.return_value = self._mock_response(json_data=klines_data)

        collector = BinanceKlinesCollector()
        with self.assertRaises(BinanceKlinesRequestError) as ctx:
            collector.fetch()

        self.assertIn("must be a list", str(ctx.exception))

    @patch("src.data_agent.collector.requests.get")
    def test_malformed_invalid_json(self, mock_get):
        mock_get.return_value = self._mock_response(json_exc=ValueError("bad json"))

        collector = BinanceKlinesCollector()
        with self.assertRaises(BinanceKlinesRequestError):
            collector.fetch()

    @patch("src.data_agent.collector.requests.get")
    def test_empty_klines_list(self, mock_get):
        mock_get.return_value = self._mock_response(json_data=[])

        collector = BinanceKlinesCollector()
        result = collector.fetch()

        self.assertEqual(result, [])

    @patch("src.data_agent.collector.requests.get")
    def test_extra_fields_rejected(self, mock_get):
        klines_data = [[
            1700000000000, "45000.00", "46000.00", "44000.00", "45500.00",
            "100.5", 1700003600000, "4550000.00", 1500, "50.25", "2275000.00", "0", "extra"
        ]]
        mock_get.return_value = self._mock_response(json_data=klines_data)

        collector = BinanceKlinesCollector()
        with self.assertRaises(BinanceKlinesRequestError):
            collector.fetch()

    @patch("src.data_agent.collector.requests.get")
    def test_returns_fewer_candles_than_requested_no_padding(self, mock_get):
        klines_data = [[
            1700000000000 + i * 3600000, "45000.00", "46000.00", "44000.00",
            "45500.00", "100.5", 1700003600000 + i * 3600000, "4550000.00",
            1500, "50.25", "2275000.00", "0"
        ] for i in range(300)]

        mock_get.return_value = self._mock_response(json_data=klines_data)

        collector = BinanceKlinesCollector(symbol="BTCUSDT", interval="1h", limit=500)
        result = collector.fetch()

        self.assertEqual(len(result), 300)
        self.assertEqual(result[0]["open_time"], 1700000000000)
        self.assertEqual(result[-1]["open_time"], 1700000000000 + 299 * 3600000)

        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        self.assertEqual(kwargs["params"]["limit"], 500)


if __name__ == "__main__":
    unittest.main()
