import json
import unittest
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.analyst_agent.ollama_client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaResponseError,
    OllamaTimeoutError,
)


def _make_fake_session(response_text=None, status_code=200, raise_exc=None,
                       body=None, done_reason=None, non_dict_body=False):
    """Build a fake requests.Session whose .post returns a fake response."""
    session = MagicMock(spec=requests.Session)

    if raise_exc is not None:
        session.post.side_effect = raise_exc
        return session

    mock_response = MagicMock()
    mock_response.status_code = status_code

    if non_dict_body:
        mock_response.json.return_value = ["not", "a", "dict"]
    else:
        payload = {}
        if done_reason is not None:
            payload["done_reason"] = done_reason
        if response_text is not None:
            payload["response"] = response_text
        mock_response.json.return_value = payload

    session.post.return_value = mock_response
    return session


class TestOllamaClientConstructor(unittest.TestCase):
    def test_defaults(self):
        client = OllamaClient()
        self.assertEqual(client.base_url, "http://localhost:11434")
        self.assertEqual(client.model, "qwen2.5:1.5b")
        self.assertEqual(client.temperature, 0.1)
        self.assertEqual(client.timeout, 120.0)
        self.assertEqual(client.num_predict, 400)
        self.assertEqual(client.seed, 42)

    def test_default_seed_none(self):
        client = OllamaClient(seed=None)
        self.assertIsNone(client.seed)

    def test_custom_seed(self):
        client = OllamaClient(seed=12345)
        self.assertEqual(client.seed, 12345)

    def test_custom_values(self):
        client = OllamaClient(
            base_url="http://ollama:11434",
            model="llama3:8b",
            temperature=0.7,
            timeout=30,
            num_predict=200,
        )
        self.assertEqual(client.base_url, "http://ollama:11434")
        self.assertEqual(client.model, "llama3:8b")
        self.assertEqual(client.temperature, 0.7)
        self.assertEqual(client.timeout, 30.0)
        self.assertEqual(client.num_predict, 200)

    def test_injectable_session(self):
        session = MagicMock()
        client = OllamaClient(session=session)
        self.assertIs(client.session, session)

    def test_invalid_base_url(self):
        with self.assertRaises(OllamaClientError):
            OllamaClient(base_url="")
        with self.assertRaises(OllamaClientError):
            OllamaClient(base_url=123)

    def test_invalid_model(self):
        with self.assertRaises(OllamaClientError):
            OllamaClient(model="")

    def test_invalid_temperature(self):
        with self.assertRaises(OllamaClientError):
            OllamaClient(temperature=1.5)
        with self.assertRaises(OllamaClientError):
            OllamaClient(temperature=-0.1)
        with self.assertRaises(OllamaClientError):
            OllamaClient(temperature=True)

    def test_invalid_timeout(self):
        with self.assertRaises(OllamaClientError):
            OllamaClient(timeout=0)
        with self.assertRaises(OllamaClientError):
            OllamaClient(timeout=-5)
        with self.assertRaises(OllamaClientError):
            OllamaClient(timeout="10")

    def test_invalid_num_predict(self):
        with self.assertRaises(OllamaClientError):
            OllamaClient(num_predict=0)
        with self.assertRaises(OllamaClientError):
            OllamaClient(num_predict=True)

    def test_invalid_seed(self):
        with self.assertRaises(OllamaClientError):
            OllamaClient(seed=True)
        with self.assertRaises(OllamaClientError):
            OllamaClient(seed="abc")
        with self.assertRaises(OllamaClientError):
            OllamaClient(seed=1.5)

    def test_exception_hierarchy(self):
        self.assertTrue(issubclass(OllamaConnectionError, OllamaClientError))
        self.assertTrue(issubclass(OllamaTimeoutError, OllamaClientError))
        self.assertTrue(issubclass(OllamaResponseError, OllamaClientError))


class TestOllamaClientGenerateJson(unittest.TestCase):
    def test_successful_call_returns_response_text(self):
        session = _make_fake_session(response_text='{"trend": "bullish"}')
        client = OllamaClient(session=session)
        result = client.generate_json("Analyze BTCUSDT")

        self.assertEqual(result, '{"trend": "bullish"}')

    def test_payload_contains_stream_false_format_json_model_temperature(self):
        session = _make_fake_session(response_text="ok")
        client = OllamaClient(session=session, temperature=0.5, num_predict=300)
        client.generate_json("Analyze BTCUSDT")

        session.post.assert_called_once()
        args, kwargs = session.post.call_args
        self.assertEqual(args[0], "http://localhost:11434/api/generate")
        payload = kwargs["json"]
        self.assertEqual(payload["stream"], False)
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["model"], "qwen2.5:1.5b")
        self.assertEqual(payload["options"]["temperature"], 0.5)
        self.assertEqual(payload["options"]["num_predict"], 300)
        self.assertEqual(payload["options"]["seed"], 42)

    def test_seed_none_not_in_payload(self):
        session = _make_fake_session(response_text="ok")
        client = OllamaClient(session=session, seed=None)
        client.generate_json("Analyze BTCUSDT")

        _, kwargs = session.post.call_args
        self.assertNotIn("seed", kwargs["json"]["options"])

    def test_custom_seed_in_payload(self):
        session = _make_fake_session(response_text="ok")
        client = OllamaClient(session=session, seed=777)
        client.generate_json("Analyze BTCUSDT")

        _, kwargs = session.post.call_args
        self.assertEqual(kwargs["json"]["options"]["seed"], 777)

    def test_system_prompt_included_when_given(self):
        session = _make_fake_session(response_text="ok")
        client = OllamaClient(session=session)
        client.generate_json("Analyze BTCUSDT", system="You are a market analyst")

        _, kwargs = session.post.call_args
        self.assertEqual(kwargs["json"]["system"], "You are a market analyst")

    def test_system_prompt_not_included_when_none(self):
        session = _make_fake_session(response_text="ok")
        client = OllamaClient(session=session)
        client.generate_json("Analyze BTCUSDT", system=None)

        _, kwargs = session.post.call_args
        self.assertNotIn("system", kwargs["json"])

    def test_empty_prompt_raises(self):
        client = OllamaClient()
        with self.assertRaises(OllamaClientError):
            client.generate_json("")
        with self.assertRaises(OllamaClientError):
            client.generate_json("   ")
        with self.assertRaises(OllamaClientError):
            client.generate_json(None)

    def test_connection_error_mapped(self):
        session = _make_fake_session(raise_exc=requests.ConnectionError("refused"))
        client = OllamaClient(session=session)
        with self.assertRaises(OllamaConnectionError):
            client.generate_json("Analyze BTCUSDT")

    def test_timeout_mapped(self):
        session = _make_fake_session(raise_exc=requests.Timeout("timed out"))
        client = OllamaClient(session=session)
        with self.assertRaises(OllamaTimeoutError):
            client.generate_json("Analyze BTCUSDT")

    def test_http_500_mapped(self):
        session = _make_fake_session(status_code=500, body={"error": "internal"})
        client = OllamaClient(session=session)
        with self.assertRaises(OllamaResponseError) as ctx:
            client.generate_json("Analyze BTCUSDT")
        self.assertIn("HTTP 500", str(ctx.exception))

    def test_invalid_json_body_mapped(self):
        session = MagicMock(spec=requests.Session)
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("bad json")
        session.post.return_value = mock_response

        client = OllamaClient(session=session)
        with self.assertRaises(OllamaResponseError):
            client.generate_json("Analyze BTCUSDT")

    def test_non_dict_json_body_mapped(self):
        session = _make_fake_session(non_dict_body=True)
        client = OllamaClient(session=session)
        with self.assertRaises(OllamaResponseError):
            client.generate_json("Analyze BTCUSDT")

    def test_missing_response_field_mapped(self):
        session = MagicMock(spec=requests.Session)
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"done": True}
        session.post.return_value = mock_response

        client = OllamaClient(session=session)
        with self.assertRaises(OllamaResponseError) as ctx:
            client.generate_json("Analyze BTCUSDT")
        self.assertIn("response", str(ctx.exception))

    def test_non_string_response_field_mapped(self):
        session = MagicMock(spec=requests.Session)
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": 123}
        session.post.return_value = mock_response

        client = OllamaClient(session=session)
        with self.assertRaises(OllamaResponseError):
            client.generate_json("Analyze BTCUSDT")

    def test_done_reason_length_raises(self):
        session = _make_fake_session(
            response_text='{"trend": "bullish"}', done_reason="length"
        )
        client = OllamaClient(session=session)
        with self.assertRaises(OllamaResponseError) as ctx:
            client.generate_json("Analyze BTCUSDT")
        self.assertIn("length", str(ctx.exception))

    def test_no_prompt_logged(self):
        # Ensure generate_json never prints or logs the full prompt.
        session = _make_fake_session(response_text="ok")
        client = OllamaClient(session=session)
        with patch("builtins.print") as mock_print:
            client.generate_json("Analyze BTCUSDT with secret info")
            mock_print.assert_not_called()


class TestOllamaClientIsAvailable(unittest.TestCase):
    def test_is_available_true(self):
        session = MagicMock(spec=requests.Session)
        mock_response = MagicMock()
        mock_response.status_code = 200
        session.get.return_value = mock_response
        client = OllamaClient(session=session)
        self.assertTrue(client.is_available())

    def test_is_available_false_on_non_200(self):
        session = MagicMock(spec=requests.Session)
        mock_response = MagicMock()
        mock_response.status_code = 500
        session.get.return_value = mock_response
        client = OllamaClient(session=session)
        self.assertFalse(client.is_available())

    def test_is_available_false_on_connection_error(self):
        session = MagicMock(spec=requests.Session)
        session.get.side_effect = requests.ConnectionError("refused")
        client = OllamaClient(session=session)
        self.assertFalse(client.is_available())

    def test_is_available_false_on_timeout(self):
        session = MagicMock(spec=requests.Session)
        session.get.side_effect = requests.Timeout("timed out")
        client = OllamaClient(session=session)
        self.assertFalse(client.is_available())

    def test_is_available_never_raises(self):
        session = MagicMock(spec=requests.Session)
        session.get.side_effect = Exception("unexpected")
        client = OllamaClient(session=session)
        self.assertFalse(client.is_available())


@pytest.mark.integration
def test_integration_real_ollama_available():
    """Calls the real Ollama. Skipped unless Ollama is reachable."""
    client = OllamaClient()
    if not client.is_available():
        pytest.skip("Ollama is not available at http://localhost:11434")
    result = client.generate_json("Say hello in JSON format.", system="You are helpful.")
    assert isinstance(result, str)
    assert len(result) > 0


if __name__ == "__main__":
    unittest.main()
