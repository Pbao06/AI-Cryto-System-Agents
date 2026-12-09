import json
import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.analyst_agent.demo import main, _run
from src.analyst_agent.agent import MarketAnalystAgent, IndicatorInputError
from src.analyst_agent.ollama_client import OllamaClient, OllamaClientError
from src.analyst_agent.logger import AnalysisLogger, AnalysisLogError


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


class _FakeClient:
    """Injectable fake client for demo tests."""

    def __init__(self, responses=None, available=True, model="test-model"):
        self._responses = responses or []
        self._call_count = 0
        self.available = available
        self.model = model
        self.calls = []

    def generate_json(self, prompt, system=None):
        self.calls.append((prompt, system))
        self._call_count += 1
        if self._responses:
            return self._responses.pop(0)
        return json.dumps(
            {
                "trend": "bullish",
                "momentum": "strong",
                "volume_signal": "increasing",
                "uncertainty": "low",
                "summary": "Test summary.",
            }
        )

    def is_available(self):
        return self.available


def _run_demo(tmp_path, df=None, runs=1, no_refresh=False, client=None, **kwargs):
    """Helper to call _run with tmp_path-based dirs."""
    storage_base = os.path.join(str(tmp_path), "market_data")
    log_base = os.path.join(str(tmp_path), "analysis_logs")
    if client is None:
        client = _FakeClient()
    return _run(
        symbol="BTCUSDT",
        timeframe="1h",
        runs=runs,
        no_refresh=no_refresh,
        client=client,
        storage_base_dir=storage_base,
        log_base_dir=log_base,
        df=df,
    )


def test_successful_run_writes_one_log_line(tmp_path):
    df = _make_ohlcv_df(rows=120)
    client = _FakeClient()
    exit_code = _run_demo(tmp_path, df, runs=1, client=client)
    assert exit_code == 0
    assert client._call_count == 1

    log_dir = os.path.join(str(tmp_path), "analysis_logs")
    log_file = os.path.join(log_dir, "BTCUSDT_1h.jsonl")
    assert os.path.exists(log_file)

    with open(log_file, "r", encoding="utf-8", newline="\n") as f:
        lines = f.readlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["llm_output"]["trend"] == "bullish"


def test_fallback_result_is_still_logged(tmp_path):
    df = _make_ohlcv_df(rows=120)
    client = _FakeClient(responses=["bad", "also bad", "worse"])
    exit_code = _run_demo(tmp_path, df, runs=1, client=client)
    assert exit_code == 0  # fallback doesn't cause exit 1

    log_dir = os.path.join(str(tmp_path), "analysis_logs")
    log_file = os.path.join(log_dir, "BTCUSDT_1h.jsonl")
    with open(log_file, "r", encoding="utf-8", newline="\n") as f:
        lines = f.readlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["meta"]["used_fallback"] is True
    assert entry["llm_output"]["trend"] == "unknown"


def test_ollama_unavailable_returns_1_and_logs_nothing(tmp_path):
    df = _make_ohlcv_df(rows=120)
    client = _FakeClient(available=False)
    exit_code = _run_demo(tmp_path, df, runs=1, client=client)
    assert exit_code == 1

    log_dir = os.path.join(str(tmp_path), "analysis_logs")
    log_file = os.path.join(log_dir, "BTCUSDT_1h.jsonl")
    assert not os.path.exists(log_file)


def test_refresh_failure_without_no_refresh_returns_1(tmp_path):
    # Monkeypatch _refresh_data to return None (simulate collection failure)
    from src.analyst_agent import demo

    original_refresh = demo._refresh_data

    def failing_refresh(symbol, timeframe):
        print("Simulated collection error")
        return None

    demo._refresh_data = failing_refresh
    try:
        # Don't pass df -> _run will call _refresh_data which is monkeypatched
        exit_code = _run_demo(tmp_path, df=None, runs=1, no_refresh=False)
        assert exit_code == 1
    finally:
        demo._refresh_data = original_refresh


def test_runs_2_writes_two_lines(tmp_path):
    df = _make_ohlcv_df(rows=120)
    client = _FakeClient()
    exit_code = _run_demo(tmp_path, df, runs=2, client=client)
    assert exit_code == 0
    assert client._call_count == 2

    log_dir = os.path.join(str(tmp_path), "analysis_logs")
    log_file = os.path.join(log_dir, "BTCUSDT_1h.jsonl")
    with open(log_file, "r", encoding="utf-8", newline="\n") as f:
        lines = f.readlines()
    assert len(lines) == 2


def test_main_rejects_runs_0():
    exit_code = main(["--runs", "0"])
    assert exit_code == 1


def test_main_rejects_runs_negative():
    exit_code = main(["--runs", "-1"])
    assert exit_code == 1


def test_run_2_falls_back_run_1_log_stays(tmp_path):
    df = _make_ohlcv_df(rows=120)
    # First call succeeds, second raises OllamaClientError -> agent falls back
    client = _FakeClient(responses=[json.dumps({
        "trend": "bullish",
        "momentum": "strong",
        "volume_signal": "increasing",
        "uncertainty": "low",
        "summary": "First run ok.",
    })])

    original_generate = client.generate_json
    call_count = [0]

    def failing_generate(prompt, system=None):
        call_count[0] += 1
        if call_count[0] >= 2:
            raise OllamaClientError("simulated failure on run 2")
        return original_generate(prompt, system)

    client.generate_json = failing_generate

    exit_code = _run_demo(tmp_path, df=df, runs=2, client=client)
    assert exit_code == 0  # agent falls back on run 2, doesn't propagate
    assert call_count[0] == 4  # run 1 (1 call) + run 2 (3 retries)

    log_dir = os.path.join(str(tmp_path), "analysis_logs")
    log_file = os.path.join(log_dir, "BTCUSDT_1h.jsonl")
    with open(log_file, "r", encoding="utf-8", newline="\n") as f:
        lines = f.readlines()
    # Run 1's log line should still be there
    assert len(lines) == 2  # run 1 + run 2 fallback


def test_main_with_no_refresh_and_no_csv(tmp_path):
    # --no-refresh but no CSV exists -> load fails -> exit 1
    storage_base = os.path.join(str(tmp_path), "market_data")
    log_base = os.path.join(str(tmp_path), "analysis_logs")
    client = _FakeClient()
    exit_code = _run(
        symbol="BTCUSDT",
        timeframe="1h",
        runs=1,
        no_refresh=True,
        client=client,
        storage_base_dir=storage_base,
        log_base_dir=log_base,
    )
    assert exit_code == 1


def test_indicator_input_error_returns_1(tmp_path):
    df = _make_ohlcv_df(rows=50)  # too few candles
    client = _FakeClient()
    exit_code = _run_demo(tmp_path, df=df, runs=1, client=client)
    assert exit_code == 1

    log_dir = os.path.join(str(tmp_path), "analysis_logs")
    log_file = os.path.join(log_dir, "BTCUSDT_1h.jsonl")
    assert not os.path.exists(log_file)
