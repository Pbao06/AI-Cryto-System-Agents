import json
import os
import math
from unittest.mock import patch

import pytest

from src.analyst_agent.logger import (
    AnalysisLogger,
    AnalysisLogError,
    AnalysisLogInputError,
    AnalysisLogFileError,
)


def _make_analysis(run=1):
    return {
        "symbol": "BTCUSDT",
        "timeframe": "1h",
        "candle_close_time": "2023-01-01T10:00:00Z",
        "analyzed_at": "2023-01-01T10:05:00Z",
        "indicators": {
            "close": 45000.0,
            "sma_20": 44900.0,
            "sma_50": 44800.0,
            "ema_20": 44950.0,
            "rsi_14": 65.5,
            "macd": {"line": 12.5, "signal": 10.2, "histogram": 2.3},
            "volume_change_pct": 5.0,
        },
        "llm_output": {
            "trend": "bullish",
            "momentum": "strong",
            "volume_signal": "increasing",
            "uncertainty": "low",
            "summary": f"Run {run}: bullish momentum detected.",
        },
        "rule_based_trend": "bullish",
        "llm_agrees_with_rules": True,
        "meta": {
            "model": "qwen2.5:1.5b",
            "prompt_version": "v2",
            "temperature": 0.1,
            "attempts": 1,
            "used_fallback": False,
        },
    }


# --- Constructor validation ---


def test_defaults(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    assert logger.symbol == "BTCUSDT"
    assert logger.timeframe == "1h"
    expected = os.path.join(str(tmp_path), "BTCUSDT_1h.jsonl")
    assert logger.file_path == expected


def test_invalid_symbol(tmp_path):
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("", "1h", base_dir=str(tmp_path))
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("BTC-USDT", "1h", base_dir=str(tmp_path))  # hyphen
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("../x", "1h", base_dir=str(tmp_path))  # path traversal
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger(123, "1h", base_dir=str(tmp_path))
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("BTC USDT", "1h", base_dir=str(tmp_path))  # space


def test_invalid_timeframe(tmp_path):
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("BTCUSDT", "", base_dir=str(tmp_path))
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("BTCUSDT", "invalid!", base_dir=str(tmp_path))


def test_invalid_base_dir(tmp_path):
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("BTCUSDT", "1h", base_dir="")
    with pytest.raises(AnalysisLogInputError):
        AnalysisLogger("BTCUSDT", "1h", base_dir=123)


def test_exception_hierarchy():
    assert issubclass(AnalysisLogInputError, AnalysisLogError)
    assert issubclass(AnalysisLogFileError, AnalysisLogError)


# --- Log ---


def test_first_log_creates_file_and_folder(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    analysis = _make_analysis()

    result_path = logger.log(analysis)

    assert result_path == logger.file_path
    assert os.path.exists(logger.file_path)
    assert os.path.isdir(str(tmp_path))


def test_two_logs_produce_two_lines(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    logger.log(_make_analysis(run=1))
    logger.log(_make_analysis(run=2))

    with open(logger.file_path, "r", encoding="utf-8", newline="\n") as f:
        lines = f.readlines()
    assert len(lines) == 2


def test_round_trip_read_all(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    a1 = _make_analysis(run=1)
    a2 = _make_analysis(run=2)
    logger.log(a1)
    logger.log(a2)

    entries = logger.read_all()
    assert len(entries) == 2
    assert entries[0] == a1
    assert entries[1] == a2


def test_non_ascii_survives(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    analysis = _make_analysis()
    analysis["llm_output"]["summary"] = "Bullish trend — 高度 confidence"
    logger.log(analysis)

    entries = logger.read_all()
    assert entries[0]["llm_output"]["summary"] == "Bullish trend — 高度 confidence"


def test_raw_bytes_no_cr(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    logger.log(_make_analysis())

    with open(logger.file_path, "rb") as f:
        raw = f.read()
    assert b"\r" not in raw
    assert b"\n" in raw


def test_summary_with_newline_one_physical_line(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    analysis = _make_analysis()
    analysis["llm_output"]["summary"] = "Line one\nLine two"
    logger.log(analysis)

    with open(logger.file_path, "rb") as f:
        raw = f.read()
    # Only one newline at the end of the line
    assert raw.count(b"\n") == 1


def test_validate_before_create_folder(tmp_path):
    nonexistent = os.path.join(str(tmp_path), "nonexistent")
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=nonexistent)
    analysis = _make_analysis()
    analysis["indicators"]["close"] = float("nan")

    with pytest.raises(AnalysisLogInputError):
        logger.log(analysis)

    assert not os.path.exists(nonexistent)


def test_non_dict_raises(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    with pytest.raises(AnalysisLogInputError):
        logger.log("not a dict")
    with pytest.raises(AnalysisLogInputError):
        logger.log(None)
    with pytest.raises(AnalysisLogInputError):
        logger.log([1, 2, 3])


def test_nan_raises_and_writes_nothing(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    analysis = _make_analysis()
    analysis["indicators"]["close"] = float("nan")

    with pytest.raises(AnalysisLogInputError):
        logger.log(analysis)

    assert not os.path.exists(logger.file_path)


def test_inf_raises_and_writes_nothing(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    analysis = _make_analysis()
    analysis["indicators"]["close"] = float("inf")

    with pytest.raises(AnalysisLogInputError):
        logger.log(analysis)

    assert not os.path.exists(logger.file_path)


def test_input_not_mutated(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    analysis = _make_analysis()
    analysis_copy = json.loads(json.dumps(analysis))
    logger.log(analysis)
    assert analysis == analysis_copy


def test_fallback_logged_like_any_other(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    analysis = _make_analysis()
    analysis["meta"]["used_fallback"] = True
    analysis["llm_output"]["trend"] = "unknown"
    analysis["llm_output"]["uncertainty"] = "high"

    logger.log(analysis)
    entries = logger.read_all()
    assert len(entries) == 1
    assert entries[0]["meta"]["used_fallback"] is True


def test_last_byte_not_newline_raises(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    with open(logger.file_path, "w", encoding="utf-8", newline="\n") as f:
        f.write('{"incomplete": true}')

    with pytest.raises(AnalysisLogFileError):
        logger.log(_make_analysis())


def test_io_error_wrapped(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    with patch("builtins.open", side_effect=OSError("disk full")):
        with pytest.raises(AnalysisLogFileError):
            logger.log(_make_analysis())


# --- Read all ---


def test_missing_file_returns_empty_list(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    assert logger.read_all() == []


def test_corrupted_line_raises_with_line_number(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    with open(logger.file_path, "w", encoding="utf-8", newline="\n") as f:
        f.write('{"valid": true}\n')
        f.write("{not valid json\n")

    with pytest.raises(AnalysisLogFileError) as ctx:
        logger.read_all()
    assert "line 2" in str(ctx.value)


def test_non_dict_json_raises_with_line_number(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    with open(logger.file_path, "w", encoding="utf-8", newline="\n") as f:
        f.write('{"valid": true}\n')
        f.write("[1, 2, 3]\n")

    with pytest.raises(AnalysisLogFileError) as ctx:
        logger.read_all()
    assert "line 2" in str(ctx.value)
    assert "not a JSON object" in str(ctx.value)


def test_empty_lines_skipped(tmp_path):
    logger = AnalysisLogger("BTCUSDT", "1h", base_dir=str(tmp_path))
    with open(logger.file_path, "w", encoding="utf-8", newline="\n") as f:
        f.write('{"valid": true}\n')
        f.write("\n")
        f.write('{"also": "valid"}\n')

    entries = logger.read_all()
    assert len(entries) == 2
