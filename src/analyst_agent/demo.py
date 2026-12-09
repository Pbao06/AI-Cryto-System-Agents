import argparse
import json
import os
import sys

from src.data_agent.collector import BinanceKlinesCollector, BinanceKlinesError
from src.data_agent.processor import MarketDataProcessor, MarketDataProcessorError
from src.data_agent.storage import MarketDataStorage, MarketDataStorageError

from src.analyst_agent.agent import (
    MarketAnalystAgent,
    IndicatorInputError,
)
from src.analyst_agent.ollama_client import OllamaClient, OllamaClientError
from src.analyst_agent.logger import AnalysisLogger, AnalysisLogError


def _refresh_data(symbol, timeframe):
    """Run the Data Agent flow for given symbol/timeframe.

    Returns the processed DataFrame, or None on failure.
    """
    collector = BinanceKlinesCollector(symbol=symbol, interval=timeframe)
    try:
        klines = collector.fetch()
    except BinanceKlinesError as exc:
        print(f"Collection error: {exc}")
        return None

    print(f"Retrieved {len(klines)} klines for {symbol} @ {timeframe}")

    processor = MarketDataProcessor()
    try:
        df = processor.process(klines)
    except MarketDataProcessorError as exc:
        print(f"Processing error: {exc}")
        return None

    print(f"Validation passed: {len(df)} clean candle(s)")

    storage = MarketDataStorage(symbol=symbol, interval=timeframe)
    try:
        total = storage.save(df)
    except MarketDataStorageError as exc:
        print(f"Storage error: {exc}")
        return None

    print(f"Saved to CSV: {storage.file_path} ({total} records)")
    return df


def _run(
    symbol,
    timeframe,
    runs,
    no_refresh,
    client,
    storage_base_dir,
    log_base_dir,
    df=None,
):
    """Internal demo logic. Returns an exit code (0 on success, 1 on failure)."""
    # Step 1: Load or refresh data
    if df is not None:
        pass  # use injected DataFrame
    elif no_refresh:
        storage = MarketDataStorage(
            symbol=symbol, interval=timeframe, base_dir=storage_base_dir
        )
        try:
            df = storage.load()
        except MarketDataStorageError as exc:
            print(f"Load error: {exc}")
            return 1
    else:
        df = _refresh_data(symbol, timeframe)
        if df is None:
            print("Data refresh failed; cannot proceed.")
            return 1

    # Step 2: Check Ollama availability
    if not client.is_available():
        print(
            "Ollama is not available at http://localhost:11434. "
            "Start Ollama and pull a model (e.g. 'ollama pull qwen2.5:1.5b'), then retry."
        )
        return 1

    print(f"Ollama available (model: {client.model})")

    # Step 3: Create logger once
    logger = AnalysisLogger(symbol=symbol, timeframe=timeframe, base_dir=log_base_dir)

    # Step 4: Run analyses
    agent = MarketAnalystAgent(client=client)
    for run in range(1, runs + 1):
        try:
            result = agent.analyze(df, symbol=symbol, timeframe=timeframe)
        except IndicatorInputError as exc:
            print(f"Run {run} failed: IndicatorInputError: {exc}")
            return 1
        except OllamaClientError as exc:
            print(f"Run {run} failed: OllamaClientError: {exc}")
            return 1

        try:
            log_path = logger.log(result)
        except AnalysisLogError as exc:
            print(f"Run {run} failed: AnalysisLogError: {exc}")
            return 1

        print(json.dumps(result, indent=2))
        print(f"Logged to: {log_path}")

        llm = result["llm_output"]
        meta = result["meta"]
        print(
            f"Run {run}: trend={llm['trend']} momentum={llm['momentum']} "
            f"volume_signal={llm['volume_signal']} uncertainty={llm['uncertainty']} "
            f"agrees={result['llm_agrees_with_rules']} fallback={meta['used_fallback']}"
        )

    return 0


def main(argv=None):
    """Phase 2 Market Analyst demo entry point. Returns an exit code."""
    parser = argparse.ArgumentParser(description="Phase 2 Market Analyst demo")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--no-refresh", action="store_true")
    args = parser.parse_args(argv)

    if args.runs < 1:
        print(f"Error: --runs must be >= 1, got {args.runs}")
        return 1

    client = OllamaClient()
    return _run(
        symbol=args.symbol,
        timeframe=args.timeframe,
        runs=args.runs,
        no_refresh=args.no_refresh,
        client=client,
        storage_base_dir=os.path.join("data", "market_data"),
        log_base_dir=os.path.join("data", "analysis_logs"),
    )


if __name__ == "__main__":
    sys.exit(main())
