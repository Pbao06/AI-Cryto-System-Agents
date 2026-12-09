from src.data_agent.collector import BinanceKlinesCollector, BinanceKlinesError
from src.data_agent.processor import MarketDataProcessor, MarketDataProcessorError
from src.data_agent.storage import MarketDataStorage, MarketDataStorageError


def main():
    symbol = "BTCUSDT"
    interval = "1h"

    collector = BinanceKlinesCollector(symbol=symbol, interval=interval)
    try:
        klines = collector.fetch()
    except BinanceKlinesError as exc:
        print(f"Collection error: {exc}")
        return

    print(f"Retrieved {len(klines)} klines for {symbol} @ {interval}")

    processor = MarketDataProcessor()
    try:
        df = processor.process(klines)
    except MarketDataProcessorError as exc:
        print(f"Processing error: {exc}")
        return

    print("\nDataFrame columns and data types:")
    print(df.dtypes)
    print("\nPreview (first 5 rows):")
    print(df.head())
    print(f"\nValidation passed: {len(df)} clean candle(s)")

    storage = MarketDataStorage(symbol=symbol, interval=interval)
    try:
        total_records = storage.save(df)
    except MarketDataStorageError as exc:
        print(f"Storage error: {exc}")
        return

    print(f"\nSaved to CSV: {storage.file_path}")
    print(f"Total records after upsert: {total_records}")

    try:
        loaded_df = storage.load()
    except MarketDataStorageError as exc:
        print(f"Load error: {exc}")
        return

    print("\nLoaded DataFrame preview (first 5 rows):")
    print(loaded_df.head())
    print(f"\nLoaded {len(loaded_df)} record(s) from CSV")


if __name__ == "__main__":
    main()
