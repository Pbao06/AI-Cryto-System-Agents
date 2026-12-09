import json
import os
import re
from pathlib import Path


class AnalysisLogError(Exception):
    """Base error for analysis log failures."""
    pass


class AnalysisLogInputError(AnalysisLogError):
    """Raised when log input is invalid."""
    pass


class AnalysisLogFileError(AnalysisLogError):
    """Raised when a log file operation fails."""
    pass


_SYMBOL_TIMEFRAME_PATTERN = re.compile(r"^[A-Za-z0-9]+$")


class AnalysisLogger:
    """Appends analysis results to a JSON Lines file.

    No analysis logic, no LLM calls. Only persists the dict it receives.
    """

    def __init__(self, symbol, timeframe, base_dir=os.path.join("data", "analysis_logs")):
        if not isinstance(symbol, str) or not _SYMBOL_TIMEFRAME_PATTERN.match(symbol):
            raise AnalysisLogInputError(
                f"symbol must be alphanumeric uppercase, got {symbol!r}"
            )
        if not isinstance(timeframe, str) or not _SYMBOL_TIMEFRAME_PATTERN.match(timeframe):
            raise AnalysisLogInputError(
                f"timeframe must be alphanumeric uppercase, got {timeframe!r}"
            )
        if not isinstance(base_dir, str) or not base_dir.strip():
            raise AnalysisLogInputError("base_dir must be a non-empty string")

        self.symbol = symbol
        self.timeframe = timeframe
        self.base_dir = base_dir
        self.file_path = os.path.join(self.base_dir, f"{self.symbol}_{self.timeframe}.jsonl")

    def log(self, analysis: dict) -> str:
        """Append exactly one JSON Lines entry to the log file.

        Returns the file path. Raises AnalysisLogInputError on bad input and
        AnalysisLogFileError on I/O failure. Never mutates the input.
        """
        if not isinstance(analysis, dict):
            raise AnalysisLogInputError(
                f"analysis must be a dict, got {type(analysis).__name__}"
            )

        # Validate and serialize BEFORE creating any file/folder.
        try:
            line = json.dumps(analysis, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise AnalysisLogInputError(
                f"analysis is not JSON-serializable: {exc}"
            ) from exc

        os.makedirs(self.base_dir, exist_ok=True)

        # If the file exists, its last byte must be a newline.
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    size = f.tell()
                    if size > 0:
                        f.seek(size - 1)
                        last_byte = f.read(1)
                        if last_byte != b"\n":
                            raise AnalysisLogFileError(
                                f"existing file {self.file_path} does not end with a newline"
                            )
            except OSError as exc:
                raise AnalysisLogFileError(
                    f"failed to inspect {self.file_path}: {exc}"
                ) from exc

        try:
            with open(self.file_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
        except OSError as exc:
            raise AnalysisLogFileError(
                f"failed to append to {self.file_path}: {exc}"
            ) from exc

        return self.file_path

    def read_all(self) -> list:
        """Read all log entries back as a list of dicts.

        Missing file returns an empty list. A line that is not valid JSON,
        valid JSON that is not a dict, or an empty line (other than a truly
        blank separator) raises AnalysisLogFileError with the line number.
        """
        if not os.path.exists(self.file_path):
            return []

        results = []
        try:
            with open(self.file_path, "r", encoding="utf-8", newline="\n") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    line = raw_line.rstrip("\n")
                    if line == "":
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise AnalysisLogFileError(
                            f"line {line_no} is not valid JSON: {exc}"
                        ) from exc
                    if not isinstance(entry, dict):
                        raise AnalysisLogFileError(
                            f"line {line_no} is not a JSON object: {type(entry).__name__}"
                        )
                    results.append(entry)
        except OSError as exc:
            raise AnalysisLogFileError(
                f"failed to read {self.file_path}: {exc}"
            ) from exc

        return results
