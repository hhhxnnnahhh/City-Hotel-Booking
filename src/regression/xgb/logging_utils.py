"""Logging, version, JSON and run-manifest helpers for the XGBoost package."""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

LOGGER_NAME = "xgb"


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def timestamp_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


class _RedirectToLogger:
    """File-like object: buffers text and sends complete lines to a logger."""

    def __init__(self, logger: logging.Logger, level: int = logging.INFO) -> None:
        self._logger = logger
        self._level = level
        self._buffer = ""

    def write(self, data: str) -> int:
        text = data if isinstance(data, str) else str(data)
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._logger.log(self._level, line.rstrip())
        return len(text)

    def flush(self) -> None:
        leftover = self._buffer.strip()
        if leftover:
            self._logger.log(self._level, leftover)
        self._buffer = ""

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    @property
    def encoding(self) -> str:
        return "utf-8"


@contextlib.contextmanager
def capture_stdout_to_logger(logger: logging.Logger) -> Iterator[None]:
    """Send text printed to stdout (for example verbose=2 output) to the logger."""
    original = sys.stdout
    redirect = _RedirectToLogger(logger)
    sys.stdout = redirect  # type: ignore[assignment]
    try:
        yield
    finally:
        redirect.flush()
        sys.stdout = original


def close_logging(logger: logging.Logger) -> None:
    """Flush and remove all handlers of the logger."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        finally:
            logger.removeHandler(handler)


def setup_logging(command: str, logs_dir: Path, timestamp: Optional[str] = None) -> tuple[logging.Logger, Path]:
    """Log to the console and to logs/<command>_<timestamp>.log with the same format."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or timestamp_now()
    log_path = logs_dir / f"{command}_{stamp}.log"
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    close_logging(logger)
    formatter = logging.Formatter("%(message)s")
    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger, log_path


def log_table(logger: logging.Logger, table: Any, title: Optional[str] = None, max_rows: Optional[int] = None) -> None:
    """Log a pandas DataFrame as plain text."""
    if title:
        logger.info(title)
    shown = table if max_rows is None or len(table) <= max_rows else table.head(max_rows)
    logger.info(shown.to_string(index=False))
    if max_rows is not None and len(table) > max_rows:
        logger.info(f"... {len(table) - max_rows} more rows in the CSV table.")


def get_versions() -> dict[str, str]:
    """Return Python and package versions."""
    def version_of(distribution: str) -> str:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            return "not installed"
        except Exception:
            return "unknown"

    return {
        "python": platform.python_version(),
        "scikit-learn": version_of("scikit-learn"),
        "xgboost": version_of("xgboost"),
        "pandas": version_of("pandas"),
        "numpy": version_of("numpy"),
        "joblib": version_of("joblib"),
        "scipy": version_of("scipy"),
    }


def get_git_sha(project_root: Path) -> str:
    """Read-only lookup of the current commit. Returns 'unavailable' when git or the repo is missing."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return "unavailable"
    except Exception:
        return "unavailable"


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def append_run_manifest(manifest_path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Append one run record to outputs/.../run_manifest.json under the key 'runs'."""
    existing = read_json(manifest_path, default=None)
    runs: list[Any] = []
    if isinstance(existing, dict) and isinstance(existing.get("runs"), list):
        runs = existing["runs"]
    runs.append(entry)
    payload = {"runs": runs}
    write_json(manifest_path, payload)
    return payload


def relative_display(path: Path, project_root: Path) -> str:
    """Return a project-relative POSIX path when possible."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()