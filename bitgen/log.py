# my_logger.py
import json
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, TextIO
import colorlog


# Validate and set the logging level
valid_levels: dict[str, int] = {
    'CRITICAL': logging.CRITICAL,
    'ERROR': logging.ERROR,
    'WARNING': logging.WARNING,
    'INFO': logging.INFO,
    'DEBUG': logging.DEBUG,
    'NOTSET': logging.NOTSET
}


def _use_color(stream: TextIO) -> bool:
    if os.getenv("NO_COLOR"):
        return False
    force = os.getenv("LOG_COLOR", "").lower()
    if force in ("1", "true", "yes"):
        return True
    if force in ("0", "false", "no"):
        return False
    return stream.isatty()


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, val in src.items():
        if isinstance(val, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], val)
        else:
            dst[key] = val
    return dst


def update_run_meta(code_dir: str | Path, updates: dict[str, Any]) -> Path:
    """Merge structured diagnostics metadata into <code_dir>/run_meta.json."""
    target = Path(code_dir)
    target.mkdir(parents=True, exist_ok=True)
    meta_path = target / "run_meta.json"
    data: dict[str, Any] = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    _deep_merge(data, updates)
    meta_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta_path


class MyLogger:
    _logger_instance: logging.Logger | None = None

    @staticmethod
    def get_logger(
        name: str = "AppLogger",
        log_file: str | None = None,
        max_bytes: int = 10485760,
        backup_count: int = 5,
    ) -> logging.Logger:
        # Ensure the logger is created only once
        if MyLogger._logger_instance is None:
            MyLogger._logger_instance = logging.getLogger(name)
            logging_level = valid_levels.get(
                os.getenv("LOG", "INFO").upper(), logging.INFO
            )
            MyLogger._logger_instance.setLevel(logging_level)

            # Create a console handler; disable ANSI codes when piped so logs stay parseable
            console_handler: logging.StreamHandler[TextIO] = logging.StreamHandler()
            show_time = os.getenv("LOG_TIME", "").lower() in ("1", "true", "yes")
            prefix = "%(asctime)s " if show_time else ""
            if _use_color(console_handler.stream):
                formatter: logging.Formatter = colorlog.ColoredFormatter(
                    f"{prefix}%(log_color)s%(levelname)s: %(message)s",
                    datefmt="%H:%M:%S",
                    log_colors={
                        "DEBUG": "cyan",
                        "INFO": "white",
                        "WARNING": "yellow",
                        "ERROR": "red",
                        "CRITICAL": "bold_red",
                    },
                )
            else:
                formatter = logging.Formatter(
                    f"{prefix}%(levelname)s: %(message)s",
                    datefmt="%H:%M:%S",
                )
            console_handler.setFormatter(formatter)

            # Add console handler to the logger
            MyLogger._logger_instance.addHandler(console_handler)

            # If log_file is provided, create a file handler
            if log_file:
                rotating_handler = RotatingFileHandler(
                    log_file, maxBytes=max_bytes, backupCount=backup_count
                )
                rotating_handler.setLevel(logging.DEBUG)
                rotating_handler.setFormatter(
                    logging.Formatter(
                        "%(asctime)s - %(levelname)s - %(message)s"
                    )
                )
                MyLogger._logger_instance.addHandler(rotating_handler)

        return MyLogger._logger_instance

    @staticmethod
    def is_debug() -> bool:
        return MyLogger.get_logger().isEnabledFor(logging.DEBUG)

    @staticmethod
    def stage(stage: str, msg: str, level: str = "INFO") -> None:
        logger = MyLogger.get_logger()
        log_level = valid_levels.get(level.upper(), logging.INFO)
        logger.log(log_level, f"[{stage}] {msg}")

    @staticmethod
    def debug(msg: str) -> None:
        logger = MyLogger.get_logger()  # Retrieve the singleton logger instance
        logger.debug(msg)

    @staticmethod
    def info(msg: str) -> None:
        logger = MyLogger.get_logger()
        logger.info(msg)

    @staticmethod
    def warning(msg: str) -> None:
        logger = MyLogger.get_logger()
        logger.warning(msg)

    @staticmethod
    def error(msg: str) -> None:
        logger = MyLogger.get_logger()
        logger.error(msg)

    @staticmethod
    def critical(msg: str) -> None:
        logger = MyLogger.get_logger()
        logger.critical(msg)
