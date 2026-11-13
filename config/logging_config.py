"""Application-wide JSON logging to the console and rotating local files."""

import logging
import logging.handlers
import sys
from pathlib import Path
from pythonjsonlogger.jsonlogger import JsonFormatter


_APP_LOG_PATH = Path("logs/app.log")

# Rotation retains the active file plus five backups (about 60 MiB in total).
_LOG_MAX_BYTES = 10 * 1024 * 1024
_LOG_BACKUP_COUNT = 5


def setup_logging(level: int = logging.INFO) -> None:
    """Replace root handlers with JSON console and rotating-file handlers.

    Console output supports container log collection. File output supports local
    inspection and survives container replacement when the logs directory is
    mounted persistently. Call during startup; this replaces existing root handlers.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    formatter = JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    root_logger.addHandler(stdout_handler)

    _APP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        _APP_LOG_PATH,
        maxBytes=_LOG_MAX_BYTES,
        backupCount=_LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger using the application logging configuration.

    Callers typically pass __name__ to identify the source module. Request-specific
    fields, including correlation_id, must be supplied by the caller.
    """
    return logging.getLogger(name)
