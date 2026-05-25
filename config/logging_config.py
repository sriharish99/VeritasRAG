import logging
import sys
from pythonjsonlogger.jsonlogger import JsonFormatter


def setup_logging(level: int = logging.INFO) -> None:
    """Configure JSON structured logging for the entire application."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove any existing handlers (prevents duplicate logs in tests)
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    formatter = JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)