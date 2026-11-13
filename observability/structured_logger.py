"""Initialise shared JSON logging and expose the project's named-logger accessor."""

from config.logging_config import get_logger, setup_logging


# Initialise handlers once when the shared logging module is imported.
setup_logging()


__all__ = ["get_logger"]
