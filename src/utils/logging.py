"""Small shared logging setup.

Usage::

    from src.utils.logging import get_logger, setup_logging

    setup_logging()                 # once, at the entry point
    log = get_logger(__name__)
    log.info("fetched %d rows", n)

Note: always import this via the package (``src.utils.logging``). Never run
files in this directory as standalone scripts - with ``src/utils`` as
``sys.path[0]``, this file's name would shadow the stdlib ``logging`` module.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

BASE_LOGGER_NAME = "calibrating_the_curve"
DEFAULT_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int | str = logging.INFO,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Configure and return the project's base logger.

    Attaches a stderr handler (and optionally a file handler) with a
    timestamped format. Idempotent: calling it again replaces the existing
    handlers instead of stacking duplicates.
    """
    logger = logging.getLogger(BASE_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATEFMT)

    stream_handler = logging.StreamHandler(stream=sys.stderr)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(Path(log_file), encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child of the project base logger (configure via :func:`setup_logging`)."""
    if not name:
        return logging.getLogger(BASE_LOGGER_NAME)
    return logging.getLogger(f"{BASE_LOGGER_NAME}.{name}")
