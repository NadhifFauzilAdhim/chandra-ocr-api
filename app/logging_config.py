"""
Logging configuration for the application.
"""

import logging
import sys


def setup_logging(debug: bool = False) -> logging.Logger:
    """
    Setup logging with consistent formatting.

    Args:
        debug: If True, set log level to DEBUG. Default is INFO.

    Returns:
        Logger instance for the application.
    """
    level = logging.DEBUG if debug else logging.INFO

    formatter = logging.Formatter(
        fmt="%(asctime)s │ %(levelname)-8s │ %(name)-20s │ %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    logger = logging.getLogger("chandra_api")
    logger.setLevel(level)

    # Prevent duplicate handlers
    if not logger.handlers:
        logger.addHandler(handler)

    return logger
