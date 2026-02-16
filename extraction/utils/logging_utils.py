"""Logging utilities for extraction pipeline.

Provides consistent logging setup across batch and sync extraction modes.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """Setup a logger with file and/or console output.

    Args:
        name: Logger name (typically __name__ of the calling module)
        log_file: Optional path to log file. If None, only logs to console (if enabled)
        level: Logging level (default: INFO)
        console: Whether to also log to console (default: True)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers = []

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Add file handler if log_file specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Add console handler if requested
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


def get_default_log_file(prefix: str = "extraction", log_dir: str = "logs") -> str:
    """Generate a default log filename with timestamp.

    Args:
        prefix: Prefix for the log filename
        log_dir: Directory to store logs

    Returns:
        Path to log file as string
    """
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(exist_ok=True)
    return str(log_dir_path / f"{prefix}_{timestamp}.log")


def setup_extraction_logger(
    provider: str = "openai",
    mode: str = "batch",
    log_dir: str = "logs",
    level: int = logging.INFO
) -> logging.Logger:
    """Setup logger for extraction runs with standard naming.

    Args:
        provider: Provider name (openai, together)
        mode: Extraction mode (batch, sync)
        log_dir: Directory to store logs
        level: Logging level

    Returns:
        Configured logger instance
    """
    log_file = get_default_log_file(
        prefix=f"{provider}_{mode}",
        log_dir=log_dir
    )

    return setup_logger(
        name=f"extraction.{provider}.{mode}",
        log_file=log_file,
        level=level,
        console=True
    )
