import logging
import sys
import os


def _setup_logger(name: str = "knowledge-base-mcp") -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())

    if not log.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        log.addHandler(handler)

    return log


logger = _setup_logger()