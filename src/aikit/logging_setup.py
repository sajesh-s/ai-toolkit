"""One call to get clean console messages plus a full DEBUG log file."""

import logging
import os
import sys
from datetime import datetime
from typing import Iterable, Optional

FILE_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"


def setup_logging(
    loggers: Iterable[str] = ("aikit",),
    log_file: Optional[str] = None,
    console_level: str = "INFO",
    log_dir: str = "logs",
    app_name: str = "app",
) -> str:
    """Console: short messages at console_level. File: everything at DEBUG, with time, function and line.

    Pass your own logger names too, e.g. loggers=("aikit", "product_generator").
    Child loggers are included (configuring "aikit" covers "aikit.llm").
    Safe to call more than once: old handlers are replaced, not duplicated. Returns the log file path.
    """
    if log_file is None:
        log_file = os.path.join(log_dir, f"{app_name}_{datetime.now():%Y%m%d_%H%M%S}.log")
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter("%(message)s"))

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(FILE_LOG_FORMAT))

    for name in loggers:
        named = logging.getLogger(name)
        for old in list(named.handlers):
            named.removeHandler(old)
            old.close()
        named.setLevel(logging.DEBUG)
        named.propagate = False
        named.addHandler(console)
        named.addHandler(file_handler)
    return log_file
