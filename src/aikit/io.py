"""File helpers: load and save JSON with clear errors, and parse JSON that a model returned."""

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Union

from aikit.errors import format_error

logger = logging.getLogger("aikit.io")

PathLike = Union[str, Path]


def load_json_file(file_path: PathLike) -> Any:
    """Load and parse a JSON file. Log where it failed (file, line, column), then re-raise."""
    logger.info(f"Loading '{file_path}'")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError as e:
        logger.error(format_error(
            "load_json_file", e,
            location=f"File '{file_path}' (current directory: {os.getcwd()})",
            suggestion="Check that the file path is correct and the file exists.",
        ))
        raise
    except json.JSONDecodeError as e:
        logger.error(format_error(
            "load_json_file", e,
            location=f"File '{file_path}', line {e.lineno}, column {e.colno}",
            suggestion=f"Fix the JSON syntax at line {e.lineno} (look for trailing commas or missing quotes).",
        ))
        raise


def save_json(data: Any, output_path: PathLike) -> None:
    """Write data as pretty JSON, creating the folder if needed. Log where it failed, then re-raise."""
    try:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except OSError as e:
        logger.error(format_error(
            "save_json", e,
            location=f"Output file '{output_path}' (current directory: {os.getcwd()})",
            suggestion="Check that you have permission to write there.",
        ))
        raise
    logger.info(f"Saved '{output_path}'.")


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def strip_code_fences(text: str) -> str:
    """Remove a surrounding ```json ... ``` block, which models often add around JSON."""
    text = text.strip()
    match = _FENCE.match(text)
    return match.group(1) if match else text


def parse_json_output(text: str) -> Any:
    """Parse JSON returned by a model (code fences allowed). Raise ValueError with a readable message."""
    cleaned = strip_code_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        preview = cleaned[:120].replace("\n", " ")
        raise ValueError(
            f"Model output is not valid JSON (line {e.lineno}, column {e.colno}): {preview!r}"
        ) from e
