"""Validate data with Pydantic and return one response shape for every request.

Pattern: "validate at both edges" - check input before spending an API call,
check the model's output before trusting it.
"""

from typing import Any, Optional, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


def field_errors(error: ValidationError) -> list[dict[str, Any]]:
    """Turn a Pydantic ValidationError into a list of {field, type, message, input} dicts."""
    return [
        {
            "field": ".".join(str(part) for part in err["loc"]) or "(root)",
            "type": err["type"],
            "message": err["msg"],
            "input": err.get("input"),
        }
        for err in error.errors()
    ]


def describe_errors(errors: list[dict[str, Any]]) -> str:
    """One readable line per field error, for logs."""
    return "\n".join(f"    - {e['field']}: {e['message']} (got: {e.get('input')!r})" for e in errors)


def validate(model: type[M], data: Any) -> tuple[Optional[M], list[dict[str, Any]]]:
    """Validate data against a Pydantic model. Never raises for bad data.

    Returns (instance, []) on success, (None, errors) on failure.
    """
    try:
        return model.model_validate(data), []
    except ValidationError as e:
        return None, field_errors(e)


def ok(data: Any, warnings: Optional[list[str]] = None, **meta: Any) -> dict[str, Any]:
    """Success envelope: same keys as fail(), so callers never have to guess the shape."""
    return {"status": "ok", "data": data, "errors": [], "warnings": warnings or [], **meta}


def fail(errors: list[dict[str, Any]] | str, stage: str = "unknown", **meta: Any) -> dict[str, Any]:
    """Error envelope. stage says where it failed, e.g. 'input', 'api', 'output'."""
    if isinstance(errors, str):
        errors = [{"field": None, "type": "error", "message": errors}]
    return {"status": "error", "data": None, "errors": errors, "warnings": [], "stage": stage, **meta}
