"""Error messages that say WHAT failed, WHERE it failed and HOW to fix it."""


def format_error(function_name: str, error: Exception, location: str, suggestion: str) -> str:
    """Build a multi-line error message in one standard format.

    Example:
        ERROR in load_json_file(): FileNotFoundError
          Location: File 'products.json' (current directory: /app)
          Message: [Errno 2] No such file or directory: 'products.json'
          Suggestion: Check that the file path is correct and the file exists.
    """
    return (
        f"ERROR in {function_name}(): {type(error).__name__}\n"
        f"  Location: {location}\n"
        f"  Message: {error}\n"
        f"  Suggestion: {suggestion}"
    )
