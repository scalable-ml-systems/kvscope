import json
from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    """
    Load a local Hugging Face-style config.json file.

    This function intentionally does not fetch remote models yet.
    Remote fetching comes later after the local deterministic path works.
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Config path is not a file: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON config: {path}") from exc

    if not isinstance(data, dict):
        raise ValueError("Config JSON must be an object")

    return data
