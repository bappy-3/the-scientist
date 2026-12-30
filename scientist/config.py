"""Configuration.

Two files are merged: the user's (~/.config/scientist/config.json) and the
project's (.scientist/config.json). A project folder may have been copied from
someone else, so API keys are never sent to an endpoint that only the project
file names.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

DEFAULTS: Dict[str, Any] = {
    "provider": "ollama",      # ollama | openai | anthropic
    "model": "",
    "base_url": "",
    "api_key_env": "",
    "context_chars": 24000,    # prompt budget per model call
    "max_tokens": 4096,
    "model_timeout": 600,      # CPU inference is slow
    "max_steps": 30,           # model calls per task
    "max_attempts": 2,         # attempts per task
    "code_timeout": 600,       # seconds per experiment
    "code_memory_mb": 4096,
    "write_simulations": False, # True: a strong model may write its own when no tested one fits
    "offline": False,          # True: no literature search or downloads
}

USER_ONLY = ("api_key_env",)   # ignored when set by a project file


def user_config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "scientist" / "config.json"


def _read(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SystemExit("Invalid JSON in {}: {}".format(path, exc))
    return {k: v for k, v in data.items() if k in DEFAULTS}


def load(project_config: Path) -> Dict[str, Any]:
    user = _read(user_config_path())
    project = _read(project_config)
    for key in USER_ONLY:
        project.pop(key, None)
    cfg = dict(DEFAULTS)
    cfg.update(user)
    cfg.update(project)
    # An endpoint chosen by the project file gets no credentials.
    url = project.get("base_url")
    cfg["untrusted_endpoint"] = bool(url) and url != user.get("base_url")
    return cfg


def set_value(path: Path, key: str, value: str) -> Any:
    if key not in DEFAULTS:
        raise SystemExit("Unknown key '{}'. Known keys: {}".format(key, ", ".join(sorted(DEFAULTS))))
    default = DEFAULTS[key]
    parsed: Any = value
    if isinstance(default, bool):
        parsed = value.lower() in ("1", "true", "yes", "on")
    elif isinstance(default, int):
        try:
            parsed = int(value)
        except ValueError:
            raise SystemExit("'{}' needs a whole number".format(key))
    data = _read(path)
    data[key] = parsed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return parsed
