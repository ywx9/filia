"""Configuration loading. Relative paths are based on the config directory."""

import json
from pathlib import Path
from urllib.parse import urlsplit


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for name in ("llm", "vlm"):
        model = config["models"][name]
        if not isinstance(model.get("model"), str) or not model["model"].strip():
            raise ValueError(f"Set models.{name}.model in {path}")
        url = model.get("base_url", "")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Set models.{name}.base_url in {path} (include /v1)")
        if parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError(f"models.{name}.base_url must not contain credentials, a query, or a fragment")
        if model.get("timeout_seconds", 300) <= 0:
            raise ValueError(f"models.{name}.timeout_seconds must be positive")
        parameters = model.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError(f"models.{name}.parameters must be an object")
        if {"model", "messages", "stream"} & parameters.keys():
            raise ValueError("Model parameters must not override model, messages, or stream")
    if config["functions"].get("timeout_seconds", 300) <= 0:
        raise ValueError("functions.timeout_seconds must be positive")
    for section, key in (("history", "database"), ("functions", "directory")):
        config[section][key] = str((path.parent / config[section][key]).resolve())
    diagnostics = config["agent"].get("diagnostics_directory", "data/diagnostics")
    config["agent"]["diagnostics_directory"] = str((path.parent / diagnostics).resolve())
    return config
