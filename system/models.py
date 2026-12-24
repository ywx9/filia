"""Minimal OpenAI-compatible Chat Completions client."""

import base64
import json
import mimetypes
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelClient:
    def __init__(self, settings: dict):
        self.settings = settings

    def complete(self, messages: list) -> str:
        settings = self.settings
        payload = dict(settings.get("parameters", {}))
        payload.update(model=settings["model"], messages=messages, stream=False)
        headers = {"Content-Type": "application/json"}
        key_name = settings.get("api_key_env")
        if key_name:
            key = os.environ.get(key_name)
            if not key:
                raise ValueError(f"API key environment variable is not set: {key_name}")
            headers["Authorization"] = f"Bearer {key}"
        request = Request(
            settings["base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=settings.get("timeout_seconds", 300)) as response:
                result = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Model API returned HTTP {error.code}; check the endpoint and model settings") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Model API connection failed: {error}") from error
        try:
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("Model output was truncated; increase the model's output limit")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Expected nonempty text content")
            return content
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise RuntimeError("Model API returned an invalid Chat Completions response") from error


def image_content(image_path: str) -> dict:
    path = Path(image_path)
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
        raise ValueError(f"Unsupported image format: {path.suffix}")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
