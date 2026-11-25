"""Base validation contracts and shared host validation."""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def validate_ollama_host(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlsplit(value)
    hostname = parsed.hostname
    if parsed.scheme not in {"http", "https"} or not hostname:
        raise ValueError("Ollama host must be an absolute http(s) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Ollama host must not contain embedded credentials")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("Ollama host contains an invalid port") from error
    bracketed = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{bracketed}:{port}" if port is not None else bracketed
    return urlunsplit((parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))
