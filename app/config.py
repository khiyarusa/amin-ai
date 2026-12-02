"""Application configuration.

All settings are read from environment variables so that no secret or
machine-specific value ever needs to live in the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from app.prompt import SYSTEM_PROMPT

APP_VERSION = "0.2.0"


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = "امین ای‌آی"
    app_name_latin: str = "Amin AI"
    version: str = APP_VERSION
    llama_base_url: str = "http://127.0.0.1:8080"
    model_display: str = "Amin AI 0.2"
    base_model: str = "Qwen3-1.7B"
    base_model_license: str = "Apache-2.0"
    base_model_url: str = "https://huggingface.co/Qwen/Qwen3-1.7B"
    backend: str = "local"

    # Generation defaults follow Qwen3's non-thinking recommendations.
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_tokens: int = 384
    request_timeout: float = 300.0

    # Conversation limits (kept small for a 4k context on low-end hardware).
    max_history_messages: int = 10
    max_history_chars: int = 2600
    max_input_chars: int = 3200
    max_body_bytes: int = 64_000

    # Web search / retrieval
    search_timeout: float = 12.0
    search_max_results: int = 4
    search_context_chars: int = 1800
    web_history_chars: int = 1000

    system_prompt: str = SYSTEM_PROMPT

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llama_base_url=os.getenv("LLAMA_BASE_URL", cls.llama_base_url).rstrip("/"),
            model_display=os.getenv("AMIN_MODEL_DISPLAY", cls.model_display),
            backend=os.getenv("AMIN_BACKEND", cls.backend),
            temperature=_env_float("AMIN_TEMPERATURE", cls.temperature),
            top_p=_env_float("AMIN_TOP_P", cls.top_p),
            top_k=_env_int("AMIN_TOP_K", cls.top_k),
            max_tokens=_env_int("AMIN_MAX_TOKENS", cls.max_tokens),
            request_timeout=_env_float("AMIN_REQUEST_TIMEOUT", cls.request_timeout),
            max_history_messages=_env_int(
                "AMIN_MAX_HISTORY_MESSAGES", cls.max_history_messages
            ),
            max_history_chars=_env_int("AMIN_MAX_HISTORY_CHARS", cls.max_history_chars),
            max_input_chars=_env_int("AMIN_MAX_INPUT_CHARS", cls.max_input_chars),
            search_timeout=_env_float("AMIN_SEARCH_TIMEOUT", cls.search_timeout),
            search_max_results=_env_int("AMIN_SEARCH_MAX_RESULTS", cls.search_max_results),
            search_context_chars=_env_int(
                "AMIN_SEARCH_CONTEXT_CHARS", cls.search_context_chars
            ),
            web_history_chars=_env_int("AMIN_WEB_HISTORY_CHARS", cls.web_history_chars),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
