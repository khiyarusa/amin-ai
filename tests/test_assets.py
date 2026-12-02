from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_has_identity_and_honesty_rules() -> None:
    from app.prompt import SYSTEM_PROMPT

    assert "امین" in SYSTEM_PROMPT
    assert "فارسی" in SYSTEM_PROMPT
    assert "نمی‌دانی" in SYSTEM_PROMPT or "نمی" in SYSTEM_PROMPT
    assert "اینترنت" in SYSTEM_PROMPT
    assert "OpenAI" in SYSTEM_PROMPT
    assert "هرگز ادعا نکن" in SYSTEM_PROMPT
    assert len(SYSTEM_PROMPT) < 4000


def test_web_assets_exist() -> None:
    for relative in ("web/index.html", "web/styles.css", "web/app.js"):
        assert (ROOT / relative).is_file(), relative
    assert (ROOT / "web/assets/Vazirmatn.woff2").is_file()


def test_index_uses_only_local_assets() -> None:
    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    assert 'dir="rtl"' in html
    assert 'lang="fa"' in html
    assert "Vazirmatn" not in html  # font is declared in CSS
    assert 'src="http' not in html
    assert 'href="http' not in html.replace('href="https://huggingface.co', "")


def test_about_dialog_keeps_attribution() -> None:
    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    assert "Qwen3-1.7B" in html
    assert "Apache-2.0" in html
    assert "از صفر" in html


def test_model_manifest_hashes_are_valid() -> None:
    manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    assert manifest["default"] in manifest["profiles"]
    for key, profile in manifest["profiles"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", profile["sha256"]), key
        assert profile["size_bytes"] > 100_000_000
        assert profile["license"] == "Apache-2.0"
        assert profile["file"].endswith(".gguf")
        assert profile["url"].startswith("https://huggingface.co/")


def test_runtime_manifest_hashes_are_valid() -> None:
    manifest = json.loads((ROOT / "runtime/manifest.json").read_text(encoding="utf-8"))
    assert manifest["llama_cpp_version"].startswith("b")
    for key, asset in manifest["assets"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]), key
        assert asset["size_bytes"] > 1_000_000
        assert asset["url"].startswith("https://github.com/")


def test_gitignore_blocks_weights_and_secrets() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("models/*.gguf", ".env", ".venv/", "eval/results/*", "runtime/llama*/"):
        assert pattern in ignored
