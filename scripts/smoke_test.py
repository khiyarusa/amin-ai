#!/usr/bin/env python3
"""Check that Amin's model/runtime files exist, and optionally run a live smoke test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def check_files() -> tuple[Path, Path]:
    manifest = json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    profile = manifest["profiles"][manifest["default"]]
    model = ROOT / "models" / profile["file"]
    if not model.exists():
        raise SystemExit(f"Model missing: {model}")
    size = model.stat().st_size
    if size != profile["size_bytes"]:
        raise SystemExit(
            f"Model size is wrong: {human_size(size)} (expected {human_size(profile['size_bytes'])}). "
            "Run setup again to re-download."
        )
    print(f"Model OK: {model.name} ({human_size(size)})")

    candidates = [
        ROOT / "runtime" / "llama-vulkan" / "llama-server.exe",
        ROOT / "runtime" / "llama-cpu" / "llama-server.exe",
        ROOT / "runtime" / "llama-linux" / "llama-server",
    ]
    runtime = next((path for path in candidates if path.exists()), None)
    if runtime is None:
        raise SystemExit("llama-server was not found. Run the runtime download step again.")
    print(f"Runtime OK: {runtime}")
    return model, runtime


def live_test(base_url: str, prompt: str, max_tokens: int) -> int:
    from app.prompt import SYSTEM_PROMPT

    base_url = base_url.rstrip("/")
    try:
        health = httpx.get(f"{base_url}/health", timeout=5)
        print(f"Health: HTTP {health.status_code} {health.text[:120]}")
    except (httpx.HTTPError, OSError) as exc:
        print(f"Server is not reachable: {exc}")
        return 1

    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = httpx.post(
            f"{base_url}/v1/chat/completions", json=payload, timeout=300
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        print(f"Request failed: {exc}")
        return 1

    text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    print("\n--- reply ---")
    print(text.strip())
    print("--- stats ---")
    print(f"tokens: {usage.get('completion_tokens', 0)}")
    print(f"speed: {timings.get('predicted_per_second', 0):.1f} tok/s")
    print(f"first-token prompt speed: {timings.get('prompt_per_second', 0):.1f} tok/s")
    return 0 if text.strip() else 1


def app_test(app_url: str, prompt: str) -> int:
    """Exercise the real /api/chat streaming endpoint."""
    app_url = app_url.rstrip("/")
    try:
        with httpx.stream(
            "POST",
            f"{app_url}/api/chat",
            json={"messages": [{"role": "user", "content": prompt}], "max_tokens": 64},
            timeout=300,
        ) as response:
            response.raise_for_status()
            text = ""
            events = 0
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                events += 1
                if event.get("type") == "delta":
                    text += event.get("text", "")
                elif event.get("type") == "done":
                    print(f"App stream OK: {event.get('usage', {}).get('completion_tokens', 0)} tokens, {events} events")
                elif event.get("type") == "error":
                    print(f"App error: {event.get('message')}")
                    return 1
    except (httpx.HTTPError, ValueError) as exc:
        print(f"App test failed: {exc}")
        return 1
    print(f"App reply: {text.strip()[:300]}")
    return 0 if text.strip() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Amin AI smoke test.")
    parser.add_argument("--check-only", action="store_true", help="only verify model/runtime files")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--app-url", default="", help="also test the FastAPI endpoint, e.g. http://127.0.0.1:8000")
    parser.add_argument("--prompt", default="سلام! خودت را در یک جمله معرفی کن.")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    check_files()
    if args.check_only:
        print("File check passed.")
        return 0

    result = live_test(args.base_url, args.prompt, args.max_tokens)
    if result != 0:
        return result
    if args.app_url:
        return app_test(args.app_url, args.prompt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
