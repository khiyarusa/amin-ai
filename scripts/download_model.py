#!/usr/bin/env python3
"""Download and verify a GGUF model listed in models/manifest.json.

Uses only the Python standard library so it works before project dependencies
are installed. Supports resuming a partial download and verifies SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "manifest.json"
USER_AGENT = "AminAI/0.1 (+local model downloader)"


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict:
    with MANIFEST.open(encoding="utf-8") as handle:
        return json.load(handle)


def resolve_profile(manifest: dict, name: str | None) -> tuple[str, dict]:
    key = name or manifest["default"]
    profiles = manifest["profiles"]
    if key == "default":
        key = manifest["default"]
    if key not in profiles:
        choices = ", ".join(profiles)
        raise SystemExit(f"پروفایل «{key}» پیدا نشد. گزینه‌ها: {choices}")
    return key, profiles[key]


def download(url: str, destination: Path, expected_size: int, expected_hash: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    existing = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": USER_AGENT}
    if existing:
        headers["Range"] = f"bytes={existing}-"
        print(f"ادامه دانلود از {human_size(existing)}…")

    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            resumed = response.status == 206 and existing > 0
            mode = "ab" if resumed else "wb"
            if not resumed:
                existing = 0
            total = existing + int(response.headers.get("Content-Length") or 0)
            done = existing
            last_report = 0.0
            started = time.time()
            with part.open(mode) as output:
                while True:
                    chunk = response.read(1024 * 512)
                    if not chunk:
                        break
                    output.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last_report > 2:
                        last_report = now
                        elapsed = max(now - started, 0.001)
                        speed = (done - (existing if resumed else 0)) / elapsed
                        percent = (done / total * 100) if total else 0
                        print(
                            f"\r{done / max(total, 1) * 100:5.1f}%  "
                            f"{human_size(done)} / {human_size(total or expected_size)}  "
                            f"({human_size(int(speed))}/s)",
                            end="",
                            flush=True,
                        )
            print()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"خطای دانلود (HTTP {exc.code}). آدرس یا اتصال اینترنت را بررسی کنید.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SystemExit(f"دانلود ناموفق بود: {exc}\nفایل ناقص باقی مانده و اجرای دوباره ادامه می‌دهد.") from exc

    actual_size = part.stat().st_size
    if expected_size and actual_size != expected_size:
        part.unlink(missing_ok=True)
        raise SystemExit(
            f"اندازه فایل مطابق انتظار نیست ({actual_size} != {expected_size}). "
            "فایل ناقص حذف شد؛ دوباره تلاش کنید."
        )

    print("در حال بررسی SHA-256…")
    actual_hash = sha256_file(part)
    if actual_hash.lower() != expected_hash.lower():
        part.unlink(missing_ok=True)
        raise SystemExit(
            "هش فایل مطابق نیست؛ فایل حذف شد. اتصال اینترنت یا منبع را بررسی کنید."
        )

    part.replace(destination)
    print(f"آماده است: {destination} ({human_size(actual_size)})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a verified GGUF model for Amin AI.")
    parser.add_argument("--profile", default=None, help="profile name from models/manifest.json")
    parser.add_argument("--dest", default=str(ROOT / "models"), help="destination directory")
    parser.add_argument("--force", action="store_true", help="re-download even if valid")
    parser.add_argument("--check", action="store_true", help="only verify an existing file")
    parser.add_argument("--list", action="store_true", help="list available profiles")
    args = parser.parse_args()

    manifest = load_manifest()
    if args.list:
        for key, profile in manifest["profiles"].items():
            marker = " (default)" if key == manifest["default"] else ""
            print(f"{key}{marker}: {profile['display_name']} — {human_size(profile['size_bytes'])}")
        return 0

    key, profile = resolve_profile(manifest, args.profile)
    destination = Path(args.dest) / profile["file"]
    expected_hash = profile["sha256"]

    if destination.exists() and not args.force:
        size = destination.stat().st_size
        print(f"فایل موجود است: {destination} ({human_size(size)})")
        if size == profile["size_bytes"] and sha256_file(destination).lower() == expected_hash.lower():
            print("هش معتبر است؛ دانلود لازم نیست.")
            return 0
        print("فایل موجود معتبر نیست و دوباره دانلود می‌شود.")
        destination.unlink()

    if args.check:
        raise SystemExit("فایل معتبر پیدا نشد.")

    print(f"مدل: {profile['display_name']}")
    print(f"منبع: {profile['gguf_repo']} — مجوز {profile['license']}")
    print(f"حجم: {human_size(profile['size_bytes'])}")
    download(profile["url"], destination, profile["size_bytes"], expected_hash)
    return 0


if __name__ == "__main__":
    sys.exit(main())
