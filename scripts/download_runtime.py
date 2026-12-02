#!/usr/bin/env python3
"""Download and extract the pinned llama.cpp binaries for Amin AI.

Only the Python standard library is used. The Windows setup script calls this
for the Vulkan (AMD GPU) runtime and, if needed, the CPU fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runtime" / "manifest.json"
USER_AGENT = "AminAI/0.1 (+local runtime downloader)"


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


def verify(path: Path, size: int, digest: str) -> bool:
    return path.exists() and path.stat().st_size == size and sha256_file(path).lower() == digest.lower()


def fetch(url: str, destination: Path, size: int, digest: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"در حال دانلود {destination.name} ({human_size(size)})…")
    try:
        with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 512)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        destination.unlink(missing_ok=True)
        raise SystemExit(f"دانلود ناموفق بود: {exc}") from exc

    if not verify(destination, size, digest):
        destination.unlink(missing_ok=True)
        raise SystemExit("فایل دانلودشده معتبر نیست (اندازه یا SHA-256). دوباره تلاش کنید.")


def _strip_prefix(name: str, prefix: str) -> str:
    if prefix and name.startswith(prefix):
        return name[len(prefix) :]
    return name


def extract(archive: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".extract-") as tmp:
        tmp_path = Path(tmp)
        if archive.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive) as zf:
                for member in zf.infolist():
                    target = (tmp_path / member.filename).resolve()
                    if not str(target).startswith(str(tmp_path.resolve()) + os.sep):
                        raise SystemExit("آرشیو شامل مسیر ناامن است؛ متوقف شد.")
                zf.extractall(tmp_path)
        else:
            with tarfile.open(archive, "r:gz") as tf:
                members = tf.getmembers()
                for member in members:
                    target = (tmp_path / member.name).resolve()
                    if not str(target).startswith(str(tmp_path.resolve()) + os.sep):
                        raise SystemExit("آرشیو شامل مسیر ناامن است؛ متوقف شد.")
                    tf.extract(member, tmp_path, filter="data")

        entries = [entry for entry in tmp_path.iterdir() if entry.name not in ("__MACOSX",)]
        source = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp_path

        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(source), str(destination))

    # Ensure the Linux binary is executable regardless of archive metadata.
    for name in ("llama-server", "llama-bench", "llama-cli"):
        binary = destination / name
        if binary.exists():
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download llama.cpp binaries for Amin AI.")
    parser.add_argument("--platform", default=None, help="asset key from runtime/manifest.json")
    parser.add_argument("--dest", default=None, help="destination directory")
    parser.add_argument("--force", action="store_true", help="re-download and re-extract")
    parser.add_argument("--check", action="store_true", help="only verify an existing runtime")
    parser.add_argument("--list", action="store_true", help="list available runtimes")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assets = manifest["assets"]

    if args.list:
        for key, asset in assets.items():
            print(f"{key}: {asset['notes']} — {human_size(asset['size_bytes'])}")
        return 0

    platform = args.platform
    if not platform:
        if sys.platform.startswith("win"):
            platform = "win-vulkan-x64"
        else:
            platform = "linux-x64"
    if platform not in assets:
        raise SystemExit(f"پلتفرم «{platform}» پیدا نشد. گزینه‌ها: {', '.join(assets)}")

    asset = assets[platform]
    destination = Path(args.dest or (ROOT / asset["extract_dir"]))
    server_name = "llama-server.exe" if platform.startswith("win") else "llama-server"

    if (destination / server_name).exists() and not args.force:
        print(f"رانتایم موجود است: {destination}")
        return 0
    if args.check:
        raise SystemExit(f"{server_name} در {destination} پیدا نشد.")

    archive = Path(tempfile.gettempdir()) / asset["file"]
    if args.force or not verify(archive, asset["size_bytes"], asset["sha256"]):
        fetch(asset["url"], archive, asset["size_bytes"], asset["sha256"])
    else:
        print(f"آرشیو معتبر موجود است: {archive}")

    print(f"در حال استخراج در {destination}…")
    extract(archive, destination)
    if not (destination / server_name).exists():
        raise SystemExit(f"پس از استخراج، {server_name} پیدا نشد.")
    print(f"آماده است: {destination / server_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
