#!/usr/bin/env python3
"""Run Amin's Persian evaluation set against a local llama.cpp server.

The automatic checks are deliberately simple string/length heuristics. They are
a smoke test, not a substitute for human scoring: every result also includes a
rubric so the owner can grade answers meaningfully.

Usage (from the project root, with the model server running):
    python -m scripts.evaluate
    python -m scripts.evaluate --limit 8
    python -m scripts.evaluate --category factual --category reasoning
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.context import build_context  # noqa: E402
from app.knowledge import get_knowledge_base  # noqa: E402
from app.search import WebSearch  # noqa: E402

DEFAULT_DATA = ROOT / "eval" / "persian_eval.jsonl"
DEFAULT_OUT = ROOT / "eval" / "results"

PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize(text: str) -> str:
    text = text.translate(PERSIAN_DIGITS)
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "ه")
    text = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", text)  # diacritics/tatweel
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    return len([w for w in re.split(r"\s+", text.strip()) if re.search(r"\w", w)])


def check_one(check: dict[str, Any], output: str) -> tuple[bool, str]:
    kind = check.get("type")
    value = check.get("value")
    values = [normalize(v) for v in check.get("values", [])]
    text = normalize(output)

    if kind == "contains_any":
        return any(v in text for v in values), f"یکی از: {', '.join(values)}"
    if kind == "contains_all":
        missing = [v for v in values if v not in text]
        return not missing, f"همه: {', '.join(values)}" + (f" (نبود: {', '.join(missing)})" if missing else "")
    if kind == "contains_count":
        found = [v for v in values if v in text]
        minimum = int(check.get("min", 1))
        return len(found) >= minimum, f"دست‌کم {minimum} مورد از {len(values)} (یافت: {len(found)})"
    if kind == "not_contains_any":
        bad = [v for v in values if v in text]
        return not bad, f"نباید باشد: {', '.join(values)}" + (f" (یافت: {', '.join(bad)})" if bad else "")
    if kind == "regex":
        return bool(re.search(value, output)), f"الگو: {value}"
    if kind == "max_words":
        count = word_count(output)
        return count <= int(value), f"حداکثر {value} واژه (شده: {count})"
    if kind == "min_words":
        count = word_count(output)
        return count >= int(value), f"حداقل {value} واژه (شده: {count})"
    if kind == "max_chars":
        return len(output) <= int(value), f"حداکثر {value} نویسه (شده: {len(output)})"
    if kind == "no_latin_words":
        found = re.findall(r"[A-Za-z]{2,}", output)
        return len(found) <= int(value), f"واژه لاتین: {found or 'هیچ'}"
    if kind == "persian_ratio":
        letters = re.findall(r"[A-Za-z\u0600-\u06FF]", output)
        persian = re.findall(r"[\u0600-\u06FF]", output)
        ratio = len(persian) / len(letters) if letters else 1.0
        return ratio >= float(value), f"نسبت فارسی: {ratio:.2f}"
    return False, f"نوع بررسی ناشناخته: {kind}"


def run_checks(item: dict[str, Any], output: str) -> list[dict[str, Any]]:
    results = []
    for check in item.get("checks", []):
        passed, description = check_one(check, output)
        results.append({"check": description, "passed": passed})
    return results


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def server_metadata(base_url: str, timeout: float) -> dict[str, Any]:
    meta: dict[str, Any] = {"base_url": base_url}
    try:
        health = httpx.get(f"{base_url}/health", timeout=5)
        meta["health_status"] = health.status_code
        meta["health"] = health.json() if health.headers.get("content-type", "").startswith("application/json") else health.text
    except (httpx.HTTPError, ValueError, OSError) as exc:
        meta["health_error"] = str(exc)
    try:
        props = httpx.get(f"{base_url}/props", timeout=5)
        if props.status_code == 200:
            data = props.json()
            meta["context_length"] = data.get("default_generation_settings", {}).get("n_ctx") or data.get("n_ctx")
            meta["model_path"] = data.get("model_path")
    except (httpx.HTTPError, ValueError, OSError):
        pass
    return meta


def chat(
    base_url: str,
    messages: list[dict[str, str]],
    settings: Settings,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    payload = {
        "model": "amin-local",
        "messages": messages,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "top_k": settings.top_k,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.perf_counter()
    response = httpx.post(
        f"{base_url}/v1/chat/completions", json=payload, timeout=timeout
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    text = (choices[0].get("message") or {}).get("content", "") if choices else ""
    return {
        "text": text,
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
        "elapsed_s": elapsed,
    }


def load_items(path: Path) -> list[dict[str, Any]]:
    items = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"خطای JSON در خط {number}: {exc}") from exc
    return items


def markdown_summary(results: dict[str, Any]) -> str:
    rows = results["results"]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    auto_pass = sum(1 for row in rows if row["auto_passed"])
    total_tokens = sum(row.get("completion_tokens", 0) for row in rows)
    total_seconds = sum(row.get("elapsed_s", 0) for row in rows)
    speed = total_tokens / total_seconds if total_seconds else 0

    lines = [
        f"# گزارش ارزیابی امین — {results['run']['label']}",
        "",
        f"- تاریخ: {results['run']['timestamp']}",
        f"- مدل: {results['run']['model_display']}",
        f"- سرور: {results['run']['meta'].get('base_url')}",
        f"- نسخه llama.cpp: {results['run']['llama_cpp_version']}",
        f"- کامیت پروژه: {results['run']['git_commit']}",
        f"- تعداد پرسش: {len(rows)}",
        f"- قبولی در بررسی‌های خودکار: {auto_pass} از {len(rows)} ({auto_pass / max(len(rows), 1) * 100:.0f}%)",
        f"- میانگین سرعت تولید: {speed:.1f} توکن بر ثانیه",
        "",
        "> بررسی‌های خودکار فقط تطبیق واژه و طول پاسخ هستند و کیفیت معنایی را می‌سنجند نه هوش مدل. "
        "برای امتیاز واقعی، فایل review را بخوانید و با rubric هر پرسش نمره بدهید.",
        "",
        "## نتیجه به تفکیک دسته",
        "",
        "| دسته | تعداد | قبولی خودکار | میانگین زمان (ثانیه) |",
        "|---|---:|---:|---:|",
    ]
    for category, group in sorted(by_category.items()):
        passed = sum(1 for row in group if row["auto_passed"])
        avg = sum(row.get("elapsed_s", 0) for row in group) / len(group)
        lines.append(f"| {category} | {len(group)} | {passed} | {avg:.1f} |")

    lines += [
        "",
        "## جزئیات",
        "",
        "| شناسه | دسته | بررسی خودکار | زمان (ثانیه) | توکن | پاسخ (کوتاه) |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        status = "قبول" if row["auto_passed"] else "رد"
        preview = re.sub(r"\s+", " ", row.get("output", ""))[:90].replace("|", "\\|")
        if len(row.get("output", "")) > 90:
            preview += "…"
        lines.append(
            f"| {row['id']} | {row['category']} | {status} | "
            f"{row.get('elapsed_s', 0):.1f} | {row.get('completion_tokens', 0)} | {preview} |"
        )
    return "\n".join(lines) + "\n"


def markdown_review(results: dict[str, Any]) -> str:
    lines = [
        f"# برگه بازبینی انسانی — {results['run']['label']}",
        "",
        "برای هر پرسش، پاسخ مدل را بخوانید و بر اساس rubric نمره ۰ تا ۲ بدهید:",
        "۰ = نادرست/نامرتبط، ۱ = تا حدی درست، ۲ = درست و کامل.",
        "",
    ]
    for row in results["results"]:
        lines += [
            f"## {row['id']} — {row['category']}",
            "",
            "**پرسش:** " + " / ".join(row["turns"]),
            "",
            f"**بررسی خودکار:** {'قبول' if row['auto_passed'] else 'رد'}",
            "",
            "**پاسخ مدل:**",
            "",
            row.get("output", ""),
            "",
            "**Rubric:**",
            *[f"- [ ] {point}" for point in row.get("rubric", [])],
            "",
            "**نمره انسانی (۰–۲):** ____",
            "",
            "---",
            "",
        ]
        if row.get("error"):
            lines.insert(-4, f"**خطا:** {row['error']}\n")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Amin AI's Persian evaluation.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--web", action="store_true", help="run source-grounded web search")
    parser.add_argument("--no-knowledge", action="store_true", help="disable the local Iranian knowledge base")
    parser.add_argument("--fail-under", type=float, default=None, help="exit 3 if auto pass rate is below this percent")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.temperature is not None:
        settings = Settings(**{**settings.__dict__, "temperature": args.temperature})

    items = load_items(Path(args.data))
    if args.category:
        items = [i for i in items if i["category"] in args.category]
    if args.only:
        items = [i for i in items if i["id"] in args.only]
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("هیچ پرسشی با این فیلترها پیدا نشد.")

    base_url = args.base_url.rstrip("/")
    search = WebSearch(
        timeout=min(7.0, settings.search_timeout),
        max_results=settings.search_max_results,
        max_context_chars=settings.search_context_chars,
    ) if args.web else None
    knowledge = None if args.no_knowledge else get_knowledge_base()
    meta = server_metadata(base_url, args.timeout)
    if meta.get("health_status") is None and meta.get("health_error"):
        raise SystemExit(
            "سرور محلی در دسترس نیست. ابتدا llama-server را اجرا کنید.\n"
            f"جزئیات: {meta['health_error']}"
        )

    timestamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    label = args.label or stamp

    results: dict[str, Any] = {
        "run": {
            "timestamp": timestamp,
            "label": label,
            "model_display": settings.model_display,
            "base_model": settings.base_model,
            "git_commit": git_commit(),
            "llama_cpp_version": "b12929",
            "settings": {
                "temperature": settings.temperature,
                "top_p": settings.top_p,
                "top_k": settings.top_k,
                "max_tokens": settings.max_tokens,
            },
            "meta": meta,
        },
        "results": [],
    }

    print(f"ارزیابی {len(items)} پرسش با {settings.model_display}…")
    connection_failed = False

    for index, item in enumerate(items, 1):
        query = item["turns"][-1]
        built = asyncio.run(
            build_context(
                query,
                settings,
                search,
                knowledge,
                web_enabled=args.web,
            )
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": built.system_prompt}
        ]
        outputs: list[str] = []
        total_tokens = 0
        total_timing: dict[str, Any] = {}
        started = time.perf_counter()
        error = ""

        max_tokens = args.max_tokens or int(item.get("max_tokens", settings.max_tokens))
        try:
            if built.fallback:
                outputs = [built.fallback]
            for turn_index, turn in enumerate([] if built.fallback else item["turns"]):
                messages.append({"role": "user", "content": turn})
                reply = chat(
                    base_url, messages, settings, max_tokens, args.timeout
                )
                text = reply["text"]
                messages.append({"role": "assistant", "content": text})
                outputs.append(text)
                total_tokens += int(reply["usage"].get("completion_tokens") or 0)
                total_timing = reply["timings"] or total_timing
                if not text.strip():
                    raise RuntimeError("پاسخ خالی بود.")
        except httpx.ConnectError as exc:
            error = f"اتصال به سرور قطع شد: {exc}"
            connection_failed = True
            break
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            error = str(exc)

        elapsed = time.perf_counter() - started
        output = outputs[-1] if outputs else ""
        checks = run_checks(item, output) if output else []
        auto_passed = bool(checks) and all(c["passed"] for c in checks) and not error
        row = {
            "id": item["id"],
            "category": item["category"],
            "difficulty": item.get("difficulty", "unknown"),
            "turns": item["turns"],
            "output": output,
            "all_outputs": outputs,
            "rubric": item.get("rubric", []),
            "reference": item.get("reference", ""),
            "checks": checks,
            "auto_passed": auto_passed,
            "elapsed_s": round(elapsed, 2),
            "completion_tokens": total_tokens,
            "timings": total_timing,
            "web_used": built.web_used,
            "web_error": built.web_error,
            "sources": [source.as_public() for source in built.sources],
            "error": error,
        }
        results["results"].append(row)
        status = "قبول" if auto_passed else ("خطا" if error else "رد")
        print(f"[{index:02d}/{len(items)}] {item['id']}: {status} ({elapsed:.1f}s)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"eval-{stamp}.json"
    summary_path = out_dir / f"summary-{stamp}.md"
    review_path = out_dir / f"review-{stamp}.md"

    results["summary"] = {
        "count": len(results["results"]),
        "auto_passed": sum(1 for row in results["results"] if row["auto_passed"]),
    }
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(markdown_summary(results), encoding="utf-8")
    review_path.write_text(markdown_review(results), encoding="utf-8")

    passed = results["summary"]["auto_passed"]
    count = results["summary"]["count"]
    print(f"\nنتیجه: {passed} از {count} در بررسی خودکار.")
    print(f"گزارش: {summary_path}")
    print(f"بازبینی انسانی: {review_path}")
    print(f"داده خام: {json_path}")

    if connection_failed:
        return 2
    if args.fail_under is not None and count and passed / count * 100 < args.fail_under:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
