"""Persian text helpers shared by search, knowledge retrieval and the UI API."""

from __future__ import annotations

import re
from html.parser import HTMLParser

PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_WORD = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)

STOPWORDS = {
    "و", "در", "به", "از", "که", "را", "با", "این", "آن", "برای", "است",
    "هست", "بود", "شد", "می", "شود", "کن", "کنم", "کنید", "چه", "چی",
    "چیه", "چیست", "کدام", "کجا", "کی", "چطور", "چگونه", "درباره", "توضیح",
    "بده", "بگو", "لطفا", "لطفاً", "یک", "های", "ها", "هم", "یا", "اما",
    "اگر", "تا", "بر", "نه", "بله", "خیلی", "من", "تو", "او", "ما", "شما",
    "کتاب", "کتابی", "نویسنده", "نوشته", "اثر", "کسی",
}


def normalize_fa(text: str) -> str:
    """Normalise Persian/Arabic characters and digits without changing meaning."""
    text = text.translate(PERSIAN_DIGITS)
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "ه")
    text = _DIACRITICS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def match_text(text: str) -> str:
    """Lowercase, punctuation-free, ZWNJ-free text for keyword matching."""
    text = normalize_fa(text).replace("\u200c", " ").lower()
    return re.sub(r"\s+", " ", _WORD.sub(" ", text)).strip()


def tokens(text: str) -> list[str]:
    return [
        word
        for word in match_text(text).split()
        if len(word) > 2 and word not in STOPWORDS
    ]


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "iframe", "template", "head"}
    BLOCK = {
        "p", "div", "br", "li", "tr", "section", "article", "h1", "h2",
        "h3", "h4", "h5", "h6", "table", "ul", "ol", "blockquote",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:  # type: ignore[no-untyped-def]
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data)


def html_to_text(html: str, max_chars: int = 4000) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
    except Exception:
        return ""
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return text[:max_chars]
