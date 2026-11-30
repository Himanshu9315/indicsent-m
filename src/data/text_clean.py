"""Text normalisation, emoji handling, language ID and optional transliteration."""
from __future__ import annotations

import re
import unicodedata

import emoji

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|in|net|org)\S*)", re.IGNORECASE)
USER_RE = re.compile(r"@\w+")
REPEAT_RE = re.compile(r"(.)\1{2,}")  # 3+ repeats -> 2 ("sooooo" -> "soo")
SPACE_RE = re.compile(r"\s+")
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
BENGALI_RE = re.compile(r"[ঀ-৿]")

# Frequent romanised Hindi words, used to tag Hinglish (code-mixed) text.
HINGLISH_WORDS = {
    "hai", "hain", "nahi", "nahin", "kya", "kyu", "kyun", "bhai", "yaar", "mera", "meri",
    "tera", "teri", "aur", "kuch", "bhi", "toh", "ho", "gaya", "gayi", "acha", "accha",
    "matlab", "abhi", "sab", "log", "kaise", "kaisa", "wala", "wali", "ek", "dost", "pyaar",
}


def normalize(text: str | None, demojize: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFC", text)
    t = URL_RE.sub(" ", t)
    t = USER_RE.sub(" ", t)
    t = REPEAT_RE.sub(r"\1\1", t)
    if demojize:
        t = emoji.demojize(t, delimiters=(" ", " "))
    return SPACE_RE.sub(" ", t).strip()


def detect_lang(text: str) -> str:
    """Return an ISO-ish code: hi, bn, hi-en (Hinglish), en, other codes from langid, or 'und'."""
    if not text:
        return "und"
    if DEVANAGARI_RE.search(text):
        return "hi"
    if BENGALI_RE.search(text):
        return "bn"
    words = re.findall(r"[a-z]+", text.lower())
    if words and sum(w in HINGLISH_WORDS for w in words) / len(words) >= 0.15:
        return "hi-en"
    import langid

    code, _ = langid.classify(text)
    return code


def to_devanagari(text: str) -> str:
    """Romanised Hindi -> Devanagari (ablation only; not applied by default)."""
    from indic_transliteration import sanscript

    return sanscript.transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)


def clean(text: str | None, demojize: bool = False, transliterate: bool = False) -> str:
    t = normalize(text, demojize=demojize)
    if transliterate and detect_lang(t) == "hi-en":
        t = to_devanagari(t)
    return t
