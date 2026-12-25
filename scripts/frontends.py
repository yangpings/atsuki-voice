"""Language-branch text fixes that run inside one process without editing GPT-SoVITS's files.

Each fix is off until a branch turns it on with `activate(branch)`, and every hook checks the active
branch, so a Japanese request in the same process gets GPT-SoVITS's untouched behaviour. That matters
because Japanese text with Latin-script words also goes through GPT-SoVITS's English cleaner.

    import frontends
    frontends.install()                    # once, after GPT-SoVITS is importable
    text = frontends.prepare(text, branch) # before TTS.run; also turns the branch's hooks on
"""

from __future__ import annotations

import re

_active: dict = {}
_installed = False

# Short function words that CMUdict gives citation stress ("at" AE1, "you" UW1). In running speech they are
# normally unstressed, so the English branch can mark their vowels as unstressed (stress digit 0).
FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "at",
    "to",
    "of",
    "for",
    "in",
    "on",
    "by",
    "from",
    "with",
    "as",
    "and",
    "or",
    "but",
    "nor",
    "if",
    "than",
    "so",
    "is",
    "are",
    "was",
    "were",
    "am",
    "be",
    "been",
    "can",
    "will",
    "would",
    "could",
    "should",
    "shall",
    "must",
    "do",
    "does",
    "did",
    "has",
    "had",
    "you",
    "your",
    "me",
    "my",
    "him",
    "his",
    "her",
    "them",
    "their",
    "us",
    "our",
    "it",
    "its",
    "we",
    "they",
    "he",
    "she",
    "there",
    "that",
    "some",
}

ABBREVIATIONS = [
    (r"\bDr\.", "Doctor"),
    (r"\bMr\.", "Mister"),
    (r"\bMrs\.", "Missus"),
    (r"\bMs\.", "Miz"),
    (r"\be\.g\.", "for example"),
    (r"\bi\.e\.", "that is"),
    (r"\betc\.", "et cetera"),
    (r"\bvs\.", "versus"),
    (r"(?<=\d)\s?(AM|am)\b", " ay em"),
    (r"(?<=\d)\s?(PM|pm)\b", " pee em"),
]

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty".split()


def _num(n: int) -> str:
    return _ONES[n] if n < 20 else _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")


def _meridiem(m: re.Match) -> str:
    # "a.m." / "p.m." / "PM." -> letters. Its last dot also ends the sentence when the text ends or a capital follows.
    said = " ay em" if m.group(1).lower() == "a" else " pee em"
    rest = m.string[m.end() :]
    return said + ("." if not rest.strip() or re.match(r"\s+[A-Z]", rest) else "")


def _clock(m: re.Match) -> str:
    # GPT-SoVITS's English normalizer turns "7:45" into "seven forty-five a.m.", inventing the a.m. and reading
    # it as "uh. em." with two full stops. Say the time the way people do, and add nothing.
    h, mm = int(m.group(1)), int(m.group(2))
    if mm == 0:
        return f"{_num(h)} o'clock"
    return f"{_num(h)} {'oh ' + _ONES[mm] if mm < 10 else _num(mm)}"


SENT_END = set(".?!。？！…")


def _destress(phones: list[str]) -> list[str]:
    return [p[:-1] + "0" if p[-1:] in ("1", "2") else p for p in phones]


def sentence_split(text: str, min_words: int = 2, min_chars: int = 3) -> str:
    """Split at sentence ends only (not commas, decimals or abbreviations), then glue any fragment shorter than
    `min_words` words (or `min_chars` CJK characters) onto the one before it, so a tail like "okay?" is never
    generated on its own."""
    parts, cur = [], ""
    for i, ch in enumerate(text):
        cur += ch
        if ch in SENT_END:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if ch == "." and nxt.isdigit():
                continue
            if nxt in SENT_END:  # "?!", "..."
                continue
            parts.append(cur.strip())
            cur = ""
    if cur.strip():
        parts.append(cur.strip())

    def short(s: str) -> bool:
        cjk = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", s))
        return (len(re.findall(r"[A-Za-z']+", s)) < min_words) if cjk == 0 else cjk < min_chars

    out: list[str] = []
    for p in parts:
        if out and short(p):
            out[-1] += (" " if not re.match(r"[\u3040-\u30ff\u4e00-\u9fff]", p) else "") + p
        else:
            out.append(p)
    return "\n".join(out)


def install() -> None:
    """Hook GPT-SoVITS's English G2P, Mandarin segmentation and the split registry. Idempotent."""
    global _installed
    if _installed:
        return
    from text import english
    from TTS_infer_pack import text_segmentation_method as tsm

    g2p = english._g2p
    original = g2p.qryword

    def qryword(o_word):
        phones = original(o_word)
        if _active.get("en_destress") and o_word.lower() in FUNCTION_WORDS:
            return _destress(list(phones))
        return phones

    g2p.qryword = qryword
    tsm.register_method("sent")(lambda inp: sentence_split(inp.strip("\n")))
    _installed = True


def _apply_zh(branch: dict) -> None:
    fix = branch.get("zh_fixes")
    if not fix or fix.get("_applied"):
        return
    import jieba_fast

    # jieba joins some words whose characters then get the reduplication neutral tone (银行行长 -> hang5).
    # Splitting them keeps each part's own tones. Only the Mandarin cleaner uses jieba.
    for word in fix.get("split_words", []):
        jieba_fast.del_word(word)
    for word in fix.get("add_words", []):
        jieba_fast.add_word(word)
    fix["_applied"] = True


def prepare(text: str, branch: dict) -> str:
    """Turn the branch's hooks on (and every other branch's off) and return its normalized text."""
    _active.clear()
    _active["en_destress"] = bool(branch.get("en_destress"))
    if branch.get("en_abbreviations"):
        text = re.sub(r"(?<=\d)\s?\b([aApP])\.?[mM]\.", _meridiem, text)
        for pat, rep in ABBREVIATIONS:
            text = re.sub(pat, rep, text)
        text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _clock, text)
    _apply_zh(branch)
    return text
