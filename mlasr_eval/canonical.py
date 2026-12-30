"""Canonical form for comparing labels and ASR output (copy of malayalam-text-normaliser 0.2.0).

Default rules of `malayalam_normaliser.canonicalise` (keep in step with that package; the parity
test in tests/test_canonical.py fails if they drift):

  chillu_final  word-final consonant + virama + ZWJ (ണ ന ര ല ള ക) -> atomic chillu (U+0D7A-U+0D7F)
  joiners       remove remaining ZWJ / ZWNJ

The optional `chillu_plain` rule (ണ് -> ൺ) is not used here: it merges the copula ആണ് with ആൺ.
Not used by the leaderboard's headline numbers; it is an added view (see metrics.score(canonical=True)).
"""
from __future__ import annotations

import re
import unicodedata

VERSION = "0.2.0"

_MAL = r"ഀ-ൿ‌‍"
_WORD_END = rf"(?![{_MAL}])"
ATOMIC = {"ണ": "ൺ", "ന": "ൻ", "ര": "ർ",
          "ല": "ൽ", "ള": "ൾ", "ക": "ൿ"}
_CHILLU_FINAL_RE = re.compile(rf"([{''.join(ATOMIC)}])്‍+{_WORD_END}")
_JOINER_RE = re.compile(r"[‌‍]")


def canonical(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text))
    s = _CHILLU_FINAL_RE.sub(lambda m: ATOMIC[m.group(1)], s)
    s = _JOINER_RE.sub("", s)
    return unicodedata.normalize("NFC", s)
