"""Question cleaning, following the 2020 notebook's steps.

1. Drop code blocks (the notebook kept them aside and never used them)
2. Strip HTML tags and entities
3. Lowercase and keep word-like tokens
4. Remove stop words and single letters, except "c" and "r" (languages)
5. Stem with the Snowball English stemmer
6. Repeat the title three times so it outweighs the body (notebook 2.5)
"""
from __future__ import annotations

import html
import re
from functools import lru_cache

import snowballstemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# The notebook used NLTK's list, which needs a separate download; scikit-learn's
# built-in list does the same job without one.
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)
KEEP_SHORT = {"c", "r"}
TITLE_WEIGHT = 3

_code = re.compile(r"<pre[^>]*>.*?</pre>|<code>.*?</code>", re.S | re.I)
_tags = re.compile(r"<[^>]+>")
_token = re.compile(r"[a-z][a-z0-9+#]*")
_stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    return _stemmer.stemWord(word)


def tokens(text: str) -> list[str]:
    text = html.unescape(_tags.sub(" ", _code.sub(" ", text or ""))).lower()
    out = []
    for w in _token.findall(text):
        if w in STOP_WORDS or (len(w) == 1 and w not in KEEP_SHORT):
            continue
        out.append(stem(w))
    return out


def clean(title: str, body: str) -> str:
    """One string per question, ready for TfidfVectorizer(analyzer=str.split)."""
    t = tokens(title)
    return " ".join(t * TITLE_WEIGHT + tokens(body))
