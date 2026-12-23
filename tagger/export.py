"""Export a trained tagger to one JSON file the browser demo can run.

Holds everything needed to reproduce the Python predictions in JavaScript:
the stop words, the vocabulary with IDF weights, each tag's non-zero
coefficients and intercept, and the decision threshold. site/tagger.js
implements the same steps, and tests/test_export.py checks that node gives
the same probabilities as scikit-learn.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import text
from .train import MAX_TAGS


def to_json(vec, clf, tags, threshold, extra: dict | None = None, digits: int = 5) -> dict:
    coef = np.vstack([e.coef_.ravel() for e in clf.estimators_])
    # The full vocabulary ships even though L1 leaves most terms with no
    # weight: every term still counts toward the vector's length (TF-IDF is
    # L2-normalised), so dropping them would change the probabilities.
    vocab = vec.get_feature_names_out().tolist()
    intercept = [float(e.intercept_[0]) for e in clf.estimators_]
    weights = []
    for row in coef:
        nz = np.flatnonzero(np.abs(row) > 10 ** -digits)
        weights.append([[int(i), round(float(row[i]), digits)] for i in nz])
    return {
        "format": 1,
        "tags": tags,
        "threshold": threshold,
        "max_tags": MAX_TAGS,
        "title_weight": text.TITLE_WEIGHT,
        "keep_short": sorted(text.KEEP_SHORT),
        "stop_words": sorted(text.STOP_WORDS),
        "ngram_range": list(vec.ngram_range),
        "vocab": vocab,
        "idf": [round(float(x), digits) for x in vec.idf_],
        "intercept": [round(x, digits) for x in intercept],
        "weights": weights,
        **(extra or {}),
    }


def write(model: dict, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(model, separators=(",", ":"), ensure_ascii=False)
    path.write_text(raw, encoding="utf-8")
    return len(raw)
