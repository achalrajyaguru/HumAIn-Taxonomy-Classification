"""Train and evaluate the tagger.

    python -m tagger.train                       # download, clean, train, report
    python -m tagger.train --site stats.stackexchange.com --tags 200

Same family of model as 2020 (binary relevance: one logistic regression per
tag over TF-IDF n-grams), with the evaluation fixed:

- duplicates are dropped *before* splitting, so no test question was seen in
  training (the 2020 split could put the same question on both sides)
- the split is random with a fixed seed (2020 took the first 80% of rows)
- the decision threshold is tuned on a validation slice, not left at 0.5
- every run is compared against simple baselines, so the numbers mean something
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from . import data, text

SEED = 295


def dedupe(rows: list[dict]) -> list[dict]:
    """Keep one copy of each (title, body). The 2020 data was 30% duplicates."""
    seen, out = set(), []
    for r in rows:
        key = (r["title"].strip().lower(), r["body"].strip())
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def top_tags(rows: list[dict], k: int) -> list[str]:
    counts = Counter(t for r in rows for t in r["tags"])
    return [t for t, _ in counts.most_common(k)]


def split(rows: list[dict], test=0.2, val=0.1, seed=SEED):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_test, n_val = int(len(rows) * test), int(len(rows) * val)
    return rows[n_test + n_val :], rows[n_test : n_test + n_val], rows[:n_test]


def scores(y_true, y_pred) -> dict:
    return {
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "exact_match": round(float((y_true != y_pred).sum(axis=1).__eq__(0).mean()), 4),
    }


MAX_TAGS = 5  # Stack Exchange allows at most five tags per question


def decide(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Tags above the threshold, at least the best one, at most MAX_TAGS."""
    order = np.argsort(-proba, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(proba.shape[1])[None, :].repeat(len(proba), 0), axis=1)
    return ((ranks == 0) | ((proba >= threshold) & (ranks < MAX_TAGS))).astype(int)


def best_threshold(proba, y) -> float:
    grid = np.round(np.arange(0.05, 0.65, 0.025), 3)
    return float(max(grid, key=lambda t: f1_score(y, decide(proba, t), average="micro", zero_division=0)))


def vectorizer(ngrams=(1, 2), min_df=2, max_features=60_000) -> TfidfVectorizer:
    # Input is already cleaned and space-separated (see text.clean).
    return TfidfVectorizer(analyzer="word", tokenizer=str.split, preprocessor=None, lowercase=False,
                           token_pattern=None, ngram_range=ngrams, min_df=min_df,
                           max_features=max_features, sublinear_tf=True, dtype=np.float32)


def run(rows: list[dict], n_tags: int, out_dir: Path | None = None, Cs=(1.0, 2.0, 4.0)) -> dict:
    total = len(rows)
    rows = dedupe(rows)
    unique = len(rows)
    tags = top_tags(rows, n_tags)
    keep = set(tags)
    for r in rows:
        r["kept"] = [t for t in r["tags"] if t in keep]
    covered = sum(bool(r["kept"]) for r in rows) / len(rows)
    rows = [r for r in rows if r["kept"]]
    train, val, test = split(rows)

    mlb = MultiLabelBinarizer(classes=tags)
    y = {name: mlb.fit_transform([r["kept"] for r in part]) for name, part in (("train", train), ("val", val), ("test", test))}
    docs = {name: [text.clean(r["title"], r["body"]) for r in part] for name, part in (("train", train), ("val", val), ("test", test))}

    vec = vectorizer()
    X = {"train": vec.fit_transform(docs["train"])}
    X["val"], X["test"] = vec.transform(docs["val"]), vec.transform(docs["test"])

    report = {
        "questions": total,
        "duplicates_removed": total - unique,
        "questions_used": len(rows),
        "tags_used": len(tags),
        "questions_with_a_kept_tag": round(covered, 4),
        "train": len(train), "val": len(val), "test": len(test),
        "avg_tags_per_question": round(float(y["test"].sum(axis=1).mean()), 3),
        "models": {},
    }

    # Baseline 1: everyone gets the single most common tag.
    most_common = np.zeros_like(y["test"])
    most_common[:, 0] = 1
    report["models"]["baseline: most common tag"] = scores(y["test"], most_common)

    # Baseline 2: the 2020 notebook's setup (SGD logistic loss, L1, 0.5 cutoff).
    sgd = OneVsRestClassifier(SGDClassifier(loss="log_loss", alpha=1e-5, penalty="l1", random_state=SEED), n_jobs=-1)
    sgd.fit(X["train"], y["train"])
    report["models"]["2020 setup: SGD, L1, threshold 0.5"] = scores(y["test"], sgd.predict(X["test"]))

    # The model: L1 logistic regression per tag. L1 zeroes most weights, which
    # keeps the browser model small (~0.5 MB instead of ~100 MB for L2) and
    # scored slightly better too. C and the threshold are picked on the
    # validation slice; the test slice is only used for the final numbers.
    best = None
    for c in Cs:
        clf = OneVsRestClassifier(LogisticRegression(C=c, penalty="l1", solver="liblinear", max_iter=1000), n_jobs=-1)
        clf.fit(X["train"], y["train"])
        proba = clf.predict_proba(X["val"])
        th = best_threshold(proba, y["val"])
        f = f1_score(y["val"], decide(proba, th), average="micro", zero_division=0)
        if best is None or f > best[0]:
            best = (f, c, th, clf)
    _, C, threshold, clf = best
    report["models"]["logistic regression, tuned threshold"] = {
        **scores(y["test"], decide(clf.predict_proba(X["test"]), threshold)),
        "threshold": threshold,
        "C": C,
    }

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        import joblib
        joblib.dump({"vectorizer": vec, "model": clf, "tags": tags, "threshold": threshold}, out_dir / "tagger.joblib")
    report["_objects"] = (vec, clf, tags, threshold, test)
    return report


def plain(body: str) -> str:
    """Question body as readable text for the demo, without code blocks."""
    body = text._code.sub("\n", body)
    body = re.sub(r"</p>|<br\s*/?>|</li>", "\n", body, flags=re.I)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(text._tags.sub("", body))).strip()


def write_demo(out: Path, site: str, vec, clf, tags, threshold, test, report, n_examples=8):
    """Model, a few held-out questions to try, and the numbers, for site/."""
    from . import export

    size = export.write(export.to_json(vec, clf, tags, threshold, {"source": site}), out / "model.json")
    # Held-out questions only: the model never saw these. Spread over the top
    # tags so the examples aren't all "machine-learning". Content is CC BY-SA,
    # so each one links back to the original question.
    picked, seen = [], set()
    for r in sorted(test, key=lambda r: -len(r["kept"])):
        lead = r["kept"][0]
        if lead in seen or len(r["body"]) > 2500 or len(picked) >= n_examples:
            continue
        seen.add(lead)
        picked.append({"id": r["id"], "title": r["title"], "body": plain(r["body"]), "tags": r["tags"],
                       "url": f"https://{site}/q/{r['id']}"})
    (out / "examples.json").write_text(json.dumps(picked, indent=1, ensure_ascii=False) + "\n")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"demo model {size / 1e6:.2f} MB, {len(picked)} examples -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default=data.DEFAULT_SITE)
    ap.add_argument("--tags", type=int, default=100, help="how many of the most common tags to predict")
    ap.add_argument("--questions", type=Path, help="use an existing questions .jsonl.gz instead of downloading")
    ap.add_argument("--demo", type=Path, help="also write the browser demo's model, examples and metrics here (e.g. site/)")
    args = ap.parse_args(argv)

    path = args.questions or Path(f"data/{args.site}.questions.jsonl.gz")
    if not path.exists():
        posts = data.extract_posts(data.download(args.site))
        print(f"{data.write_jsonl(data.parse_posts(posts), path)} questions -> {path}")
    rows = data.read_jsonl(path)
    report = run(rows, args.tags, out_dir=Path("models"))
    vec, clf, tags, threshold, test = report.pop("_objects")
    report["site"] = args.site
    if args.demo:
        write_demo(args.demo, args.site, vec, clf, tags, threshold, test, report)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
