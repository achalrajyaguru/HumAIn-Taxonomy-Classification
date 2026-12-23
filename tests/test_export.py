import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tagger import data, export, text, train

SITE = Path(__file__).resolve().parents[1] / "site"

CHECK = """
const fs = require('fs')
const Tagger = require(process.argv[2])
const tagger = Tagger.create(JSON.parse(fs.readFileSync(process.argv[3], 'utf8')))
const qs = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'))
const out = qs.map(([title, body]) => {
  const r = tagger.predict(title, body)
  return { tokens: tagger.tokens(title + ' ' + body), tags: r.tags.map((t) => t.tag),
           p: Object.fromEntries(r.ranked.map((t) => [t.tag, t.p])) }
})
process.stdout.write(JSON.stringify(out))
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_browser_predictions_match_scikit_learn(posts_xml, tmp_path):
    rows = list(data.parse_posts(posts_xml))
    report = train.run(rows, n_tags=4)
    vec, clf, tags, threshold, test = report["_objects"]
    model_path = tmp_path / "model.json"
    export.write(export.to_json(vec, clf, tags, threshold, digits=8), model_path)

    questions = [[r["title"], r["body"]] for r in test[:40]]
    questions.append(["Is &lt;b&gt;pandas&lt;/b&gt; the R dplyr of Python?", "<p>Running c++ and C# code</p>"])
    (tmp_path / "q.json").write_text(json.dumps(questions))
    (tmp_path / "check.js").write_text(CHECK)
    out = json.loads(subprocess.run(
        ["node", str(tmp_path / "check.js"), str(SITE / "tagger.js"), str(model_path), str(tmp_path / "q.json")],
        check=True, capture_output=True, text=True).stdout)

    X = vec.transform([text.clean(t, b) for t, b in questions])
    proba = clf.predict_proba(X)
    chosen = train.decide(proba, threshold)
    for i, (title, body) in enumerate(questions):
        assert out[i]["tokens"] == text.tokens(title + " " + body)
        js = np.array([out[i]["p"][t] for t in tags])
        assert np.allclose(js, proba[i], atol=1e-5), (title, js, proba[i])
        assert sorted(out[i]["tags"]) == sorted(t for t, c in zip(tags, chosen[i]) if c)
