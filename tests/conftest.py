import random
from xml.sax.saxutils import quoteattr

import pytest

# Made-up questions in four topics, each with its own vocabulary, so a small
# model has something real to learn. Nothing here comes from Stack Exchange.
TOPICS = {
    "python": ["pandas dataframe", "numpy array", "import module", "python list comprehension", "pip install"],
    "r": ["ggplot2 plot", "dplyr mutate", "tidyverse", "r data frame", "cran package"],
    "sql": ["join tables", "select query", "group by", "postgres index", "primary key"],
    "statistics": ["p value", "hypothesis test", "confidence interval", "variance", "bayesian prior"],
}


def make_posts(n=240, seed=1):
    rnd = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        tags = rnd.sample(sorted(TOPICS), k=rnd.choice([1, 1, 2]))
        words = [w for t in tags for w in rnd.sample(TOPICS[t], 2)]
        title = f"How do I use {words[0]} with {words[-1]}?"
        body = f"<p>I tried {' and '.join(words)} but it fails.</p><pre><code>x = 1  # code is ignored</code></pre>"
        rows.append((i, title, body, tags))
    return rows


@pytest.fixture
def posts_xml(tmp_path):
    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<posts>"]
    for i, title, body, tags in make_posts():
        lines.append(
            f'  <row Id="{i}" PostTypeId="1" CreationDate="2024-01-01T00:00:00" Title={quoteattr(title)} '
            f'Body={quoteattr(body)} Tags={quoteattr("|" + "|".join(tags) + "|")} />'
        )
        # An answer: has no title or tags and must be skipped.
        lines.append(f'  <row Id="{10000 + i}" PostTypeId="2" ParentId="{i}" Body="&lt;p&gt;answer&lt;/p&gt;" />')
    lines.append("</posts>")
    path = tmp_path / "Posts.xml"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
