from tagger import data, train


def test_dedupe_keeps_one_copy():
    rows = [{"title": "A", "body": "x"}, {"title": "a ", "body": "x"}, {"title": "A", "body": "y"}]
    assert len(train.dedupe(rows)) == 2


def test_split_has_no_overlap():
    rows = [{"id": i} for i in range(100)]
    tr, va, te = train.split(rows)
    ids = [{r["id"] for r in part} for part in (tr, va, te)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == 100


def test_end_to_end_beats_the_baseline(posts_xml):
    report = train.run(list(data.parse_posts(posts_xml)), n_tags=4)
    models = report["models"]
    model = models["logistic regression, tuned threshold"]
    assert model["micro_f1"] > models["baseline: most common tag"]["micro_f1"] + 0.3
    assert model["micro_f1"] > 0.8
    assert 0.05 <= model["threshold"] <= 0.65
