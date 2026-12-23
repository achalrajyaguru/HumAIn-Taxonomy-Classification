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


def test_decide_keeps_one_to_five_tags():
    import numpy as np
    proba = np.array([[0.1, 0.2, 0.05, 0, 0, 0, 0], [0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45]])
    pred = train.decide(proba, threshold=0.3)
    assert pred[0].tolist() == [0, 1, 0, 0, 0, 0, 0]  # nothing passes, best one kept
    assert pred[1].sum() == 5 and pred[1][:5].all()
