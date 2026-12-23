from tagger import data


def test_both_tag_formats():
    assert data.split_tags("|python|pandas|") == ["python", "pandas"]
    assert data.split_tags("<python><machine-learning>") == ["python", "machine-learning"]
    assert data.split_tags("") == []


def test_only_questions_are_parsed(posts_xml):
    rows = list(data.parse_posts(posts_xml))
    assert len(rows) == 240
    assert all(r["title"] and r["tags"] for r in rows)
    assert all(r["id"] < 10000 for r in rows)


def test_jsonl_round_trip(posts_xml, tmp_path):
    path = tmp_path / "q.jsonl.gz"
    assert data.write_jsonl(data.parse_posts(posts_xml), path) == 240
    assert data.read_jsonl(path)[0]["tags"]
