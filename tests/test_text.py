from tagger import text


def test_code_and_html_are_dropped():
    out = text.tokens("<p>Training a <b>model</b></p><pre><code>import torch</code></pre> &amp; more")
    assert "torch" not in out
    assert "b" not in out and "p" not in out
    assert out == ["train", "model"]


def test_stop_words_go_but_c_and_r_stay():
    assert text.tokens("How do I use R with C and a list") == ["use", "r", "c", "list"]


def test_symbols_inside_names_survive():
    assert text.tokens("c++ and c# questions") == ["c++", "c#", "question"]


def test_title_counts_three_times():
    assert text.clean("Neural network", "<p>layers</p>").split() == ["neural", "network"] * 3 + ["layer"]
