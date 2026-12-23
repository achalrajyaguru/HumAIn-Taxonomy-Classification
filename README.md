# HumAIn: Taxonomy Classification

Given a question's title and body, predict the tags it should be filed under, the way a librarian assigns subject headings.

**Try it:** https://achalrajyaguru.github.io/HumAIn-Taxonomy-Classification/

![The demo with a Keras overfitting question typed in and five predicted tags](docs/demo.png)

I first built this in December 2020 for TCS HumAIn, while I was a student at Charotar University of Science and Technology. In 2026 I went back to it, found the results I'd claimed didn't hold up, and rebuilt it so the numbers can be checked and anyone can rerun it.

## The 2020 version

The original work is kept as it was in [`notebooks/2020-taxonomy-classification.ipynb`](notebooks/2020-taxonomy-classification.ipynb), with the slides in [`docs/2020-slides.pdf`](docs/2020-slides.pdf).

- **Data:** Kaggle's StackOverflow tag-prediction file, 6,034,196 questions. I loaded it into SQLite and dropped 1,827,881 duplicates (30%). That left 42,048 distinct tags.
- **Cleaning:** removed code blocks and HTML, lowercased, removed stop words, applied Snowball stemming, and repeated the title three times so it counted for more than the body.
- **Model:** TF-IDF over 1 to 3-grams, then one-vs-rest logistic regression with one classifier per tag (the "binary relevance" method).
- **Best result:** 500 tags on 500k questions gave micro-F1 **0.486**, with precision 0.72 and recall 0.37. All tags were exactly right on 25% of questions.

The README used to say "more than 94% accuracy". Nothing in the notebook supports that, so I took it out.

Rereading the notebook, I also found problems:

- **Duplicates could leak across the split.** I deduplicated on title + body + tags. The same question with a different tag list survived as two rows, and could land in both train and test.
- **The split wasn't random.** The test set was the last 20% of the first 500k rows in file order, not a random sample.
- **No baseline.** There was nothing to compare 0.486 against.
- **It no longer ran.** It used `sklearn.externals.joblib`, `loss='log'` and `get_feature_names`, all since removed from scikit-learn. It also called functions it never defined (`create_database_table`) and `datetime.now()` with only `import datetime as dt`.
- **The data can't be shared.** The Kaggle file needs a login and its licence doesn't allow redistribution.

## The rebuild

```mermaid
flowchart LR
    A[archive.org<br/>Stack Exchange dump] -->|bsdtar| B[Posts.xml]
    B -->|iterparse| C[questions<br/>title, body, tags]
    C --> D[drop duplicates<br/>title + body]
    D --> E[top 100 tags]
    E --> F[seeded random split<br/>70 / 10 / 20]
    F --> G[clean text<br/>same steps as 2020]
    G --> H[TF-IDF 1-2 grams]
    H --> I[L1 logistic regression<br/>one per tag]
    I -->|C and threshold<br/>picked on validation| J[reports/metrics.json]
    I --> K[site/model.json]
```

The changes, in order of how much they matter:

1. **Open data.** The [Stack Exchange data dumps](https://archive.org/details/stackexchange) are CC BY-SA, so anyone can download them. I used the April 2024 dump of [Data Science Stack Exchange](https://datascience.stackexchange.com): 36,775 questions, 702 tags, and 89 MB to download instead of several GB. Any other site works with `--site`.
2. **Duplicates removed before splitting**, keyed on title + body only. Then a seeded random split. (This site has hardly any duplicates, only 3, but the code no longer depends on that.)
3. **Settings picked on a validation slice**, never on the test set. These are the regularisation strength C and the probability cutoff for assigning a tag.
4. **Two baselines on every run.** One gives every question the single most common tag. The other is the 2020 setup itself (SGD, L1, 0.5 cutoff), retrained on the same split.
5. **L1 instead of L2.** L1 sets most weights to zero, which shrinks the model from 100 MB to 1.6 MB and makes it small enough for a web page. It also scored slightly better.
6. **At most five tags per question**, the same limit Stack Exchange has.

## Results

On 7,049 held-out questions, predicting the 100 most common tags (96% of questions have at least one of them):

| Model | Micro-F1 | Precision | Recall | Exact match |
|---|---|---|---|---|
| Most common tag for everyone | 0.18 | 0.33 | 0.13 | 2.5% |
| 2020 setup (SGD, L1, cutoff 0.5) | 0.49 | 0.66 | 0.38 | 12% |
| **L1 logistic regression, tuned** | **0.54** | **0.54** | **0.53** | 10% |

Two things to keep in mind when reading this table:

- **It can't be compared directly with the 2020 numbers.** It's a different site with a different number of tags. The fair comparison is row 2 against row 3: same data, same split.
- **Tuning the cutoff trades precision for recall.** It brings recall from 0.38 up to 0.53 at the cost of some precision, which gives a better micro-F1. Exact match drops a little, because guessing more tags gives more chances to include a wrong one.

Some things I tried that made little or no difference:

| Change | Micro-F1 |
|---|---|
| Snowball stemming off | 0.521 vs 0.522 with it |
| L2 with 20k features instead of 60k | 0.529 vs 0.532 |
| L1 with C = 0.5 / 1 / 1.5 / 2 / 3 / 4 / 8 | 0.523 / 0.532 / 0.537 / **0.538** / 0.531 / 0.522 / 0.505 |

I kept stemming because the browser stemmer already matches Python's exactly, so it costs nothing. I ran the C sweep while exploring; the training script picks C on the validation slice, and it chose 2 on its own.

## The demo

The page runs the model in your browser, with no server. [`site/tagger.js`](site/tagger.js) redoes each Python step in JavaScript: the same tokens, Snowball stems, TF-IDF weighting and sigmoid.

```mermaid
sequenceDiagram
    participant U as You
    participant P as Page
    participant T as tagger.js
    U->>P: type a title and question
    P->>T: predict(title, body)
    T->>T: strip code and HTML, stem, title x3
    T->>T: TF-IDF vector (model.json vocab and idf)
    T->>T: one sigmoid per tag
    T-->>P: up to 5 tags, plus the words behind each
    P-->>U: subject headings with confidence
```

It only works if JavaScript reproduces Python exactly, so I checked that:

- **Stemmer:** the stemmer is the English part of [snowball-stemmers](https://github.com/mazko/jssnowball) (ISC licence). It gives the same output as Python's `snowballstemmer` on all 234,456 words in `/usr/share/dict/words`.
- **Real questions:** on 300 real held-out questions, the browser picks the same tags as scikit-learn every time, with probabilities within 0.0000025.
- **In CI:** `tests/test_export.py` repeats this check with node on every push.

The drawer holds eight questions the model never saw. Picking one shows which of its real tags the model found or missed.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest

pytest -q                                  # 12 tests on made-up posts, no download needed
python -m tagger.train --tags 100          # downloads the dump, trains, writes reports/metrics.json
python -m tagger.train --tags 100 --demo site   # also rebuilds the demo's model and examples
python -m http.server -d site 8000         # then open http://localhost:8000
```

You'll need `bsdtar` to extract the `.7z`. macOS has it built in; on Ubuntu run `apt install libarchive-tools`.

```
tagger/
  data.py     download the dump, stream questions out of Posts.xml
  text.py     cleaning: code and HTML out, stop words, stems, title x3
  train.py    split, baselines, L1 logistic regression, metrics
  export.py   model -> JSON for the browser
site/         the demo (static, deployed to GitHub Pages)
tests/        pytest, including the Python vs JavaScript check
notebooks/    the 2020 notebook, unchanged
```

## What I'd do next

- **Rare tags.** Only the top 100 tags are predicted. Covering more would mean either a much bigger model file or a model that shares information between related tags.
- **Code blocks.** These are thrown away, as in 2020, but they're a strong signal: `import torch` says `pytorch`.
- **A bigger site.** Running on Stats or Software Engineering Stack Exchange would show whether the gap over the 2020 setup holds up with more data.

## Credits

The original project was built for TCS HumAIn 2020 while I was at Charotar University of Science and Technology, Gujarat. Questions and tags come from the Stack Exchange data dump, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
