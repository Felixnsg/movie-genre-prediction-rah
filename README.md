# Movie genre prediction

Predict a movie's genre from its title and a short synopsis. Ten genres:
action, adventure, crime, family, fantasy, horror, mystery, romance, sci-fi, thriller.

Progress log, including what failed: [`LOG.md`](LOG.md)

## Code (in `core/`)

| File | What it does |
|---|---|
| `data.py` | Loads the dataset and splits it 80/10/10, grouped by movie |
| `full_labels.py` | Gets each movie's full list of genres from a larger IMDb dataset |
| `tfidf.py` | Baseline: TF-IDF + logistic regression |
| `train.py` | Fine-tunes DistilBERT or BERT |
| `t5.py` | Fine-tunes T5, an encoder-decoder model |
| `summarize.py`, `scoring.py` | Score every model the same way |

## Run

```bash
uv sync
uv run python core/tfidf.py --task single
uv run python core/train.py --task single --name my_run
uv run python core/t5.py --lr 1e-3 --name my_t5_run
uv run python core/summarize.py
```

## What we tried so far

- TF-IDF + logistic regression baseline: 39.6% accuracy. Random guessing gets 10%.
- DistilBERT: 42.8%. Full-size BERT: 43.5%.
- T5, an encoder-decoder model: 40.2% (small) and 42.3% (base). It did not beat
  DistilBERT. Our first T5 attempt, using DistilBERT's settings, only got 35.5%.
- The dataset repeats a movie once for each of its genres, so we split by movie.
- The dataset's labels are incomplete. Scored against the full IMDb genre lists,
  DistilBERT's top guess is right 68% of the time, and 71% when trained on those lists.
