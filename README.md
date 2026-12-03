# Movie genre prediction

Predict a movie's genre from its title and a short synopsis. Ten genres:
action, adventure, crime, family, fantasy, horror, mystery, romance, sci-fi, thriller.

- **Notebook:** [`movie_genre_prediction.ipynb`](movie_genre_prediction.ipynb), a walk through the whole project.
  [Open it in Google Colab](https://colab.research.google.com/github/Felixnsg/movie-genre-prediction-rah/blob/main/movie_genre_prediction.ipynb).
- **Progress log**, including what failed: [`LOG.md`](LOG.md)
- **Final scores of every run:** [`results/final_results.csv`](results/final_results.csv)

## Results (test set)

Top guess = the model's most likely genre is one of the movie's genres on the full IMDb
labels (random guessing: 19.1%). ± is the spread over three seeds.

| Model | Accuracy, original labels | Top guess, trained on original labels | on full labels | on full labels + large dataset |
|---|---|---|---|---|
| TF-IDF + logistic regression | 39.6% | 64.2% | 65.7% | 67.5% |
| T5-small | 40.2% ± 0.3 | 64.3% ± 0.2 | not run | not run |
| T5-base | 42.5% ± 0.1 | 67.9% ± 0.1 | not run | not run |
| DistilBERT | 42.8% ± 0.2 | 68.1% ± 0.2 | 71.1% ± 0.4 | 72.2% ± 0.1 |
| BERT-base | 43.8% ± 0.2 | 69.5% ± 0.2 | 71.9% ± 0.1 | 73.0% |
| RoBERTa-base | 43.5% | 69.6% | 71.5% | 73.2% |
| RoBERTa-large | 44.4% | 70.5% | 73.5% | **74.8%** |

## Code (in `core/`)

| File | What it does |
|---|---|
| `data.py` | Loads the dataset and splits it 80/10/10, grouped by movie |
| `full_labels.py` | Gets each movie's full list of genres from a larger IMDb dataset |
| `tfidf.py` | Baseline: TF-IDF + logistic regression |
| `train.py` | Fine-tunes DistilBERT, BERT or RoBERTa |
| `t5.py` | Fine-tunes T5, an encoder-decoder model |
| `summarize.py`, `scoring.py` | Score every model the same way |

## Run

```bash
uv sync
uv run python core/tfidf.py --task single
uv run python core/train.py --task multi_full --name my_run
uv run python core/t5.py --lr 1e-3 --name my_t5_run
uv run python core/summarize.py
```

`--task` chooses the training data: `single` (original labels), `multi_full` (full IMDb
labels) or `multi_big` (full labels, larger dataset).
