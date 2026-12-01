# Progress log

What we tried, what happened, and what went wrong, in the order it happened.
Numbers are on the test set unless stated.

## 2026-11-12: first working version (checkpoint 1)

**Dataset exploration**
- Problem: the dataset named in our proposal, `datadrivenscience/movie-genre-prediction`,
  is no longer public (the download returns "not found"). We use the mirror
  `rishiraj/movie-genre-prediction`, which has the same files.
- Problem: the official test split has no real labels. All 36,000 rows say "action".
  We made our own 80/10/10 split from the labelled 54,000 rows.
- Observation: 54,000 rows, exactly 5,400 per genre, but only 46,344 different movies.
  6,678 movies (14%) appear once per genre with the same title and synopsis.
- Consequence: a model gives one answer per text, so the best possible single-label
  accuracy is 85.8%. We split by movie so a repeated movie is never in both training
  and test (`core/data.py`).

**Baseline**: TF-IDF + logistic regression
- C tried at 0.1, 0.3, 1, 3, 10 on validation. C = 1 was best.
- Test accuracy 39.6%, macro F1 0.386. Random guessing: 10.4%.

**DistilBERT**, on an Apple M1 Pro laptop
- Test accuracy 42.6%, macro F1 0.416.
- Validation accuracy per epoch: 42.6%, 43.3%, 42.8%. Validation loss rose in epoch 3
  while training loss kept falling, so it starts overfitting after epoch 2.
- Mistake: the third epoch took 98 minutes instead of about 6 because the laptop went to
  sleep. Later runs keep it awake.
- Observation: thriller is the hardest genre (F1 0.22). DistilBERT labels only 18% of
  thriller rows as thriller and sends the rest mostly to horror, mystery and crime.

## 2026-11-19: first report submitted, instructor feedback

The comments we had to answer:
1. Expand the abbreviations.
2. "Is it exactly balanced? If it is exactly balanced, this does not make sense."
3. Explain how TF-IDF works.
4. Use a graph to show the choice of C.
5. Explain the DistilBERT architecture and how it gets to 66 million parameters.
6. Try an encoder-decoder model. Will that improve accuracy?

**The "balanced" comment.** Our wording was the problem, not the numbers. The dataset is
balanced by row count (5,400 rows per genre), but the rows are not separate movies:
the genres share movies. We rechecked every dataset number in the report against the
raw data; all were right. Two sentences said more than the data supports:
- "spread evenly / exactly 5,400 per genre" read as "clean, balanced classes".
- "no test synopsis is seen in training" was slightly too strong. We group by
  title + synopsis, and a few movies appear under different titles with the same
  synopsis, so 40 of the 5,403 test rows (0.7%) share a synopsis with a training row.
  It does not change the result (42.6% with those rows, 42.7% without).

## 2026-12-01: second round of experiments

### Answers to the feedback
- TF-IDF: 128,659 words and two-word phrases in the training vocabulary.
  IDF = ln((1 + N) / (1 + n)) + 1. "young" is in 4,893 of 43,197 synopses (IDF 3.2),
  "zombie" in 199 (IDF 6.4). Our logistic regression uses an L2 penalty (the default).
- C graph (`core/tfidf.py`, figure in the report): training accuracy climbs from 47.6% to
  85.5% as C grows, while validation peaks at 39.0% (C = 1) and falls to 36.1%. At C = 10
  the model has memorised almost everything that can be memorised (ceiling 85.8%).
- DistilBERT parameters, counted from the model: word embeddings 23.4 M, position
  embeddings 0.4 M, six layers of 7.09 M each = 42.5 M, encoder total 66.4 M. Our
  classification head adds 0.6 M, so the model we train has 67.0 M.

### Multi-label, first try (laptop)
Idea: stop telling the model that the same synopsis is horror in one row and thriller
in another. Merge the repeated rows: one row per movie with a set of genres, and the
model answers ten yes/no questions.
- Result: the top guess did not improve. Baseline 46.2% -> 46.1%, DistilBERT 49.7% -> 50.1%
  (top guess is one of the movie's genres, per movie).
- Failed attempt: the standard 0.5 cut-off for "yes". With it the baseline predicts no
  genre at all for 80% of movies and DistilBERT for 44%. Each genre is a "yes" for only
  about 12% of movies, so the models are rarely above 50% sure. We now pick the cut-off
  on validation (0.15 to 0.3) and always keep at least the top genre.
- Correction to the first report: its "any listed genre" score (48.9% baseline, 52.4%
  DistilBERT) counted a multi-genre movie once per genre, which favours easy cases.
  Counted once per movie the numbers are 46.2% and 49.7%.

### Why the scores stay in the 40s
We read a random sample of thriller movies DistilBERT got "wrong":
- Many answers were reasonable. A film about a police team in an alien invasion is
  listed only as thriller; DistilBERT said sci-fi.
- Some synopses carry no information: "The plot is unknown at this time.", or text cut
  off with "See full synopsis »".
- Of 393 test movies listed only as thriller, DistilBERT got 311 wrong.

### Finding: the labels are incomplete (`core/full_labels.py`)
- 99% of our synopses appear word for word in a larger IMDb dataset,
  `jquigl/imdb-genres` (297,821 rows), which lists every genre IMDb gives a title.
- Matching on title + synopsis recovers the full genre list for 95% of our movies
  (4,400 of 4,635 test movies).
- Among our 10 genres, a test movie has 1.91 genres on average, not 1.17.
  56% have two or more, not 15%.
- 11% of our original labels are not in IMDb's own genre list for that movie
  (about 20% for thriller, sci-fi and fantasy).
- Same DistilBERT, no retraining: its top guess is right 49.8% of the time against our
  labels and 68.1% against the full labels. Chance rises too, from 11.7% to 19.1%.

### GPU runs (`core/train.py`, `core/t5.py`)
We rented an RTX 5090 for about 1 hour 20 minutes: 21 runs, up to five at a time.
Every run saves ten probabilities per test movie; `core/summarize.py` scores them all
with the same code.

| Model | Trained on | Accuracy (original labels) | Top guess right (full labels) |
|---|---|---|---|
| TF-IDF + logistic regression | original | 39.6% | 64.2% |
| T5-small, DistilBERT's settings | original | 35.5% | 58.9% |
| T5-small, lr 1e-3, 3 seeds | original | 40.2% ± 0.3 | 64.3% ± 0.2 |
| T5-base, lr 1e-4 | original | 42.3% | 68.0% |
| DistilBERT, 3 seeds | original | 42.8% ± 0.2 | 68.1% ± 0.2 |
| BERT-base | original | 43.5% | 69.5% |
| DistilBERT multi-label, 3 seeds | original, merged | 42.7% ± 0.3 | 68.2% ± 0.4 |
| DistilBERT multi-label, 3 seeds | full labels | 42.6% ± 0.4 | 71.1% ± 0.4 |
| DistilBERT multi-label | full labels, 162,648 movies | 42.5% | 72.2% |
| TF-IDF multi-label | full labels | 38.1% | 65.7% |
| TF-IDF multi-label | full labels, 162,648 movies | 38.2% | 67.5% |

What we learned:
- The laptop result reproduces on the GPU: DistilBERT 42.6% then, 42.7% now (same seed).
- Encoder-decoder (T5) does not improve accuracy. T5-small is 2.6 points below
  DistilBERT at about the same size. T5-base (3.3 times the parameters) gets close but
  does not pass it. Only about 35 M of T5-small's 60.5 M parameters are embeddings and
  encoder; the other 25 M are the decoder.
- Learning rate is not the limit: DistilBERT scores 42.7% at 2e-5, 3e-5 and 5e-5.
- Model size is not the limit: 1.3 M to 223 M parameters moves accuracy from 39.6% to 43.5%.
- Multi-label on the original labels gives nothing (68.2% against 68.1%).
- Full labels give +3.0 points (71.1%), more than doubling the model size did.
- 4.4 times more training movies give +1.1 more (72.2%). One run, and it was still
  improving at its last epoch.
- Accuracy against the original labels does not move through any of this (42.5% to
  42.8%). That metric is capped by the answer key.

Failed attempts and problems in this round:
- T5 with DistilBERT's exact settings (lr 3e-5, 3 epochs): 35.5%, below the baseline.
  It needed a learning rate 3 to 30 times higher and 5 epochs to reach about 40%.
- T5-small learning rates 1e-4 and 1e-3 tied exactly on validation (40.3%). We used 1e-3
  for the repeat runs because it got there in fewer epochs.
- T5-base overfits quickly: best at epoch 2 of 5 for both learning rates.
- One run crashed with "CUDA out of memory" at start because five jobs were on the card
  at once. The queue script waited and retried it; it completed on the second attempt.
- The first import of PyTorch on the rented machine took several minutes, which looked
  like a hang.
- The baseline is not perfectly repeatable at high C: validation accuracy at C = 3 came
  out as 38.0% in one run and 38.1% in another. The chosen C = 1 gave 39.0% every time.

Still open:
- BERT-base, T5-base and the large-data run are single runs (no ± yet).
- The full labels only cover our 10 genres. IMDb also lists drama, comedy and others.
- The 5% of movies we could not match are left out of the full-label score.
- Empty synopses ("The plot is unknown at this time.") are still in the data.
