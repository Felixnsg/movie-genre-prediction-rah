"""Shared data loading + split, so every model is trained and scored on the same rows.

Two facts about this dataset shape the split (see explore.py):
  1. The official "test" split has no real labels (every row says "action"),
     so we carve our own validation/test sets out of the labelled train split.
  2. A movie with several genres appears once per genre (same title + synopsis,
     different label). We split BY MOVIE so the same synopsis can never be in
     both train and test.
"""
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit

DATASET = "rishiraj/movie-genre-prediction"  # mirror of datadrivenscience/movie-genre-prediction
SEED = 42
GENRES = ["action", "adventure", "crime", "family", "fantasy",
          "horror", "mystery", "romance", "scifi", "thriller"]


def load_splits():
    df = load_dataset(DATASET, split="train").to_pandas()
    df["text"] = df["movie_name"].str.strip() + ". " + df["synopsis"].str.strip()
    df["label"] = df["genre"].map(GENRES.index)
    # every genre this movie is listed under (used for the "any listed genre" metric)
    df["all_genres"] = df.groupby("text")["genre"].transform(lambda s: "|".join(sorted(set(s))))

    # 80% train, 10% validation, 10% test, grouped by movie
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, rest_idx = next(outer.split(df, groups=df["text"]))
    train, rest = df.iloc[train_idx], df.iloc[rest_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    val_idx, test_idx = next(inner.split(rest, groups=rest["text"]))
    val, test = rest.iloc[val_idx], rest.iloc[test_idx]

    assert not set(train["text"]) & set(val["text"])
    assert not set(train["text"]) & set(test["text"])
    assert not set(val["text"]) & set(test["text"])
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def label_ceiling(df: pd.DataFrame) -> float:
    """Best possible accuracy on df: a model gives one answer per movie, but a
    multi-genre movie has several rows with different 'correct' answers."""
    return df.groupby("text")["genre"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df)


def load_movie_splits():
    """Multi-label view of the SAME split: one row per movie instead of one row per
    (movie, genre). 'targets' is a list of ten 0/1 values, one per genre in GENRES.
    The movies in train/val/test are exactly those of load_splits(), so single-label
    and multi-label models are tested on the same movies."""
    out = []
    for part in load_splits():
        movies = part.drop_duplicates("text").reset_index(drop=True)
        movies["targets"] = movies["all_genres"].map(
            lambda s: [int(g in s.split("|")) for g in GENRES])
        out.append(movies.drop(columns=["genre", "label"]))
    return tuple(out)


def load_task(task: str):
    """One entry point for every experiment. Returns (train, val, test).

    val and test never change: one row per movie, same movies, same order, with
    'targets' (original genres), 'targets_full' (plus IMDb's genres) and 'matched'.
    Only the training data depends on the task:
      single      one row per (movie, genre) with an integer 'label'   (first report)
      multi       one row per movie, original genre set in 'targets'
      multi_full  matched movies only, full IMDb genre set in 'targets'
      multi_big   the large IMDb dataset minus our val/test movies, full genre sets
    """
    from full_labels import add_full_targets, big_training_set  # imported here: it imports us

    rows = load_splits()[0]
    train, val, test = (add_full_targets(part) for part in load_movie_splits())
    if task == "single":
        train = rows
    elif task == "multi_full":
        train = train[train["matched"]].assign(targets=lambda d: d["targets_full"])
    elif task == "multi_big":
        train = big_training_set(exclude=pd.concat([val, test]))
    elif task != "multi":
        raise ValueError(f"unknown task {task!r}")
    return train.reset_index(drop=True), val, test


if __name__ == "__main__":
    for name, part in zip(["train", "val", "test"], load_splits()):
        print(f"{name:5s} rows={len(part):6d} movies={part['text'].nunique():6d} "
              f"ceiling={label_ceiling(part):.3f}")
    for name, part in zip(["train", "val", "test"], load_movie_splits()):
        n_genres = part["targets"].map(sum)
        print(f"{name:5s} movies={len(part):6d} genre labels={n_genres.sum():6d} "
              f"multi-genre movies={(n_genres > 1).sum():5d}")
