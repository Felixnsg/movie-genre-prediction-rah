"""Recover each movie's full genre list from a larger IMDb dataset.

Our dataset (rishiraj/movie-genre-prediction) lists most movies under one genre.
jquigl/imdb-genres holds the same IMDb synopses (99% of ours appear in it word for
word) plus every genre IMDb lists for the title. Matching the two on title + synopsis
gives a fuller answer key for the same movies, and a larger training set.

Only our 10 genres are kept. IMDb also lists drama, comedy, etc.; those are ignored.
"""
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from data import GENRES

BIG = "jquigl/imdb-genres"
CACHE = Path(__file__).resolve().parent.parent / "cache"


def norm(s) -> str:
    """Lowercase and strip punctuation/spacing, so trivial differences do not block a match."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _big() -> pd.DataFrame:
    """One row per movie of the large dataset: title, description, key, and ten 0/1 genre columns."""
    path = CACHE / "imdb_genres_movies.parquet"
    if path.exists():
        return pd.read_parquet(path)
    ds = load_dataset(BIG)
    df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)
    df.columns = ["title_year", "category", "expanded", "rating", "description"]
    # "Murder 2 - 2011" -> "Murder 2"
    df["title"] = df["title_year"].str.replace(r"\s+-\s+(\d{4}|nan)\s*$", "", regex=True).str.strip()
    df["description"] = df["description"].str.strip()
    df["key"] = df["title"].map(norm) + " || " + df["description"].map(norm)
    # a movie's genres = the category the row was collected under + IMDb's listed genres
    listed = (df["category"] + ", " + df["expanded"].fillna("")).str.lower().str.replace("sci-fi", "scifi")
    for g in GENRES:
        df[g] = listed.str.contains(rf"\b{g}\b").astype("int8")
    movies = df.groupby("key", sort=False).agg(
        {"title": "first", "description": "first", **{g: "max" for g in GENRES}}).reset_index()
    CACHE.mkdir(exist_ok=True)
    movies.to_parquet(path)
    return movies


def add_full_targets(movies: pd.DataFrame) -> pd.DataFrame:
    """Adds 'matched' (found in the large dataset) and 'targets_full' (original genres
    plus IMDb's) to a frame from data.load_movie_splits(). Unmatched movies keep their
    original genres in 'targets_full' and are left out of full-label scoring."""
    big = _big().set_index("key")[GENRES]
    key = movies["movie_name"].map(norm) + " || " + movies["synopsis"].map(norm)
    movies = movies.copy()
    movies["matched"] = key.isin(big.index).to_numpy()
    imdb = big.reindex(key).fillna(0).astype(int).to_numpy()
    movies["targets_full"] = [[int(a or b) for a, b in zip(t, row)]
                              for t, row in zip(movies["targets"], imdb)]
    return movies


def big_training_set(exclude: pd.DataFrame) -> pd.DataFrame:
    """Every movie of the large dataset that has at least one of our 10 genres, as
    (text, targets). Movies whose synopsis appears in `exclude` (our validation and
    test movies) are removed, so nothing we test on is trained on."""
    big = _big()
    held_out = set(exclude["synopsis"].map(norm))
    keep = (big[GENRES].sum(axis=1) > 0) & ~big["description"].map(norm).isin(held_out)
    big = big[keep].reset_index(drop=True)
    return pd.DataFrame({"text": big["title"] + ". " + big["description"],
                         "targets": big[GENRES].to_numpy().tolist()})


if __name__ == "__main__":
    from data import load_task
    for task in ("single", "multi", "multi_full", "multi_big"):
        train, val, test = load_task(task)
        print(f"{task:10s} train {len(train):6d}  val {len(val)}  test {len(test)}")
    for name, part in (("val", val), ("test", test)):
        m = part[part["matched"]]
        print(f"{name}: matched {len(m)} of {len(part)} ({len(m) / len(part):.1%}); genres per movie "
              f"original {m['targets'].map(sum).mean():.2f} -> full {m['targets_full'].map(sum).mean():.2f}")
