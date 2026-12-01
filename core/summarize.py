"""Score every saved run with the same code and print one table.

Each run in gpu_runs/predictions/ holds ten probabilities per validation and test movie.
From those this script computes, for every run:

  accuracy, macro_f1   the first report's numbers: one (movie, genre) row at a time,
                       5,403 test rows, against the original single labels
  top1_orig            top guess is one of the movie's ORIGINAL genres (4,635 movies)
  top1_full            top guess is one of the movie's FULL IMDb genres (matched movies)
  set_*                the model's predicted SET of genres against the full labels.
                       A genre is in the set if its probability passes a threshold;
                       the threshold is chosen on validation, never on test.

Runs that differ only by seed are averaged, with the spread shown.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from data import GENRES, load_splits, load_task
from scoring import pick_threshold, to_label_sets

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = ROOT / "gpu_runs" / "predictions"


def main():
    rows = load_splits()[2]
    _, val, test = load_task("multi")  # val and test are the same for every task
    row_movie = rows["text"].map({t: i for i, t in enumerate(test["text"])}).to_numpy()
    row_label = rows["label"].to_numpy()
    y_orig = np.array(test["targets"].tolist())
    y_full, m_test = np.array(test["targets_full"].tolist()), test["matched"].to_numpy()
    yv_full, m_val = np.array(val["targets_full"].tolist()), val["matched"].to_numpy()
    n = np.arange(len(test))
    print(f"test: {len(rows)} rows, {len(test)} movies, {m_test.sum()} with full labels. "
          f"Chance for the top guess: original {y_orig.mean():.3f}, full {y_full[m_test].mean():.3f}\n")

    records = []
    for path in sorted(RUNS.glob("*.json")):
        cfg = json.loads(path.read_text())
        if path.stem.startswith("smoke"):
            continue
        p_val, p_test = np.load(RUNS / f"{path.stem}_val.npy"), np.load(RUNS / f"{path.stem}_test.npy")
        top1 = p_test.argmax(1)
        thr, _ = pick_threshold(yv_full[m_val], p_val[m_val])
        sets, truth = to_label_sets(p_test[m_test], thr), y_full[m_test]
        per_genre = f1_score(truth, sets, average=None, zero_division=0)
        records.append({
            "run": path.stem, "model": cfg["model"], "task": cfg["task"],
            "lr": cfg.get("lr"), "epochs": cfg.get("epochs"), "seed": cfg.get("seed"),
            "best_epoch": cfg.get("best_epoch"), "best_C": cfg.get("best_C"),
            "n_train": cfg["n_train"], "n_params": cfg.get("n_params"),
            "minutes": round(cfg["history"][-1].get("elapsed_s", 0) / 60, 1),
            "accuracy": float((top1[row_movie] == row_label).mean()),
            "macro_f1": float(f1_score(row_label, top1[row_movie], average="macro")),
            "top1_orig": float(y_orig[n, top1].mean()),
            "top1_full": float(y_full[n, top1][m_test].mean()),
            "threshold": thr,
            "set_micro_f1": float(f1_score(truth, sets, average="micro")),
            "set_macro_f1": float(per_genre.mean()),
            "set_recall": float((truth & sets).sum() / truth.sum()),
            "set_precision": float((truth & sets).sum() / sets.sum()),
            "set_exact_match": float((truth == sets).all(1).mean()),
            "genres_predicted": float(sets.sum(1).mean()),
            **{f"f1_{g}": float(v) for g, v in zip(GENRES, per_genre)},
        })
    if not records:
        print("no runs found in", RUNS)
        return
    df = pd.DataFrame(records)
    df.to_csv(RESULTS / "summary_runs.csv", index=False)

    metrics = ["accuracy", "macro_f1", "top1_orig", "top1_full", "set_micro_f1", "set_macro_f1",
               "set_exact_match", "genres_predicted"]
    keys = ["model", "task", "lr", "epochs"]
    grouped = df.fillna({"lr": 0, "epochs": 0}).groupby(keys, sort=False)
    mean, std = grouped[metrics].mean(), grouped[metrics].std(ddof=0)
    table = mean.copy()
    table.insert(0, "seeds", grouped.size())
    table.to_csv(RESULTS / "summary.csv")
    std.to_csv(RESULTS / "summary_std.csv")

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    show = (mean * 100).round(1).astype(str)
    multi = grouped.size() > 1
    show[multi] = show[multi] + " ±" + (std[multi] * 100).round(1).astype(str)
    show["genres_predicted"] = mean["genres_predicted"].round(2)
    show.insert(0, "seeds", grouped.size())
    print(show.to_string())


if __name__ == "__main__":
    main()
