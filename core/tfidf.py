"""TF-IDF + logistic regression on any task from data.load_task().

Same model and settings as earlier/baseline.py. It saves ten probabilities per validation and
test movie in the same format as train.py, so summarize.py scores it with the same
code as the neural models. It also records training and validation scores for every
value of C, which is the data behind the regularisation graph.

  uv run python core/tfidf.py --task single
"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from data import SEED, load_task
from train import save_run, validation_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="single", choices=["single", "multi", "multi_full", "multi_big"])
    ap.add_argument("--cs", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    args = ap.parse_args()
    name = f"tfidf_{args.task}"

    train, val, test = load_task(args.task)
    single = args.task == "single"
    print(f"task {args.task}  train {len(train)}  val {len(val)}  test {len(test)}", flush=True)

    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                          sublinear_tf=True, stop_words="english")
    x_train, x_val, x_test = (vec.fit_transform(train["text"]), vec.transform(val["text"]),
                              vec.transform(test["text"]))
    y_train = train["label"].to_numpy() if single else np.array(train["targets"].tolist())

    config = {"name": name, "model": "tfidf+logreg", "task": args.task, "seed": SEED,
              "n_train": len(train), "n_params": x_train.shape[1] * 10 + 10}
    history, best = [], {"score": -1.0}
    for c in args.cs:
        lr = LogisticRegression(C=c, max_iter=2000, random_state=SEED)  # L2 penalty (the default)
        # single: one 10-way model. multi: one yes/no model per genre.
        clf = (lr if single else OneVsRestClassifier(lr, n_jobs=-1)).fit(x_train, y_train)
        p_val = clf.predict_proba(x_val)
        score = validation_score(args.task, p_val, val)
        entry = {"C": c, "val_score": score}
        if single:  # accuracy on the rows it was trained on: shows memorising as C grows
            entry["train_score"] = float((clf.predict(x_train) == y_train).mean())
        history.append(entry)
        print(f"C={c:<5} " + "  ".join(f"{k} {v:.4f}" for k, v in entry.items() if k != "C"), flush=True)
        if score > best["score"]:
            best = {"score": score, "epoch": None, "val": p_val, "test": clf.predict_proba(x_test)}
            config["best_C"] = c
        save_run(name, config, history, best)
    print(f"done: best C {config['best_C']}, val score {best['score']:.4f}")


if __name__ == "__main__":
    main()
