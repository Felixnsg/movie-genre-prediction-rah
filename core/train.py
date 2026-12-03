"""Fine-tune an encoder model (DistilBERT, BERT, ...) on any task from data.load_task().

  uv run python core/train.py --task single --name distilbert_single_lr3e-5_s42
  uv run python core/train.py --task multi_full --lr 3e-5 --seed 43 --name ...

Same recipe as earlier/bert.py (AdamW, 6% warm-up then linear decay, gradient clipping), with
the model, task, learning rate and seed as options so runs can be compared.

The script saves only probabilities: ten numbers per validation and test movie, from
the epoch that did best on validation. All scoring happens later in summarize.py, so
every model is scored by exactly the same code.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from data import GENRES, load_task

RUNS = Path(__file__).resolve().parent.parent / "gpu_runs" / "predictions"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def reserve_gpu_memory(device, gigabytes: float = 5.0):
    """The GPU is shared. Claim our working memory once at the start (PyTorch keeps it
    in its pool after the tensor is deleted), so another job starting mid-run cannot
    leave us without memory halfway through."""
    if device.type == "cuda":
        block = torch.empty(int(gigabytes * 2**30), dtype=torch.uint8, device=device)
        del block


def validation_score(task: str, probs, val) -> float:
    """What 'best epoch' means. single: accuracy over (movie, genre) rows, as in the
    first report. multi: how often the top guess is one of the movie's genres."""
    top1 = probs.argmax(1)
    n = np.arange(len(val))
    if task == "single":
        y = np.array(val["targets"].tolist())
        return float(y[n, top1].sum() / y.sum())
    if task == "multi":
        return float(np.array(val["targets"].tolist())[n, top1].mean())
    m = val["matched"].to_numpy()
    return float(np.array(val["targets_full"].tolist())[n, top1][m].mean())


def save_run(name: str, config: dict, history: list, best: dict):
    RUNS.mkdir(parents=True, exist_ok=True)
    np.save(RUNS / f"{name}_val.npy", best["val"].astype("float32"))
    np.save(RUNS / f"{name}_test.npy", best["test"].astype("float32"))
    (RUNS / f"{name}.json").write_text(json.dumps(
        {**config, "best_epoch": best["epoch"], "best_val_score": best["score"],
         "history": history}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--task", default="single", choices=["single", "multi", "multi_full", "multi_big"])
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="use only N training rows (quick test)")
    ap.add_argument("--amp", action="store_true",
                    help="mixed precision on the GPU: about twice as fast, used for the large model")
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device()
    reserve_gpu_memory(device)
    # with --amp the forward pass runs in 16-bit numbers where that is safe
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                              enabled=args.amp and device.type == "cuda")
    train, val, test = load_task(args.task)
    if args.limit:
        train = train.sample(args.limit, random_state=args.seed).reset_index(drop=True)
    single = args.task == "single"
    print(f"device {device}  task {args.task}  train {len(train)}  val {len(val)}  test {len(test)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(GENRES),
        problem_type="single_label_classification" if single else "multi_label_classification",
        id2label=dict(enumerate(GENRES)), label2id={g: i for i, g in enumerate(GENRES)},
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    def make_loader(texts, labels=None, shuffle=False):
        def collate(idx):
            enc = tok([texts[i] for i in idx], truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt")
            if labels is not None:
                enc["labels"] = torch.tensor(labels[idx])
            return enc
        gen = torch.Generator().manual_seed(args.seed)
        return DataLoader(range(len(texts)), batch_size=args.batch, shuffle=shuffle,
                          collate_fn=collate, generator=gen)

    @torch.no_grad()
    def predict(df):
        """Ten probabilities per movie: softmax for single-label, sigmoid for multi-label."""
        model.eval()
        out = []
        for batch in make_loader(df["text"].tolist()):
            with autocast:
                logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            logits = logits.float()
            out.append((logits.softmax(-1) if single else logits.sigmoid()).cpu())
        return torch.cat(out).numpy()

    labels = (train["label"].to_numpy() if single
              else np.array(train["targets"].tolist(), dtype="float32"))
    train_loader = make_loader(train["text"].tolist(), labels, shuffle=True)
    total_steps = args.epochs * len(train_loader)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    config = {**vars(args), "device": str(device), "n_train": len(train), "n_params": n_params}
    history, best = [], {"score": -1.0}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            with autocast:
                out = model(**{k: v.to(device) for k, v in batch.items()})
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += out.loss.item() * len(batch["labels"])
            seen += len(batch["labels"])
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} "
                      f"train loss {running / seen:.4f} ({time.time() - start:.0f}s)", flush=True)

        p_val = predict(val)
        score = validation_score(args.task, p_val, val)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_score": score,
                        "elapsed_s": time.time() - start})
        print(f"*** epoch {epoch}: train loss {running / seen:.4f}  val score {score:.4f}", flush=True)
        if score > best["score"]:  # keep the epoch that did best on validation
            best = {"score": score, "epoch": epoch, "val": p_val, "test": predict(test)}
        save_run(args.name, config, history, best)  # after every epoch, in case the machine goes away

    print(f"done: best epoch {best['epoch']}, val score {best['score']:.4f}, "
          f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
