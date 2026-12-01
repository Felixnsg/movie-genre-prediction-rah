"""Fine-tune T5, an encoder-decoder model, on the single-label task.

DistilBERT is encoder-only: it reads the text and a small classification head on top
outputs 10 scores. T5 has an encoder AND a decoder: it reads the text and then WRITES
the answer as words. So the task becomes text in, text out:

    input   "classify movie genre: Norwegian Woods. 8 people get lost in the forest ..."
    output  "horror"

To get a probability for each genre we do not let it write freely. We ask the model
how likely it is to write each of the 10 genre names and normalise those ten numbers.
That gives the same kind of output as every other model (ten probabilities per movie),
saved in the same format, so summarize.py scores it with the same code.
"""
import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from data import GENRES, load_task
from train import pick_device, reserve_gpu_memory, save_run, set_seed, validation_score

PREFIX = "classify movie genre: "
WORDS = {"scifi": "science fiction"}  # what the model writes for each genre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="t5-small")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="use only N training rows (quick test)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device()
    reserve_gpu_memory(device)
    train, val, test = load_task("single")
    if args.limit:
        train = train.sample(args.limit, random_state=args.seed).reset_index(drop=True)
    print(f"device {device}  train {len(train)}  val {len(val)}  test {len(test)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # the 10 genre names as token ids, padded to the same length (-100 = ignore in the loss)
    answers = tok([WORDS.get(g, g) for g in GENRES], padding=True, return_tensors="pt").input_ids
    answers[answers == tok.pad_token_id] = -100
    answers = answers.to(device)

    def encode(texts):
        return tok([PREFIX + t for t in texts], truncation=True, max_length=args.max_len,
                   padding=True, return_tensors="pt")

    @torch.no_grad()
    def predict(df):
        """For each movie, the probability of writing each of the 10 genre names."""
        model.eval()
        texts, out = df["text"].tolist(), []
        for i in range(0, len(texts), args.batch):
            enc = {k: v.to(device) for k, v in encode(texts[i:i + args.batch]).items()}
            b = enc["input_ids"].shape[0]
            # every text is paired with every one of the 10 answers
            logits = model(input_ids=enc["input_ids"].repeat_interleave(len(GENRES), 0),
                           attention_mask=enc["attention_mask"].repeat_interleave(len(GENRES), 0),
                           labels=answers.repeat(b, 1)).logits.float()
            target = answers.repeat(b, 1)
            logp = logits.log_softmax(-1).gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            score = (logp * (target != -100)).sum(-1).view(b, len(GENRES))  # log-prob of the whole name
            out.append(score.softmax(-1).cpu())
        return torch.cat(out).numpy()

    texts, labels = train["text"].tolist(), train["label"].to_numpy()

    def collate(idx):
        enc = encode([texts[i] for i in idx])
        enc["labels"] = answers[torch.tensor(labels[idx])].cpu()
        return enc

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(range(len(texts)), batch_size=args.batch, shuffle=True,
                              collate_fn=collate, generator=gen)
    total_steps = args.epochs * len(train_loader)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    config = {**vars(args), "task": "single", "device": str(device), "n_train": len(train),
              "n_params": n_params}
    history, best = [], {"score": -1.0}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for step, batch in enumerate(train_loader, 1):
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
        score = validation_score("single", p_val, val)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_score": score,
                        "elapsed_s": time.time() - start})
        print(f"*** epoch {epoch}: train loss {running / seen:.4f}  val score {score:.4f}", flush=True)
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "val": p_val, "test": predict(test)}
        save_run(args.name, config, history, best)

    print(f"done: best epoch {best['epoch']}, val score {best['score']:.4f}, "
          f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
