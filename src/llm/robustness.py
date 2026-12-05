"""Robuustheidssets voor project 3, op de validatiedata van fold 0.

- paraphrased.pkl: elke tweet herschreven door Qwen (zelfde betekenis, andere woorden)
- no_hashtags.pkl: dezelfde tweets zonder hashtags (eigen stress-test)

Zelfde vorm als cross_validation_sets.pkl en dezelfde volgorde als het origineel,
dus tweet i hier hoort bij tweet i in results/llm/..._0.json.

    python -m src.llm.robustness              # op Snellius (GPU)
    python -m src.llm.robustness --device cpu --limit 8
"""

import argparse
import json
import pickle
import re
from pathlib import Path

from src.llm.generate import Generation

DATA_DIR = Path("part3/data")
OUT_DIR = DATA_DIR / "robustness"

PARAPHRASE_INSTRUCTION = """Rewrite the tweet in your own words.
Keep the meaning and the opinion of the writer exactly the same.
Only output the rewritten tweet, nothing else."""


def split_tag(text):
    # "[feminist] tweet" -> ("[feminist]", "tweet")
    tag, _, body = text.partition("] ")
    return tag + "]", body


def remove_hashtags(text):
    tag, body = split_tag(text)
    body = re.sub(r"#\w+", "", body)
    return f"{tag} {' '.join(body.split())}"


def paraphrase(texts, gen, batch_size):
    out = []
    for start in range(0, len(texts), batch_size):
        batch = [split_tag(t) for t in texts[start:start + batch_size]]
        _, new_bodies = gen.generate_greedy_batch([body for _, body in batch], PARAPHRASE_INSTRUCTION)
        out += [f"{tag} {' '.join(new.split())}" for (tag, _), new in zip(batch, new_bodies)]
    return out


def save(fold, validation, name):
    # training blijft het origineel, zodat few-shot er nog voorbeelden uit kan halen
    with open(OUT_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump([{0: {"training": fold["training"], "validation": validation}}], f)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--device", type=str, default="cuda")
    args.add_argument("--batch_size", type=int, default=32)
    args.add_argument("--limit", type=int, default=None, help="alleen de eerste N tweets (om te testen)")
    args = args.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "cross_validation_sets.pkl", "rb") as f:
        fold = pickle.load(f)[0][0]
    validation = fold["validation"][:args.limit]
    texts = [t for t, _ in validation]
    labels = [label for _, label in validation]

    save(fold, [(remove_hashtags(t), label) for t, label in validation], "no_hashtags")

    gen = Generation("qwen-0.5b-instruct", device=args.device, max_new_tokens=80)
    paraphrased = paraphrase(texts, gen, args.batch_size)
    save(fold, list(zip(paraphrased, labels)), "paraphrased")

    # om met de hand te checken of de parafrasen goed zijn
    pairs = [{"original": o, "paraphrased": p, "no_hashtags": remove_hashtags(o), "label": label}
             for o, p, label in zip(texts, paraphrased, labels)]
    with open(OUT_DIR / "examples.json", "w") as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)

    changed = sum(remove_hashtags(t) != t for t in texts)
    print(f"{len(texts)} tweets, {changed} met hashtags, geschreven naar {OUT_DIR}")
