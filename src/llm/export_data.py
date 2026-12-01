"""Maak de .pkl-bestanden die src/llm/generate.py en fine_tuning.py inlezen.

- cross_validation_sets.pkl: dezelfde folds als project 1 en 2 (src.data.make_cv_splits)
- ood_set.pkl: leave-one-topic-out. Trainen op 4 topics, testen op het topic dat het model nooit zag.

Gebruik (vanuit de repo-root, ook op Snellius):
    python -m src.llm.export_data              # houdt "hillary" apart als OOD-topic
    python -m src.llm.export_data climate      # ander OOD-topic
"""

import pickle
import sys
from pathlib import Path

from src.data import STANCE_TOPICS, TOPIC_TAG, load_stance_all, make_cv_splits

DATA_DIR = Path(__file__).resolve().parents[2] / "part3" / "data"
DEFAULT_OOD_TOPIC = "hillary"


def export_cv_sets(path: Path) -> list:
    cv_sets = make_cv_splits(load_stance_all())
    with open(path, "wb") as f:
        pickle.dump(cv_sets, f)
    return cv_sets


def export_ood_set(path: Path, held_out_topic: str) -> dict:
    """Zelfde vorm als de OOD-set van de tutorial: [{0: {"training": ..., "validation": ...}}]."""
    if held_out_topic not in STANCE_TOPICS:
        raise ValueError(f"Onbekend topic '{held_out_topic}', kies uit {STANCE_TOPICS}")
    train = load_stance_all()["train"]
    tag = TOPIC_TAG.format(topic=held_out_topic)
    pairs = list(zip(train["text"], train["label"]))
    ood = {0: {
        "training": [(text, label) for text, label in pairs if not text.startswith(tag)],
        "validation": [(text, label) for text, label in pairs if text.startswith(tag)],
    }}
    with open(path, "wb") as f:
        pickle.dump([ood], f)
    return ood


if __name__ == "__main__":
    topic = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OOD_TOPIC
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cv = export_cv_sets(DATA_DIR / "cross_validation_sets.pkl")
    ood = export_ood_set(DATA_DIR / "ood_set.pkl", topic)
    print(f"cross_validation_sets.pkl: {len(cv)} seeds x {len(cv[0])} folds")
    print(f"ood_set.pkl ({topic} apart): {len(ood[0]['training'])} train, {len(ood[0]['validation'])} test")
