"""Task loaders. Dev/test are disjoint, seeded slices of each dataset's test split.

All tasks are scored by log-likelihood (see scoring.py), prompted base-model style
(no chat template). NLL on reference solutions is a proxy for skill, not task accuracy.
"""
import random
import re

from .scoring import Task

SEED = 1234
DEFAULT_DEV, DEFAULT_TEST = 200, 300


def _split(rows, split, n_dev, n_test):
    idx = list(range(len(rows)))
    random.Random(SEED).shuffle(idx)
    if split == "dev":
        sel = idx[:n_dev]
    elif split == "test":
        sel = idx[n_dev : n_dev + n_test]
    else:
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    return [rows[i] for i in sel]


def gsm8k_fewshot_prefix(k=4):
    """First k GSM8K train examples as 'Question/Answer' shots ending in '#### N' (calc tags stripped).

    The train split is disjoint from the dev/test items, which come from the test split.
    """
    from datasets import load_dataset

    rows = load_dataset("openai/gsm8k", "main", split="train")
    shots = []
    for r in list(rows)[:k]:
        sol = re.sub(r"<<.*?>>", "", r["answer"])
        shots.append(f"Question: {r['question']}\nAnswer: {sol}\n\n")
    return "".join(shots)


def load_task(name, split="dev", n_dev=DEFAULT_DEV, n_test=DEFAULT_TEST):
    from datasets import load_dataset  # imported lazily so tests need no network

    if name == "gsm8k":
        rows = list(load_dataset("openai/gsm8k", "main", split="test"))
        items = [
            (f"Question: {r['question']}\nAnswer:", " " + re.sub(r"<<.*?>>", "", r["answer"]))
            for r in _split(rows, split, n_dev, n_test)
        ]
        return Task("gsm8k", "nll", items)
    if name == "mbpp":
        rows = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
        items = [
            (f'"""\n{r["text"]}\n"""\n', r["code"].replace("\r\n", "\n"))
            for r in _split(rows, split, n_dev, n_test)
        ]
        return Task("mbpp", "nll", items)
    if name == "arc_easy":
        rows = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"))
        items = []
        for r in _split(rows, split, n_dev, n_test):
            labels = r["choices"]["label"]
            if r["answerKey"] not in labels:
                continue
            items.append(
                (
                    f"Question: {r['question']}\nAnswer:",
                    [" " + t for t in r["choices"]["text"]],
                    labels.index(r["answerKey"]),
                )
            )
        return Task("arc_easy", "mc", items)
    raise ValueError(f"unknown task {name!r}")
