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


FINEWEB2 = {  # task suffix -> FineWeb-2 config
    "swe": "swe_Latn", "dan": "dan_Latn", "nob": "nob_Latn", "isl": "isl_Latn", "fao": "fao_Latn",
}
LANG_PROMPT_CHARS, LANG_COMPLETION_CHARS = 120, 600


def split_document(text, prompt_chars=LANG_PROMPT_CHARS, completion_chars=LANG_COMPLETION_CHARS):
    """Cut a document into (prompt, completion) at whitespace; None if it is too short."""
    text = " ".join(text.split())
    if len(text) < prompt_chars + completion_chars // 2:
        return None
    cut = text.find(" ", prompt_chars)
    if cut == -1:
        return None
    prompt = text[:cut]
    rest = text[cut:]
    if len(rest) > completion_chars:
        end = rest.rfind(" ", 0, completion_chars)
        rest = rest[: end if end > 0 else completion_chars]
    return prompt, rest


def _fineweb2_rows(config, n_needed):
    """First n_needed usable documents from the held-out FineWeb-2 test split of one language."""
    from datasets import load_dataset

    rows = []
    for ex in load_dataset("HuggingFaceFW/fineweb-2", config, split="test", streaming=True):
        pair = split_document(ex["text"])
        if pair:
            rows.append(pair)
        if len(rows) >= n_needed:
            break
    return rows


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
    if name.startswith("fineweb2_") and name[len("fineweb2_"):] in FINEWEB2:
        rows = _fineweb2_rows(FINEWEB2[name[len("fineweb2_"):]], n_dev + n_test)
        return Task(name, "nll", _split(rows, split, n_dev, n_test))
    raise ValueError(f"unknown task {name!r}")
