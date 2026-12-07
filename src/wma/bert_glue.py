"""GLUE tasks and bert-base-uncased fine-tunes (JeremiahZ/bert-base-uncased-<task>) for the merging study.

Merging happens on the encoder (everything except the 'classifier' head); each task keeps its own
fine-tuned head, since heads differ in shape (STS-B 1 output, MNLI 3, the rest 2). Names follow the
HF module names of BertForSequenceClassification.
"""
import numpy as np
import torch

TASKS = ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte"]
KEYS = {"cola": ("sentence", None), "sst2": ("sentence", None), "mrpc": ("sentence1", "sentence2"),
        "stsb": ("sentence1", "sentence2"), "qqp": ("question1", "question2"), "mnli": ("premise", "hypothesis"),
        "qnli": ("question", "sentence"), "rte": ("sentence1", "sentence2")}
VAL_SPLIT = {"mnli": "validation_matched"}
BASE = "google-bert/bert-base-uncased"
DONOR = "JeremiahZ/bert-base-uncased-{task}"
MAXLEN = 128


def load_val(task, cap=None, seed=0):
    """(texts_a, texts_b or None, labels) from the GLUE validation split; fixed random subset if cap."""
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", task, split=VAL_SPLIT.get(task, "validation"))
    idx = np.arange(len(ds))
    if cap and len(ds) > cap:
        idx = np.sort(np.random.RandomState(seed).choice(len(ds), cap, replace=False))
    ka, kb = KEYS[task]
    a = [ds[int(i)][ka] for i in idx]
    b = [ds[int(i)][kb] for i in idx] if kb else None
    y = np.array([ds[int(i)]["label"] for i in idx])
    return a, b, y


def encode(tok, a, b):
    return tok(a, b, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt") if b else \
        tok(a, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")


@torch.no_grad()
def predict(model, tok, a, b, batch=64):
    out = []
    for i in range(0, len(a), batch):
        enc = encode(tok, a[i : i + batch], b[i : i + batch] if b else None)
        out.append(model(**enc).logits)
    return torch.cat(out)


def metric(task, logits, y):
    """Primary metric: Matthews corr. (CoLA), Spearman (STS-B), accuracy otherwise."""
    from scipy.stats import spearmanr
    from sklearn.metrics import matthews_corrcoef

    if task == "stsb":
        return float(spearmanr(logits.squeeze(-1).numpy(), y)[0])
    pred = logits.argmax(-1).numpy()
    if task == "cola":
        return float(matthews_corrcoef(y, pred))
    return float((pred == y).mean())
