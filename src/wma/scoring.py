"""Log-likelihood scoring (no generation): NLL of reference text and multiple-choice accuracy."""
import math
from dataclasses import dataclass, field

import torch


@dataclass
class Task:
    """kind='nll': items are (prompt, completion). kind='mc': items are (prompt, [choices], gold_idx)."""

    name: str
    kind: str
    items: list = field(default_factory=list)


@torch.inference_mode()
def score_sequences(model, tok, pairs, batch_size=4, max_len=384):
    """pairs: [(prompt, completion)] -> [(sum_logprob_of_completion, n_completion_tokens)].

    The prompt is left-truncated and the completion right-truncated to fit max_len.
    """
    enc = []
    for p, c in pairs:
        pi = tok.encode(p, add_special_tokens=False)
        ci = tok.encode(c, add_special_tokens=False)
        if len(ci) > max_len - 1:
            ci = ci[: max_len - 1]
        keep = max_len - len(ci)
        pi = pi[-keep:] if keep > 0 else []
        enc.append((pi, ci))

    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
    out = [None] * len(enc)
    pad = getattr(tok, "pad_token_id", None) or 0
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        seqs = [enc[i][0] + enc[i][1] for i in idx]
        width = max(len(x) for x in seqs)
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        attn = torch.zeros((len(idx), width), dtype=torch.long)
        for r, x in enumerate(seqs):
            ids[r, : len(x)] = torch.tensor(x)
            attn[r, : len(x)] = 1
        logits = model(input_ids=ids, attention_mask=attn).logits
        for r, i in enumerate(idx):
            pl, cl = len(enc[i][0]), len(enc[i][1])
            start = max(pl, 1)  # the very first token has no context to be predicted from
            n = pl + cl - start
            if n <= 0:
                out[i] = (0.0, 0)
                continue
            lg = logits[r, start - 1 : pl + cl - 1].float().log_softmax(-1)
            tgt = ids[r, start : pl + cl]
            lp = lg.gather(-1, tgt.unsqueeze(-1)).sum().item()
            out[i] = (lp, n)
    return out


def evaluate(model, tok, task, n=None, batch_size=4, max_len=384):
    items = task.items[:n] if n else task.items
    if task.kind == "nll":
        res = score_sequences(model, tok, [(p, c) for p, c in items], batch_size, max_len)
        tot_lp = sum(r[0] for r in res)
        tot_n = sum(r[1] for r in res)
        nll = -tot_lp / max(tot_n, 1)
        return {"nll": nll, "ppl": math.exp(min(nll, 50)), "tokens": tot_n, "n": len(items)}
    if task.kind == "mc":
        flat, owner = [], []
        for k, (p, choices, _) in enumerate(items):
            for ch in choices:
                flat.append((p, ch))
                owner.append(k)
        res = score_sequences(model, tok, flat, batch_size, max_len)
        scores = {}
        for (lp, nt), k in zip(res, owner):
            scores.setdefault(k, []).append(lp / max(nt, 1))  # length-normalized
        correct = 0
        for k, (_, _, gold) in enumerate(items):
            pred = max(range(len(scores[k])), key=scores[k].__getitem__)
            correct += int(pred == gold)
        return {"acc": correct / max(len(items), 1), "n": len(items)}
    raise ValueError(f"unknown task kind {task.kind!r}")


def primary(task, metrics):
    """Single higher-is-better number for a task's metrics."""
    return -metrics["nll"] if task.kind == "nll" else metrics["acc"]
