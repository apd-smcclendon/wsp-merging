"""Log-likelihood scoring (no generation): NLL of reference text and multiple-choice accuracy."""
import math
import re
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


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_number(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def extract_gold(completion):
    """GSM8K gold answer: the number after '####'."""
    m = re.search(r"####\s*(" + _NUM.pattern + ")", completion)
    return _to_number(m.group(1)) if m else None


def extract_pred(text):
    """Predicted answer: number after '####' if present, else the last number. Stops at a new 'Question:'."""
    text = text.split("\nQuestion:")[0]
    m = re.search(r"####\s*(" + _NUM.pattern + ")", text)
    if m:
        return _to_number(m.group(1))
    nums = _NUM.findall(text)
    return _to_number(nums[-1]) if nums else None


def gsm8k_accuracy(model, tok, items, max_new_tokens=256, batch_size=8, prefix=""):
    """Greedy-generate for GSM8K items [(prompt, completion)] and compare the final number.

    `prefix` (e.g. few-shot examples ending in '#### N') is prepended to every prompt.
    Generation stops at the next '\\nQuestion:' or at max_new_tokens; a chain of thought cut
    off by the cap counts as wrong. Returns {'acc', 'n', 'no_answer', 'samples'}.
    """
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    correct = no_answer = 0
    samples = []
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        enc = tok([prefix + items[i][0] for i in idx], return_tensors="pt", padding=True)
        with torch.inference_mode():
            gen = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad,
                stop_strings=["\nQuestion:"], tokenizer=tok,
            )
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for i, text in zip(idx, texts):
            gold, pred = extract_gold(items[i][1]), extract_pred(text)
            if pred is None:
                no_answer += 1
            elif gold is not None and abs(pred - gold) < 1e-6:
                correct += 1
            if len(samples) < 4:
                samples.append({"gold": gold, "pred": pred, "text": text[:400]})
    return {"acc": correct / max(len(items), 1), "n": len(items), "no_answer": no_answer, "samples": samples}


def primary(task, metrics):
    """Single higher-is-better number for a task's metrics."""
    return -metrics["nll"] if task.kind == "nll" else metrics["acc"]
