"""No-tools weight merging on tiny MLPs: the model is sent the weights as text and must return one set.

Digits (sklearn, 8x8 images, 10 classes), MLP 64 -> 32 -> 10 (2,410 numbers). Two skills: group A =
digits 0-4, group B = digits 5-9; the score is accuracy on each group's held-out images with a
10-way argmax. Two variants:
  shared: a mediocre parent (few images of all digits) and two donors fine-tuned from it on one group
          each (they forget the other group).
  indep:  two donors trained from independent random initializations, each on its own group only.
          Plain averaging fails (hidden units are in different orders); aligned averaging is the strong
          classical baseline.
"""
import json
import re

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_digits

PAIR = {"A": [0, 1, 2, 3, 4], "B": [5, 6, 7, 8, 9]}
# 'seq': a parent trained on digits 1-3 only (skill G0), donor A fine-tuned from it on 4-6, donor B on 7-9.
SEQ = {"G0": [1, 2, 3], "A": [4, 5, 6], "B": [7, 8, 9]}
VARIANT_GROUPS = {"shared": PAIR, "indep": PAIR, "seq": SEQ}
GROUPS = dict(PAIR)  # skill groups used for scoring; set by use_variant
H = 32
SHAPES = {"w1": (H, 64), "b1": (H,), "w2": (10, H), "b2": (10,)}
DECIMALS = 3


def set_width(h):
    """Hidden width of the MLP (default 32). Mutates the module state, so call it once per process before building."""
    global H
    H = h
    SHAPES.clear()
    SHAPES.update({"w1": (h, 64), "b1": (h,), "w2": (10, h), "b2": (10,)})


def n_params():
    return 64 * H + H + 10 * H + 10


def use_variant(variant):
    """Select the skill groups the scoring functions use (one variant per process)."""
    GROUPS.clear()
    GROUPS.update(VARIANT_GROUPS[variant])


def _load_fashion8(cache="data/fashion8.npz"):
    """Fashion-MNIST test split (10,000 images) average-pooled from 28x28 to 8x8, scaled to [0, 1]."""
    import os

    if os.path.exists(cache):
        z = np.load(cache)
        return z["x"], z["y"]
    from datasets import load_dataset

    ds = load_dataset("zalando-datasets/fashion_mnist", split="test")
    img = torch.tensor(np.stack([np.asarray(im) for im in ds["image"]]), dtype=torch.float32) / 255.0
    x = F.adaptive_avg_pool2d(img[:, None], 8).flatten(1).numpy()
    y = np.asarray(ds["label"], dtype=np.int64)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, x=x, y=y)
    return x, y


def load_data(seed=0, dataset="digits"):
    if dataset == "fashion":
        fx, fy = _load_fashion8()
        x, y = torch.tensor(fx, dtype=torch.float32), torch.tensor(fy)
    else:
        d = load_digits()
        x = torch.tensor(d.data / 16.0, dtype=torch.float32)
        y = torch.tensor(d.target)
    order = np.random.RandomState(1000 + seed).permutation(len(y))
    n_tr, n_dev = 1000, 300
    idx = {"train": order[:n_tr], "dev": order[n_tr : n_tr + n_dev], "test": order[n_tr + n_dev :]}
    return {k: (x[i], y[i]) for k, i in idx.items()}


def init_params(seed):
    g = torch.Generator().manual_seed(seed)
    return {
        "w1": torch.randn(H, 64, generator=g) / 8.0, "b1": torch.zeros(H),
        "w2": torch.randn(10, H, generator=g) / H**0.5, "b2": torch.zeros(10),
    }


def forward(p, x):
    return F.relu(x @ p["w1"].T + p["b1"]) @ p["w2"].T + p["b2"]


def train(p, x, y, epochs, lr, seed=0, batch=32):
    p = {k: v.clone().requires_grad_(True) for k, v in p.items()}
    opt = torch.optim.Adam(p.values(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), batch):
            b = perm[i : i + batch]
            loss = F.cross_entropy(forward(p, x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {k: v.detach() for k, v in p.items()}


def build(variant, seed, data):
    """Returns {'base': params or None, 'A': params, 'B': params} (donor named after its skill)."""
    use_variant(variant)
    x, y = data["train"]
    out = {"base": None}
    if variant == "seq":
        sel0 = torch.isin(y, torch.tensor(SEQ["G0"]))
        base = train(init_params(seed), x[sel0], y[sel0], 30, 3e-3, seed)
        out["base"] = base
        for k in ("A", "B"):
            sel = torch.isin(y, torch.tensor(SEQ[k]))
            out[k] = train(base, x[sel], y[sel], 15, 3e-3, seed + 1)
    elif variant == "shared":
        few = torch.cat([torch.where(y == c)[0][:20] for c in range(10)])  # a mediocre generalist
        base = train(init_params(seed), x[few], y[few], 30, 3e-3, seed)
        out["base"] = base
        for k, g in PAIR.items():
            sel = torch.isin(y, torch.tensor(g))
            out[k] = train(base, x[sel], y[sel], 15, 3e-3, seed + 1)
    elif variant == "indep":
        for j, (k, g) in enumerate(PAIR.items()):
            sel = torch.isin(y, torch.tensor(g))
            out[k] = train(init_params(seed * 10 + 7 + j), x[sel], y[sel], 40, 3e-3, seed + 1)
    else:
        raise ValueError(variant)
    return out


def group_acc(p, data, split="test"):
    x, y = data[split]
    pred = forward(p, x).argmax(1)
    return {k: float((pred[torch.isin(y, torch.tensor(g))] == y[torch.isin(y, torch.tensor(g))]).float().mean())
            for k, g in GROUPS.items()}


def score(p, data, split="test"):
    a = group_acc(p, data, split)
    return float(np.mean(list(a.values()))), a


# ---- text round trip -----------------------------------------------------------------------
def quantize(p):
    return {k: torch.round(v * 10**DECIMALS) / 10**DECIMALS for k, v in p.items()}


CLEAN = False  # True: write numbers as clean 3-decimal values (0.103) instead of float32 artifacts (0.10300000011920929)


def to_text(p):
    conv = (lambda v: v.numpy().astype(np.float64)) if CLEAN else (lambda v: v.numpy())
    return json.dumps({k: np.round(conv(v), DECIMALS).tolist() for k, v in p.items()}, separators=(",", ":"))


def parse(reply):
    """Extract the returned weights: last JSON object in the reply that has all keys with right shapes.
    Returns (params or None, error string)."""
    cands = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", reply, flags=re.S)
    if not cands:
        i, j = reply.find("{"), reply.rfind("}")
        cands = [reply[i : j + 1]] if 0 <= i < j else []
    if not cands:
        return None, "no JSON object found"
    try:
        d = json.loads(cands[-1])
    except Exception as e:  # noqa: BLE001
        return None, f"invalid JSON: {e}"
    out = {}
    for k, shape in SHAPES.items():
        if k not in d:
            return None, f"missing key {k}"
        try:
            t = torch.tensor(d[k], dtype=torch.float32)
        except Exception as e:  # noqa: BLE001
            return None, f"{k} is not a rectangular numeric array: {e}"
        if tuple(t.shape) != shape or not torch.isfinite(t).all():
            return None, f"{k} has shape {tuple(t.shape)} (need {shape}) or non-finite values"
        out[k] = t
    return out, ""


# ---- classical baselines (they may use the dev split and run code; the model may not) ----------
def average(a, b, t=0.5):
    return {k: (1 - t) * a[k] + t * b[k] for k in a}


def align_to(ref, other):
    """Permute other's hidden units to best match ref's (Hungarian on incoming+outgoing weights)."""
    feats = lambda p: torch.cat([p["w1"], p["b1"][:, None], p["w2"].T], 1)  # noqa: E731
    cost = -(feats(ref) @ feats(other).T).numpy()
    _, col = linear_sum_assignment(cost)
    col = torch.tensor(col)
    return {"w1": other["w1"][col], "b1": other["b1"][col], "w2": other["w2"][:, col], "b2": other["b2"]}


def stack_units(A, B, idx_a, idx_b):
    """One 32-unit network made of the chosen hidden units of A and of B (their output weights kept as is)."""
    return {
        "w1": torch.cat([A["w1"][idx_a], B["w1"][idx_b]]), "b1": torch.cat([A["b1"][idx_a], B["b1"][idx_b]]),
        "w2": torch.cat([A["w2"][:, idx_a], B["w2"][:, idx_b]], 1), "b2": (A["b2"] + B["b2"]) / 2,
    }


def unit_importance(p, data, group):
    """Dev-accuracy drop on the donor's own group when hidden unit j is zeroed (needs the dev split)."""
    x, y = data["dev"]
    sel = torch.isin(y, torch.tensor(GROUPS[group]))
    x, y = x[sel], y[sel]
    ref = (forward(p, x).argmax(1) == y).float().mean()
    drops = []
    for j in range(H):
        q = {k: v.clone() for k, v in p.items()}
        q["w2"][:, j] = 0
        drops.append(float(ref - (forward(q, x).argmax(1) == y).float().mean()))
    return torch.tensor(drops)


def hidden(p, x):
    return F.relu(x @ p["w1"].T + p["b1"])


def activation_matching(A, B, data):
    """Git Re-Basin, activation matching: permute B's hidden units to maximize correlation with A's on
    unlabeled train inputs, then average (Ainsworth et al. 2023)."""
    x = data["train"][0]
    ha, hb = hidden(A, x), hidden(B, x)
    ha, hb = (ha - ha.mean(0)) / (ha.std(0) + 1e-6), (hb - hb.mean(0)) / (hb.std(0) + 1e-6)
    col = torch.tensor(linear_sum_assignment(-(ha.T @ hb).numpy())[1])
    Bp = {"w1": B["w1"][col], "b1": B["b1"][col], "w2": B["w2"][:, col], "b2": B["b2"]}
    return average(A, Bp)


def zipit(A, B, data):
    """ZipIt! (Stoica et al. 2024) for one hidden layer: greedily pair the most correlated features of
    the 64 pooled hidden units (within-model pairs allowed), merge each pair into one of 32 units, and give
    each donor's output head access through its own unmerge map; logits are the mean of the two."""
    x = data["train"][0]
    feats = torch.cat([hidden(A, x), hidden(B, x)], 1)
    z = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
    c = (z.T @ z) / len(z)
    c.fill_diagonal_(-1e9)
    w1 = torch.cat([A["w1"], B["w1"]])
    b1 = torch.cat([A["b1"], B["b1"]])
    w2a, w2b = A["w2"], B["w2"]
    out_w1, out_b1, cols_a, cols_b = [], [], [], []
    for m in range(H):
        i, j = divmod(int(c.argmax()), c.shape[1])
        c[[i, j], :] = -1e9
        c[:, [i, j]] = -1e9
        out_w1.append((w1[i] + w1[j]) / 2)
        out_b1.append((b1[i] + b1[j]) / 2)
        for idx in (i, j):  # route the original unit's output weights to merged unit m
            pass
        ca, cb = torch.zeros(10), torch.zeros(10)
        for idx in (i, j):
            if idx < H:
                ca = ca + w2a[:, idx]
            else:
                cb = cb + w2b[:, idx - H]
        cols_a.append(ca)
        cols_b.append(cb)
    W2a, W2b = torch.stack(cols_a, 1), torch.stack(cols_b, 1)
    return {"w1": torch.stack(out_w1), "b1": torch.stack(out_b1), "w2": (W2a + W2b) / 2, "b2": (A["b2"] + B["b2"]) / 2}


def _ties_dare(base, A, B, data):
    """Tuned TIES and DARE on dev. base: the shared parent, or zeros when donors share no parent
    (then 'task vectors' are just the weights)."""
    from . import merge_ops as ops

    dA, dB = {k: A[k] - base[k] for k in A}, {k: B[k] - base[k] for k in A}
    out = {}
    best = max(((d, l) for d in (0.2, 0.4, 0.6, 0.8) for l in (0.6, 0.9, 1.2, 1.5, 1.8, 2.1)),
               key=lambda c: score({k: base[k] + c[1] * ops.ties([dA[k], dB[k]], density=c[0]) for k in A}, data, "dev")[0])
    out["ties"] = score({k: base[k] + best[1] * ops.ties([dA[k], dB[k]], density=best[0]) for k in A}, data)
    cfgs = [(pp, sc) for pp in (0.5, 0.8, 0.9) for sc in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5)]
    mk = lambda c: {k: ops.task_arithmetic(base[k], [ops.dare(dA[k], c[0], seed=1), ops.dare(dB[k], c[0], seed=2)], c[1]) for k in A}  # noqa: E731
    bd = max(cfgs, key=lambda c: score(mk(c), data, "dev")[0])
    out["dare"] = score(mk(bd), data)
    return out


def baselines(models, data, variant):
    """Test (mean, per-group) of each classical method; coefficient choices use the dev split only."""
    A, B, base = models["A"], models["B"], models["base"]
    res = {}
    res["donor_A"], res["donor_B"] = score(A, data), score(B, data)
    own = [group_acc(A, data)["A"], group_acc(B, data)["B"]] + ([group_acc(base, data)["G0"]] if variant == "seq" else [])
    ceiling = float(np.mean(own))
    if variant in ("shared", "seq"):
        res["base"] = score(base, data)
        best = max(np.linspace(0.2, 1.5, 27),
                   key=lambda s: score({k: base[k] + s * ((A[k] - base[k]) + (B[k] - base[k])) for k in A}, data, "dev")[0])
        res["task_arithmetic"] = score({k: base[k] + best * ((A[k] - base[k]) + (B[k] - base[k])) for k in A}, data)
        res["average"] = score({k: (base[k] + A[k] + B[k]) / 3 for k in A}, data) if variant == "seq" else score(average(A, B), data)
        res.update(_ties_dare(base, A, B, data))
    else:
        res["average"] = score(average(A, B), data)
        res["aligned_average"] = score(average(A, align_to(A, B)), data)  # Git Re-Basin, weight matching
        res["rebasin_activation"] = score(activation_matching(A, B, data), data)
        res["zipit"] = score(zipit(A, B, data), data)
        res.update(_ties_dare({k: torch.zeros_like(v) for k, v in A.items()}, A, B, data))
        half = H // 2
        norm = lambda p: p["w1"].norm(dim=1) * p["w2"].norm(dim=0)  # noqa: E731
        res["stack_by_norm"] = score(stack_units(A, B, norm(A).topk(half).indices, norm(B).topk(half).indices), data)
        res["stack_by_ablation"] = score(stack_units(
            A, B, unit_importance(A, data, "A").topk(half).indices, unit_importance(B, data, "B").topk(half).indices), data)
    return res, ceiling
