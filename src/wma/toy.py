"""Toy validation setting: a small CNN on CIFAR-10 with ground-truth skills.

A parent CNN is trained on all ten classes with little data. Each donor is fine-tuned from the
parent on one group of classes with much more data, so it gains on its group and forgets the
rest. That gives a measurable per-group skill (accuracy), a known ideal merge (both gains, no
forgetting), and runs in minutes on a CPU, which lets us use many seeds.

ToyWorkspace reuses the Workspace machinery (weight store, merge tensors, budget, access log)
and replaces only scoring and ablation. Components for ablate: 'L{i}' (whole block output) or
'L{i}.ch{c}' (one output channel of block i) or 'L{i}.ch{a}-{b}' (inclusive channel range).
"""
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from .runtime import Workspace
from .store import WeightStore

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
ANIMALS = [2, 3, 4, 5, 6, 7]
VEHICLES = [0, 1, 8, 9]

TOY_SETTINGS = {
    "toy-animals-vehicles": {
        "donors": {"animals": ANIMALS, "vehicles": VEHICLES},
        "skills": {"animals": "animals", "vehicles": "vehicles"},
        # task -> (classes whose test images are used, logit classes to restrict to or None)
        "tasks": {"animals": (ANIMALS, None), "vehicles": (VEHICLES, None), "dogcat": ([3, 5], [3, 5])},
    },
    # Same parent, tasks and donor classes, but each donor may only change a random 40% of the
    # channels of blocks 1 and 2 (block 0 is frozen; the classifier is fully trainable). Each
    # donor's change is therefore exactly sparse and localized, with different, partly
    # overlapping supports. A probe of whether a method exploits localization when it exists.
    "toy-localized": {
        "donors": {"animals": ANIMALS, "vehicles": VEHICLES},
        "skills": {"animals": "animals", "vehicles": "vehicles"},
        "tasks": {"animals": (ANIMALS, None), "vehicles": (VEHICLES, None), "dogcat": ([3, 5], [3, 5])},
        "trainable_frac": 0.4,
        "donor_epochs": 5,
    },
}


def channel_masks(model, frac, seed):
    """{param name: 0/1 mask}: blocks 1 and 2 may change only a random `frac` of their output
    channels (conv weight and bias, norm weight and bias); block 0 is frozen; fc is trainable."""
    rng = np.random.RandomState(seed)
    masks = {}
    for name, p in model.named_parameters():
        masks[name] = torch.ones_like(p) if name.startswith("fc.") else torch.zeros_like(p)
    for i in (1, 2):
        width = model.blocks[i].conv.out_channels
        idx = torch.from_numpy(rng.choice(width, int(round(frac * width)), replace=False))
        for suffix in ("conv.weight", "conv.bias", "norm.weight", "norm.bias"):
            masks[f"blocks.{i}.{suffix}"][idx] = 1.0
    return masks


# ---- data ---------------------------------------------------------------------------------
def load_cifar10(cache="data/cifar10.npz"):
    """{'train_x','train_y','test_x','test_y'}; x is uint8 (N,32,32,3). Downloaded once via datasets."""
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    from datasets import load_dataset

    out = {}
    for split in ("train", "test"):
        ds = load_dataset("uoft-cs/cifar10", split=split)
        out[f"{split}_x"] = np.stack([np.asarray(im.convert("RGB")) for im in ds["img"]]).astype(np.uint8)
        out[f"{split}_y"] = np.asarray(ds["label"], dtype=np.int64)
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def to_tensor(x_uint8):
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


# ---- model --------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm = nn.GroupNorm(8, cout)  # no running statistics, so the model is purely its parameters

    def forward(self, x):
        return F.max_pool2d(F.relu(self.norm(self.conv(x))), 2)


class ToyCNN(nn.Module):
    def __init__(self, widths=(32, 64, 128), n_classes=10):
        super().__init__()
        chans = (3, *widths)
        self.blocks = nn.ModuleList(Block(a, b) for a, b in zip(chans[:-1], chans[1:]))
        self.fc = nn.Linear(widths[-1] * 16, n_classes)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.fc(x.flatten(1))


# ---- training -----------------------------------------------------------------------------
def train(model, x, y, epochs, lr, batch_size=128, seed=0, flip=True, masks=None):
    """masks: optional {param name: 0/1 tensor}; masked-out entries get no update at all
    (gradients zeroed and no weight decay), so their change from the start is exactly zero."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0 if masks else 1e-4)
    params = dict(model.named_parameters())
    steps = epochs * ((len(x) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x[idx], y[idx]
            if flip:
                m = torch.rand(len(idx), generator=g) < 0.5
                xb = torch.where(m.view(-1, 1, 1, 1), xb.flip(3), xb)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            if masks:
                for n, p in params.items():
                    p.grad.mul_(masks[n])
            opt.step()
            sched.step()
    model.eval()
    return model


def _subset(x_u8, y, classes, per_class=None, seed=0):
    rng = np.random.RandomState(seed)
    idx = []
    for c in classes:
        ci = np.where(y == c)[0]
        rng.shuffle(ci)
        idx.extend(ci[:per_class] if per_class else ci)
    idx = np.array(sorted(idx))
    return to_tensor(x_u8[idx]), torch.from_numpy(y[idx])


def build_toy(root, setting="toy-animals-vehicles", seed=0, data=None, parent_per_class=1000,
              parent_epochs=10, donor_epochs=3, log=print, parent_state=None):
    """Train parent + donors, write each as <root>/<id>/model.safetensors. Returns root.

    parent_state: reuse this parent state dict instead of training one (settings that differ only
    in how the donors are trained can share parents)."""
    st = TOY_SETTINGS[setting]
    data = data or load_cifar10()
    donor_epochs = st.get("donor_epochs", donor_epochs)
    torch.manual_seed(seed)
    parent = ToyCNN()
    if parent_state is not None:
        parent.load_state_dict(parent_state)
        parent.eval()
    else:
        x, y = _subset(data["train_x"], data["train_y"], range(10), parent_per_class, seed)
        train(parent, x, y, parent_epochs, 3e-3, seed=seed)
    models = {"base": parent}
    for k, (name, classes) in enumerate(st["donors"].items()):
        d = ToyCNN()
        d.load_state_dict(parent.state_dict())
        xd, yd = _subset(data["train_x"], data["train_y"], classes, None, seed)
        masks = channel_masks(d, st["trainable_frac"], 1000 * (seed + 1) + k) if st.get("trainable_frac") else None
        train(d, xd, yd, donor_epochs, 1e-3, seed=seed + 1, masks=masks)
        models[name] = d
    for mid, m in models.items():
        os.makedirs(os.path.join(root, mid), exist_ok=True)
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(root, mid, "model.safetensors"))
        log(f"saved {mid}")
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump({"setting": setting, "seed": seed, "built": time.time()}, f)
    return root


# ---- tasks --------------------------------------------------------------------------------
class ToyTask:
    """Classification items. restrict: logit classes to choose among (None = all 10)."""

    def __init__(self, name, x, y, restrict=None):
        self.name, self.x, self.y, self.restrict = name, x, y, restrict
        self.kind = "acc"


def make_task_loader(setting, data, dev_frac=0.3, seed=1234):
    """task_loader(name, split) -> ToyTask from the CIFAR test set, with disjoint seeded dev/test slices."""
    st = TOY_SETTINGS[setting]

    def loader(name, split):
        if split not in ("dev", "test"):
            raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
        classes, restrict = st["tasks"][name]
        x, y = _subset(data["test_x"], data["test_y"], classes)
        order = np.random.RandomState(seed).permutation(len(y))
        n_dev = int(len(y) * dev_frac)
        sel = order[:n_dev] if split == "dev" else order[n_dev:]
        return ToyTask(name, x[sel], y[sel], restrict)

    return loader


@torch.no_grad()
def toy_accuracy(model, task, n=None, batch_size=500, detail=False):
    """detail=True adds per-class accuracy, a sparse confusion matrix (true -> predicted counts) and
    the mean logit of each class on this task's images (shows bias between class groups)."""
    x, y = (task.x, task.y) if n is None else (task.x[:n], task.y[:n])
    correct = 0
    preds, logit_sum = [], 0.0
    for i in range(0, len(x), batch_size):
        logits = model(x[i : i + batch_size])
        if task.restrict is not None:
            r = torch.tensor(task.restrict)
            pred = r[logits[:, r].argmax(1)]
        else:
            pred = logits.argmax(1)
        correct += (pred == y[i : i + batch_size]).sum().item()
        preds.append(pred)
        logit_sum = logit_sum + logits.sum(0)
    out = {"acc": correct / len(x), "n": len(x)}
    if detail:
        pred = torch.cat(preds)
        per_class, confusion = {}, {}
        for c in sorted(set(y.tolist())):
            sel = y == c
            per_class[CLASSES[c]] = round((pred[sel] == c).float().mean().item(), 3)
            counts = torch.bincount(pred[sel], minlength=len(CLASSES))
            confusion[CLASSES[c]] = {CLASSES[j]: int(k) for j, k in enumerate(counts) if k > 0}
        out["per_class_acc"] = per_class
        out["confusion"] = confusion
        out["mean_logit"] = {CLASSES[j]: round(float(v) / len(x), 2) for j, v in enumerate(logit_sum)}
    return out


# ---- workspace ----------------------------------------------------------------------------
class ToyWorkspace(Workspace):
    """Workspace for ToyCNN: accuracy scoring and channel/block ablation."""

    rich = False  # set True to make forward/ablate also return per-class accuracy, confusion and mean logits

    def _evaluate(self, task_name, split, n):
        m = toy_accuracy(self.model, self._task(task_name, split), n, detail=self.rich)
        m["score"] = m["acc"]  # higher is better
        return m

    def _hooks_for(self, component):
        m = re.fullmatch(r"L(\d+)(?:\.ch(\d+)(?:-(\d+))?)?", component)
        if not m:
            raise ValueError(f"bad component {component!r}; use L<i>, L<i>.ch<c> or L<i>.ch<a>-<b>")
        i = int(m.group(1))
        blocks = self.model.blocks
        if i >= len(blocks):
            raise ValueError(f"block {i} out of range (model has {len(blocks)})")
        if m.group(2) is None:
            return [blocks[i].register_forward_hook(lambda mod, a, out: torch.zeros_like(out))]
        lo = int(m.group(2))
        hi = int(m.group(3)) if m.group(3) is not None else lo  # inclusive range of output channels
        if not lo <= hi < blocks[i].conv.out_channels:
            raise ValueError(f"channels {lo}-{hi} out of range for block {i}")

        def zero_ch(mod, a, out):
            out = out.clone()
            out[:, lo : hi + 1] = 0
            return out

        return [blocks[i].register_forward_hook(zero_ch)]


def load_toy_workspace(root, setting="toy-animals-vehicles", data=None, forward_budget=25, log_path=None):
    """Workspace over a directory written by build_toy."""
    st = TOY_SETTINGS[setting]
    data = data or load_cifar10()
    dirs = {"base": os.path.join(root, "base"), **{d: os.path.join(root, d) for d in st["donors"]}}
    store = WeightStore(dirs)
    model = ToyCNN()
    model.load_state_dict({n: store.load("base", n) for n in store.names("base")})
    model.eval()
    return ToyWorkspace(store, model, None, make_task_loader(setting, data), forward_budget, log_path=log_path)
