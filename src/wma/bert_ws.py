"""Workspace for merging GLUE-fine-tuned bert-base-uncased encoders (same harness as the toy and LM settings).

The merge is over the encoder (embeddings, 12 layers, pooler: 199 tensors); each task keeps its own
fine-tuned classifier head. forward(task) runs the merged encoder + that task's head on the task's
dev slice and returns the metric and `score` = metric / that task's own donor's metric on the same
slice (1.0 = as good as the specialist). Components for ablate: 'L<i>.attn' and 'L<i>.mlp' (the
sublayer's output projection is zeroed, so the residual stream passes through unchanged).
"""
import re

import numpy as np
import torch

from . import bert_glue as G
from .runtime import Workspace

# examples per task: (dev, test). Dev and test are disjoint slices of the GLUE validation split,
# which the donors never trained on.
SIZES = {"cola": (150, 400), "sst2": (150, 400), "mrpc": (150, 258), "rte": (100, 177),
         "stsb": (150, 400), "qqp": (150, 400), "mnli": (150, 400), "qnli": (150, 400)}


class MemStore:
    """WeightStore-like access to in-memory tensors: {model_id: {name: tensor}}."""

    def __init__(self, tensors):
        self.t = tensors

    def models(self):
        return list(self.t)

    def names(self, model="base"):
        return sorted(self.t[model])

    def has_own(self, model, name):
        return name in self.t[model]

    def load(self, model, name):
        return self.t[model][name].to(torch.float32)


class GlueTask:
    def __init__(self, name, a, b, y):
        self.name, self.a, self.b, self.y = name, a, b, y
        self.kind = "acc"


class BertWorkspace(Workspace):
    prompt_kind = "bert"
    candidates_text = ("Your merge is compared with standard merging methods (simple averaging, task arithmetic, "
                       "TIES, DARE) that had the same forward-pass budget.")
    ref = None

    def __init__(self, store, model, tok, heads, tasks, forward_budget, log_path=None):
        super().__init__(store, model, tok, self._load_task, forward_budget, log_path=log_path)
        self.heads, self.skill_tasks = heads, list(tasks)
        self._ref = {}

    def _load_task(self, name, split):
        if name not in self.skill_tasks:
            raise KeyError(f"unknown task {name!r}; tasks are {self.skill_tasks}")
        n_dev, n_test = SIZES[name]
        a, b, y = G.load_val(name, n_dev + n_test)
        sl = slice(0, n_dev) if split == "dev" else slice(n_dev, n_dev + n_test)
        if split not in ("dev", "test"):
            raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
        return GlueTask(name, a[sl], b[sl] if b else None, y[sl])

    @torch.no_grad()
    def _metric(self, name, split, n):
        task = self._task(name, split)
        a, b, y = task.a, task.b, task.y
        if n:
            a, b, y = a[:n], (b[:n] if b else None), y[:n]
        W, bias = self.heads[name]
        outs = []
        for i in range(0, len(a), 50):
            enc = G.encode(self.tok, a[i : i + 50], b[i : i + 50] if b else None)
            outs.append(self.model(**enc).pooler_output @ W.T + bias)
        return G.metric(name, torch.cat(outs), y), len(y)

    def calibrate(self, cache=None):
        """Own-donor metric on each task's full dev and test slice (uncharged). Cached on disk if `cache`."""
        import json
        import os

        if cache and os.path.exists(cache):
            self._ref = {tuple(k.split("|")): v for k, v in json.load(open(cache)).items()}
            if all((t, sp) in self._ref for t in self.skill_tasks for sp in ("dev", "test")):
                return self._ref
        self._ref = {}
        for t in self.skill_tasks:
            self._set_weights(lambda _n, t=t: (t,))
            for sp in ("dev", "test"):
                self._ref[(t, sp)] = self._metric(t, sp, None)[0]
        self._set_weights(lambda _n: ("base",))
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            json.dump({"|".join(k): v for k, v in self._ref.items()}, open(cache, "w"))
        return self._ref

    def _evaluate(self, task_name, split, n):
        metric, k = self._metric(task_name, split, n)
        score = metric / self._ref[(task_name, split)]  # relative to the specialist on the full slice
        return {"metric": metric, "n": k, "score": score, "acc": score}

    def _hooks_for(self, component):
        m = re.fullmatch(r"L(\d+)\.(attn|mlp)", component)
        if not m:
            raise ValueError(f"bad component {component!r}; use L<i>.attn or L<i>.mlp (i in 0..11)")
        i = int(m.group(1))
        layers = self.model.encoder.layer
        if i >= len(layers):
            raise ValueError(f"layer {i} out of range (model has {len(layers)})")
        mod = layers[i].attention.output.dense if m.group(2) == "attn" else layers[i].output.dense
        return [mod.register_forward_hook(lambda md, a, out: torch.zeros_like(out))]


def load_bert_workspace(tasks, forward_budget=40, log_path=None):
    """Base = pretrained bert-base-uncased encoder; donors = JeremiahZ/bert-base-uncased-<task> for each task."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertModel

    tok = AutoTokenizer.from_pretrained(G.BASE)
    model = BertModel.from_pretrained(G.BASE).eval()
    tensors = {"base": {k: v.detach().clone() for k, v in model.state_dict().items() if "position_ids" not in k}}
    heads = {}
    for t in tasks:
        d = AutoModelForSequenceClassification.from_pretrained(G.DONOR.format(task=t)).eval()
        sd = d.state_dict()
        tensors[t] = {k[5:]: v.detach().clone() for k, v in sd.items() if k.startswith("bert.") and "position_ids" not in k}
        heads[t] = (sd["classifier.weight"].detach().clone(), sd["classifier.bias"].detach().clone())
        del d
    for t in tasks:
        assert set(tensors[t]) == set(tensors["base"]), f"{t}: tensor names differ from base"
    ws = BertWorkspace(MemStore(tensors), model, tok, heads, tasks, forward_budget, log_path)
    ws.calibrate(f"runs/bert_ref_{'-'.join(tasks)}.json")
    return ws
