"""Lazy, read-only access to the weights of several same-architecture models."""
import json
import os

import torch
from safetensors import safe_open

TIED_FALLBACK = {"lm_head.weight": "model.embed_tokens.weight"}


class WeightStore:
    """dirs: {model_id: directory containing safetensors (single file or sharded)}."""

    def __init__(self, dirs):
        self.dirs = dict(dirs)
        self._index = {m: self._build_index(d) for m, d in self.dirs.items()}

    @staticmethod
    def _build_index(d):
        idx_path = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                wm = json.load(f)["weight_map"]
            return {name: os.path.join(d, fn) for name, fn in wm.items()}
        path = os.path.join(d, "model.safetensors")
        with safe_open(path, "pt") as f:
            return {name: path for name in f.keys()}

    def models(self):
        return list(self.dirs)

    def names(self, model="base"):
        """Tensor names; a tied lm_head is listed even if not stored."""
        out = set(self._index[model])
        for alias, src in TIED_FALLBACK.items():
            if alias not in out and src in out:
                out.add(alias)
        return sorted(out)

    def has_own(self, model, name):
        """True if the model stores this tensor itself (not via the tied fallback)."""
        return name in self._index[model]

    def load(self, model, name):
        """float32 CPU tensor. A missing tied lm_head falls back to the embedding."""
        idx = self._index[model]
        if name not in idx:
            alias = TIED_FALLBACK.get(name)
            if alias is None or alias not in idx:
                raise KeyError(f"{model}: no tensor {name!r}")
            name = alias
        with safe_open(idx[name], "pt") as f:
            return f.get_tensor(name).to(torch.float32)
