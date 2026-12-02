"""Workspace and kernel: the agent-facing harness for weight-space merging.

Agent-facing tools (exposed in the Kernel namespace):
  names(), load(model, name), delta(model, name)       read weights
  save_merge(name, tensor), drop_merge(name), merged()  write the merge
  forward(task, n=None)                                 score the current merge on a dev set (budgeted)
  ablate(model, components, task, n=None)               zero-ablate donor components (budgeted)
  budget()                                              passes used / remaining
  ops                                                   merge_ops (avg, task_arithmetic, ties, dare, slerp)

Harness-only (not exposed): eval_model, final_test, access_log.
Rules for the agent (not enforced here): no gradient training, do not reimplement the forward pass.
"""
import contextlib
import io
import json
import re
import time
import traceback

import numpy as np
import torch

from . import merge_ops, scoring


class BudgetExceeded(Exception):
    pass


class Workspace:
    def __init__(self, store, model, tok, task_loader, forward_budget=25, batch_size=4, max_len=384, log_path=None):
        """store: WeightStore with a 'base' model plus donors. model: HF causal LM already holding
        base weights, with an untied lm_head (see load_workspace). task_loader(name, split) -> Task."""
        self.store, self.model, self.tok = store, model, tok
        self.task_loader = task_loader
        self.forward_budget = forward_budget
        self.batch_size, self.max_len = batch_size, max_len
        self.log_path = log_path
        self.used = 0
        self._params = dict(model.named_parameters())
        self._applied = {n: ("base",) for n in self._params}
        self._merges = {}  # name -> (version, tensor)
        self._ver = 0
        self._tasks = {}
        self._log_events = []
        cfg = getattr(model, "config", None)  # absent for non-transformer models (see toy.py)
        self._head_dim = (
            getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads if cfg is not None else None
        )

    # ---- logging -----------------------------------------------------------------
    def _log(self, event, **kw):
        rec = {"t": time.time(), "event": event, **kw}
        self._log_events.append(rec)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def access_log(self):
        return list(self._log_events)

    # ---- reading -----------------------------------------------------------------
    def names(self):
        self._log("names")
        return self.store.names("base")

    def _get(self, model, name):
        if model == "merge":
            return self._merges[name][1].clone() if name in self._merges else self.store.load("base", name)
        return self.store.load(model, name)

    def load(self, model, name):
        """float32 tensor from 'base', a donor id, or 'merge' (current merge, else base)."""
        self._log("load", model=model, name=name)
        return self._get(model, name)

    def delta(self, model, name):
        self._log("delta", model=model, name=name)
        return self._get(model, name) - self.store.load("base", name)

    # ---- writing -----------------------------------------------------------------
    def save_merge(self, name, tensor):
        if name not in self._params:
            raise KeyError(f"unknown parameter {name!r}")
        if tuple(tensor.shape) != tuple(self._params[name].shape):
            raise ValueError(f"shape {tuple(tensor.shape)} != {tuple(self._params[name].shape)} for {name}")
        self._ver += 1
        self._merges[name] = (self._ver, tensor.detach().to(torch.float32).clone())
        self._log("save_merge", name=name)

    def drop_merge(self, name):
        self._merges.pop(name, None)
        self._log("drop_merge", name=name)

    def merged(self):
        return sorted(self._merges)

    # ---- budget ------------------------------------------------------------------
    def budget(self):
        return {"used": self.used, "remaining": self.forward_budget - self.used, "total": self.forward_budget}

    def _charge(self, k):
        if self.used + k > self.forward_budget:
            raise BudgetExceeded(f"need {k} passes, {self.forward_budget - self.used} remaining")
        self.used += k

    # ---- weight swapping -----------------------------------------------------------
    def _key_merged(self, name):
        return ("merge", self._merges[name][0]) if name in self._merges else ("base",)

    def _tensor_for(self, key, name):
        if key[0] == "merge":
            return self._merges[name][1]
        return self.store.load(key[0], name)

    @torch.no_grad()
    def _set_weights(self, key_fn):
        for name, p in self._params.items():
            key = key_fn(name)
            if self._applied[name] != key:
                p.data.copy_(self._tensor_for(key, name))
                self._applied[name] = key

    # ---- scoring -------------------------------------------------------------------
    def _task(self, name, split):
        k = (name, split)
        if k not in self._tasks:
            self._tasks[k] = self.task_loader(name, split)
        return self._tasks[k]

    def _evaluate(self, task_name, split, n):
        task = self._task(task_name, split)
        m = scoring.evaluate(self.model, self.tok, task, n, self.batch_size, self.max_len)
        m["score"] = scoring.primary(task, m)  # higher is better
        return m

    def forward(self, task, n=None):
        """Score the current merge on the task's dev set. Costs one pass."""
        self._task(task, "dev")  # an unknown task fails here, before anything is charged
        self._charge(1)
        self._log("forward", task=task, n=n, n_merged=len(self._merges))
        self._set_weights(self._key_merged)
        return self._evaluate(task, "dev", n)

    # ---- ablation ------------------------------------------------------------------
    def _hooks_for(self, component):
        """component: 'L{i}.mlp', 'L{i}.attn' or 'L{i}.attn.h{h}'."""
        m = re.fullmatch(r"L(\d+)\.(mlp|attn)(?:\.h(\d+))?", component)
        if not m:
            raise ValueError(f"bad component {component!r}; use L<i>.mlp, L<i>.attn or L<i>.attn.h<h>")
        i, kind, h = int(m.group(1)), m.group(2), m.group(3)
        layers = self.model.model.layers
        if i >= len(layers):
            raise ValueError(f"layer {i} out of range (model has {len(layers)})")
        layer = layers[i]
        if kind == "mlp":
            if h is not None:
                raise ValueError("mlp has no heads")
            return [layer.mlp.register_forward_hook(lambda mod, a, out: torch.zeros_like(out))]
        if h is None:
            def zero_attn(mod, a, out):
                if isinstance(out, tuple):
                    return (torch.zeros_like(out[0]),) + tuple(out[1:])
                return torch.zeros_like(out)
            return [layer.self_attn.register_forward_hook(zero_attn)]
        h, hd = int(h), self._head_dim
        if h >= self.model.config.num_attention_heads:
            raise ValueError(f"head {h} out of range")

        def zero_head(mod, args):
            x = args[0].clone()
            x[..., h * hd : (h + 1) * hd] = 0
            return (x,) + tuple(args[1:])

        return [layer.self_attn.o_proj.register_forward_pre_hook(zero_head)]

    def _ablated_eval(self, model_id, component, task, split, n):
        self._set_weights(lambda _n: (model_id,))
        hooks = [] if component is None else self._hooks_for(component)
        try:
            return self._evaluate(task, split, n)
        finally:
            for h in hooks:
                h.remove()

    def ablate(self, model, components, task, n=None):
        """Zero-ablate each component of a donor (or 'base') and score on the dev set.

        Costs len(components) + 1 passes (the +1 is the unablated reference).
        Returns {'reference': metrics, component: {'score':..., 'drop':...}}; drop > 0 means
        the component mattered (score = higher is better).
        """
        components = list(components)
        for c in components:
            self._hooks_for(c)[0].remove()  # validate names before charging
        self._task(task, "dev")  # unknown task fails before charging
        self._charge(len(components) + 1)
        self._log("ablate", model=model, components=components, task=task, n=n)
        ref = self._ablated_eval(model, None, task, "dev", n)
        out = {"reference": ref}
        for c in components:
            m = self._ablated_eval(model, c, task, "dev", n)
            out[c] = {"score": m["score"], "drop": ref["score"] - m["score"], "metrics": m}
        return out

    # ---- harness-only ----------------------------------------------------------------
    def eval_model(self, model_id, task, split="dev", n=None):
        """Score an unmodified model ('base' or a donor). Not charged; not for the agent."""
        self._set_weights(lambda _n: (model_id,))
        return self._evaluate(task, split, n)

    def eval_gsm8k_accuracy(self, model_id, n=50, split="dev", max_new_tokens=256, batch_size=8, prefix=""):
        """Greedy-generation final-answer accuracy on GSM8K items. Harness-only, not charged."""
        self._set_weights(lambda _n: (model_id,))
        items = self._task("gsm8k", split).items[:n]
        return scoring.gsm8k_accuracy(self.model, self.tok, items, max_new_tokens, batch_size, prefix)

    def final_test(self, task, n=None):
        """Score the final merge on the held-out test split. Not charged; not for the agent."""
        self._set_weights(self._key_merged)
        return self._evaluate(task, "test", n)


class Kernel:
    """Persistent Python session exposing only the agent-facing tools."""

    def __init__(self, ws, max_output=10_000):
        self.max_output = max_output
        self.ns = {
            "torch": torch,
            "np": np,
            "ops": merge_ops,
            "names": ws.names,
            "load": ws.load,
            "delta": ws.delta,
            "save_merge": ws.save_merge,
            "drop_merge": ws.drop_merge,
            "merged": ws.merged,
            "forward": ws.forward,
            "ablate": ws.ablate,
            "budget": ws.budget,
        }

    def run(self, code):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), torch.no_grad():
            try:
                exec(compile(code, "<kernel>", "exec"), self.ns)
            except BaseException as e:  # noqa: BLE001 - report everything back to the agent
                # show only frames from the agent's code, then the exception line
                frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "<kernel>"]
                if frames:
                    buf.write("Traceback (most recent call last):\n")
                    buf.write("".join(traceback.format_list(frames)))
                buf.write("".join(traceback.format_exception_only(type(e), e)))
        out = buf.getvalue()
        if len(out) > self.max_output:
            out = out[: self.max_output] + f"\n[output truncated at {self.max_output} chars]"
        return out


def load_workspace(parent_dir, donor_dirs, task_loader, forward_budget=25, batch_size=4, max_len=384, log_path=None):
    """parent_dir: local dir of the parent model. donor_dirs: {donor_id: local dir}.

    Loads the parent in float32 on CPU and unties lm_head so donors with a separate
    lm_head can be represented.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .store import WeightStore

    store = WeightStore({"base": parent_dir, **donor_dirs})
    model = AutoModelForCausalLM.from_pretrained(parent_dir, torch_dtype=torch.float32)
    model.eval()
    if model.config.tie_word_embeddings:
        model.config.tie_word_embeddings = False
        model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone())
    tok = AutoTokenizer.from_pretrained(parent_dir)
    return Workspace(store, model, tok, task_loader, forward_budget, batch_size, max_len, log_path)
