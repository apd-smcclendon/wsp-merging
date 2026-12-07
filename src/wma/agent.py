"""LLM agent loop over the Kernel: the model writes ```python blocks, we run them, we feed the output back.

The model call is a plain function `llm(messages) -> (text, usage)`, so tests use a scripted fake
and real runs use `OpenAIChat`. The API key is read from the OPENAI_API_KEY environment variable
or a gitignored .env file in the repo root; it is never printed or logged.
"""
import ast
import json
import os
import re
import time

from .agent_prompt import build_prompt
from .runtime import Kernel

CODE_RE = re.compile(r"```python[ \t]*\r?\n(.*?)```", re.S)


def load_env(path=".env"):
    """Set variables from a KEY=VALUE file into os.environ (existing variables win)."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class OpenAIChat:
    """Chat Completions caller. Reasoning-model options are passed only if given."""

    def __init__(self, model, reasoning_effort=None):
        from openai import OpenAI  # lazy: tests do not need the package or a key

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set (put it in .env or the environment)")
        self.client, self.model, self.reasoning_effort = OpenAI(), model, reasoning_effort

    def __call__(self, messages):
        kw = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        r = self.client.chat.completions.create(model=self.model, messages=messages, **kw)
        u = r.usage
        usage = {"prompt": u.prompt_tokens, "completion": u.completion_tokens} if u else {}
        return r.choices[0].message.content or "", usage


def show_last_expression(code):
    """If the last statement is an expression, print its value (notebook behaviour)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # let the kernel report the syntax error
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body.pop()
        assign = ast.Assign(targets=[ast.Name("_last_value", ast.Store())], value=last.value)
        show = ast.parse("if _last_value is not None: print(repr(_last_value))").body[0]
        tree.body += [ast.fix_missing_locations(ast.copy_location(assign, last)), show]
        return ast.unparse(ast.fix_missing_locations(tree))
    return code


def run_agent(ws, llm, task_names, max_turns=40, max_runs=100, out_dir=None, log=print,
              candidates=None, init_best=None):
    """Run one session. Returns a result dict (final held-out test accuracy of the saved merge).

    Refinement mode: candidates is refine.candidates_view(...) (dev scores and tensors, no test
    scores). It is exposed to the kernel as `candidates`, and the candidate named init_best is
    installed as the starting merge before the session (not charged).
    """
    kernel = Kernel(ws)
    if candidates:
        kernel.ns["candidates"] = candidates
        for n, t in candidates[init_best]["tensors"].items():
            ws.save_merge(n, t)
    system = build_prompt(ws, max_runs, max_turns, candidates, init_best)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "Begin."}]
    transcript, runs, usage_total, ended = [], 0, {"prompt": 0, "completion": 0}, "max_turns"

    for turn in range(1, max_turns + 1):
        text, usage = llm(messages)
        for k in usage_total:
            usage_total[k] += usage.get(k, 0)
        messages.append({"role": "assistant", "content": text})
        blocks = CODE_RE.findall(text)
        transcript.append({"turn": turn, "assistant": text, "usage": usage})
        if not blocks:
            ended = "agent_finished"
            log(f"turn {turn}: no code block, session ends")
            break
        if runs >= max_runs:
            ended = "max_runs"
            break
        runs += 1
        out = kernel.run(show_last_expression(blocks[0]))
        b = ws.budget()
        note = "" if len(blocks) == 1 else "\n(Only the first python block was run.)"
        feedback = (
            f"OUTPUT of Python run {runs} of at most {max_runs}:\n```\n{out.rstrip()}\n```{note}\n"
            f"Forward passes used: {b['used']} of {b['total']}. Tensors in merge: {len(ws.merged())} of {len(ws.names())}."
        )
        messages.append({"role": "user", "content": feedback})
        transcript[-1]["output"] = out
        log(f"turn {turn}: run {runs}, passes {b['used']}/{b['total']}, merge tensors {len(ws.merged())}")

    detail = {t: ws.final_test(t) for t in task_names}
    test = {t: (m["acc"] if "acc" in m else m["score"]) for t, m in detail.items()}  # toy: accuracy; LM: score
    result = {
        "ended": ended,
        "turns": len(transcript),
        "runs": runs,
        "budget": ws.budget(),
        "merged_tensors": len(ws.merged()),
        "test": test,
        "test_detail": detail,
        "usage": usage_total,
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "transcript.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"system": system}) + "\n")
            for rec in transcript:
                f.write(json.dumps(rec) + "\n")
        with open(os.path.join(out_dir, "access_log.json"), "w") as f:
            json.dump(ws.access_log(), f)
        with open(os.path.join(out_dir, "result.json"), "w") as f:
            json.dump(result, f, indent=2)
    return result
