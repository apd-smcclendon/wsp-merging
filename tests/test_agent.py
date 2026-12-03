import pytest
from test_toy import SETTING, fake_data  # noqa: F401  (pytest puts tests/ on sys.path)

from wma.agent import CODE_RE, load_env, run_agent, show_last_expression
from wma.agent_prompt import build_prompt
from wma.toy import TOY_SETTINGS, build_toy, load_toy_workspace


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("agent_toy"))
    data = fake_data()
    build_toy(root, SETTING, seed=0, data=data, parent_per_class=20, parent_epochs=2, donor_epochs=1, log=lambda m: None)
    return root, data


class Scripted:
    """Fake model: replays fixed replies, records the messages it was shown."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages):
        self.seen.append([m["content"] for m in messages])
        return self.replies.pop(0), {"prompt": 10, "completion": 5}


def test_show_last_expression_and_code_regex():
    assert "print(repr(" in show_last_expression("x = 1\nx + 1")
    assert show_last_expression("x = 1") == "x = 1"
    assert show_last_expression("def broken(:") == "def broken(:"  # syntax errors reach the kernel
    assert CODE_RE.findall("text\n```python\nprint(1)\n```\nmore") == ["print(1)\n"]


def test_load_env_does_not_override(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# c\nWMA_TEST_A=1\nWMA_TEST_B='two'\n")
    monkeypatch.setenv("WMA_TEST_A", "keep")
    monkeypatch.delenv("WMA_TEST_B", raising=False)
    load_env(str(f))
    import os

    assert os.environ["WMA_TEST_A"] == "keep" and os.environ["WMA_TEST_B"] == "two"


def test_prompt_mentions_budget_and_tools(toy):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=48)
    p = build_prompt(ws, max_runs=100, max_turns=40)
    assert "48 forward passes" in p and "ablate(model, components, task" in p
    assert "{budget}" not in p and "{n_params" not in p and "{max_turns}" not in p and "{{" not in p


def test_agent_session_end_to_end(toy, tmp_path):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=10)
    llm = Scripted(
        [
            "Plan: average the deltas.\n```python\nfor n in names():\n    save_merge(n, load('base', n) + 0.5*(delta('animals', n) + delta('vehicles', n)))\nforward('animals')\n```",
            "Oops, a bug on purpose.\n```python\nforward('nonexistent')\n```",
            "Done. I used task arithmetic with scale 0.5.",
        ]
    )
    res = run_agent(ws, llm, list(TOY_SETTINGS[SETTING]["tasks"]), max_turns=10, out_dir=str(tmp_path), log=lambda m: None)
    assert res["ended"] == "agent_finished" and res["turns"] == 3 and res["runs"] == 2
    assert res["merged_tensors"] == len(ws.names()) and res["budget"]["used"] == 1
    assert set(res["test"]) == {"animals", "vehicles", "dogcat"}
    assert res["usage"] == {"prompt": 30, "completion": 15}
    # the agent saw its first result and the error from the bad task name, plus the passes line
    fed_back = llm.seen[1][-1]
    assert "OUTPUT of Python run 1" in fed_back and "Forward passes used: 1 of 10" in fed_back
    assert "Traceback" in llm.seen[2][-1]
    assert (tmp_path / "transcript.jsonl").exists() and (tmp_path / "result.json").exists()


def test_rich_feedback(toy):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=10)
    plain = ws.forward("animals")
    assert "confusion" not in plain and "per_class_acc" not in plain
    assert "per_class_acc" not in build_prompt(ws, 100, 10)
    ws.rich = True
    r = ws.forward("animals")
    assert r["acc"] == plain["acc"]  # same score, extra detail only
    assert set(r["per_class_acc"]) <= {"bird", "cat", "deer", "dog", "frog", "horse"}
    assert sum(sum(v.values()) for v in r["confusion"].values()) == r["n"]
    assert len(r["mean_logit"]) == 10 and "per_class_acc" in build_prompt(ws, 100, 10)


def test_agent_stops_at_max_turns(toy):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=10)
    llm = Scripted(["```python\nbudget()\n```"] * 3)
    res = run_agent(ws, llm, ["animals"], max_turns=3, log=lambda m: None)
    assert res["ended"] == "max_turns" and res["runs"] == 3


def test_refine_candidates_scripted_and_agent(toy, tmp_path):
    from wma import refine

    root, data = toy
    st = TOY_SETTINGS[SETTING]
    donors = list(st["donors"])
    skills = [st["skills"][d] for d in donors]
    make_ws = lambda b: load_toy_workspace(root, SETTING, data, forward_budget=b)  # noqa: E731
    cands = refine.make_candidates(make_ws, donors, skills, ["ties", "slerp"], 12)
    assert set(cands) == {"ties", "slerp"} and all("tensors" in c and "test_mean" in c for c in cands.values())
    best = refine.best_by_dev(cands)
    assert cands[best]["dev"] == max(c["dev"] for c in cands.values())

    # the agent's view carries dev scores and tensors but no test information
    view = refine.candidates_view(cands)
    assert set(view[best]) == {"dev", "dev_mean", "config", "tensors"}
    prompt = build_prompt(make_ws(10), 100, 20, view, best)
    assert "STARTING POINTS" in prompt and best in prompt and "test_mean" not in prompt

    # scripted refinement respects its budget and never reports worse dev than the start
    w = make_ws(10)
    r = refine.scripted_refine(w, cands[best]["tensors"], cands[best]["dev"], skills)
    assert w.budget()["used"] <= 10 and r["tried"] <= 5 and r["dev"] >= cands[best]["dev"]

    # agent session starts with the best candidate installed and sees `candidates` in the kernel
    ws = make_ws(10)
    llm = Scripted(["```python\nprint(sorted(candidates), len(merged()))\n```", "Keeping the start."])
    res = run_agent(ws, llm, ["animals", "vehicles"], max_turns=5, log=lambda m: None, candidates=view, init_best=best)
    assert res["ended"] == "agent_finished" and res["merged_tensors"] == len(ws.names()) and res["budget"]["used"] == 0
    assert "['slerp', 'ties'] 14" in llm.seen[1][-1]
    # submitting the installed start unchanged gives exactly the start's held-out score
    assert sum(res["test"][t] for t in skills) / 2 == pytest.approx(cands[best]["test_mean"])
