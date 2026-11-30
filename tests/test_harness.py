import copy
import random

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from wma import merge_ops
from wma.runtime import BudgetExceeded, Kernel, Workspace
from wma.scoring import Task
from wma.store import WeightStore


class CharTok:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 60 + 2 for c in text]


def make_tasks():
    rng = random.Random(0)
    words = ["alpha", "beta", "gamma", "delta", "eps", "zeta"]

    def sent():
        return " ".join(rng.choice(words) for _ in range(6))

    nll = Task("t_nll", "nll", [(sent(), " " + sent()) for _ in range(6)])
    mc = Task("t_mc", "mc", [(sent(), [" " + sent() for _ in range(3)], rng.randrange(3)) for _ in range(6)])
    return {"t_nll": nll, "t_mc": mc}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    base = Qwen3ForCausalLM(cfg).eval()
    base.save_pretrained(root / "base", safe_serialization=True)

    # donor A: tied, perturbed layer-0 MLP
    a = copy.deepcopy(base)
    with torch.no_grad():
        a.model.layers[0].mlp.up_proj.weight.add_(0.2 * torch.randn_like(a.model.layers[0].mlp.up_proj.weight))
    a.save_pretrained(root / "A", safe_serialization=True)

    # donor B: untied lm_head that differs from the embedding, perturbed layer-1 attention
    cfg_b = copy.deepcopy(cfg)
    cfg_b.tie_word_embeddings = False
    b = Qwen3ForCausalLM(cfg_b).eval()
    b.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        b.lm_head.weight.copy_(base.model.embed_tokens.weight + 0.1 * torch.randn_like(b.lm_head.weight))
        b.model.layers[1].self_attn.q_proj.weight.add_(0.2 * torch.randn_like(b.model.layers[1].self_attn.q_proj.weight))
    b.save_pretrained(root / "B", safe_serialization=True)
    return root, cfg


def make_ws(tiny, budget=50):
    root, cfg = tiny
    store = WeightStore({"base": str(root / "base"), "A": str(root / "A"), "B": str(root / "B")})
    model = Qwen3ForCausalLM.from_pretrained(str(root / "base"), torch_dtype=torch.float32).eval()
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone())
    tasks = make_tasks()
    return Workspace(store, model, CharTok(), lambda n, s: tasks[n], forward_budget=budget, batch_size=3, max_len=64)


def test_store_names_and_tied_fallback(tiny):
    root, _ = tiny
    s = WeightStore({"base": str(root / "base"), "A": str(root / "A"), "B": str(root / "B")})
    assert "lm_head.weight" in s.names("A")
    assert not s.has_own("A", "lm_head.weight")  # tied donor does not store it
    assert s.has_own("B", "lm_head.weight")
    assert torch.equal(s.load("A", "lm_head.weight"), s.load("A", "model.embed_tokens.weight"))
    assert not torch.equal(s.load("B", "lm_head.weight"), s.load("B", "model.embed_tokens.weight"))


def test_delta_nonzero_only_where_perturbed(tiny):
    ws = make_ws(tiny)
    up = "model.layers.0.mlp.up_proj.weight"
    other = "model.layers.1.mlp.up_proj.weight"
    assert ws.delta("A", up).abs().sum() > 0
    assert ws.delta("A", other).abs().sum() == 0


def test_empty_merge_equals_base_and_full_merge_equals_donor(tiny):
    ws = make_ws(tiny)
    base = ws.eval_model("base", "t_nll")["nll"]
    assert ws.forward("t_nll")["nll"] == pytest.approx(base, rel=1e-5)
    for n in ws.store.names("A"):
        ws.save_merge(n, ws.load("A", n))
    donor = ws.eval_model("A", "t_nll")["nll"]
    assert ws.forward("t_nll")["nll"] == pytest.approx(donor, rel=1e-5)
    assert donor != pytest.approx(base, rel=1e-3)
    for n in ws.merged():
        ws.drop_merge(n)
    assert ws.forward("t_nll")["nll"] == pytest.approx(base, rel=1e-5)  # restored


def test_untied_lm_head_donor_scores_differently_from_tied_fallback(tiny):
    ws = make_ws(tiny)
    # B differs from base in lm_head and layer-1 q_proj; full donor eval must reflect its own lm_head
    b = ws.eval_model("B", "t_nll")["nll"]
    assert b != pytest.approx(ws.eval_model("base", "t_nll")["nll"], rel=1e-3)


def test_budget_enforced(tiny):
    ws = make_ws(tiny, budget=2)
    ws.forward("t_nll")
    ws.forward("t_nll")
    with pytest.raises(BudgetExceeded):
        ws.forward("t_nll")
    assert ws.budget() == {"used": 2, "remaining": 0, "total": 2}


def test_save_merge_validates(tiny):
    ws = make_ws(tiny)
    with pytest.raises(KeyError):
        ws.save_merge("nope", torch.zeros(1))
    with pytest.raises(ValueError):
        ws.save_merge("model.norm.weight", torch.zeros(3))


def test_ablation(tiny):
    ws = make_ws(tiny)
    before = ws.eval_model("A", "t_nll")["score"]
    res = ws.ablate("A", ["L0.mlp", "L1.attn", "L1.attn.h0"], "t_nll")
    assert res["reference"]["score"] == pytest.approx(before, rel=1e-5)
    assert abs(res["L0.mlp"]["drop"]) > 0
    assert ws.budget()["used"] == 4  # 3 components + reference
    # hooks removed: unablated eval unchanged afterwards
    assert ws.eval_model("A", "t_nll")["score"] == pytest.approx(before, rel=1e-5)
    # zeroing every head of a layer equals zeroing its attention output (o_proj has no bias)
    heads = [f"L1.attn.h{h}" for h in range(4)]
    allh = ws._ablated_eval("A", None, "t_nll", "dev", None)  # reference
    ws._set_weights(lambda _n: ("A",))
    hooks = [h for c in heads for h in ws._hooks_for(c)]
    try:
        s_heads = ws._evaluate("t_nll", "dev", None)["score"]
    finally:
        for h in hooks:
            h.remove()
    s_attn = ws._ablated_eval("A", "L1.attn", "t_nll", "dev", None)["score"]
    assert s_heads == pytest.approx(s_attn, rel=1e-4)
    assert allh["score"] != pytest.approx(s_attn, rel=1e-4)


def test_ablation_bad_component_not_charged(tiny):
    ws = make_ws(tiny, budget=10)
    with pytest.raises(ValueError):
        ws.ablate("A", ["L0.mlp", "L9.mlp"], "t_nll")
    assert ws.budget()["used"] == 0


def test_mc_task_runs(tiny):
    ws = make_ws(tiny)
    m = ws.forward("t_mc")
    assert 0.0 <= m["acc"] <= 1.0 and m["score"] == m["acc"]


def test_kernel_persistence_errors_and_truncation(tiny):
    ws = make_ws(tiny)
    k = Kernel(ws, max_output=200)
    assert k.run("x = 41\nprint(len(names()) > 5)").strip() == "True"
    assert k.run("print(x + 1)").strip() == "42"
    assert "ZeroDivisionError" in k.run("1/0")
    assert k.run("print(x)").strip() == "41"  # still alive after an error
    assert "truncated" in k.run("print('a' * 1000)")
    out = k.run(
        "n='model.layers.0.mlp.up_proj.weight'\n"
        "save_merge(n, ops.avg([load('A', n), load('B', n)]))\n"
        "print(merged(), forward('t_nll')['nll'] > 0)"
    )
    assert "up_proj" in out and "True" in out
    events = [e["event"] for e in ws.access_log()]
    assert "load" in events and "save_merge" in events and "forward" in events


def test_merge_ops():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    assert torch.allclose(merge_ops.avg([a, b]), torch.tensor([0.5, 0.5]))
    assert torch.allclose(merge_ops.task_arithmetic(torch.zeros(2), [a, b], [2.0, 3.0]), torch.tensor([2.0, 3.0]))
    assert torch.allclose(merge_ops.slerp(a, b, 0.0), a, atol=1e-6)
    assert torch.allclose(merge_ops.slerp(a, b, 1.0), b, atol=1e-6)
    mid = merge_ops.slerp(a, b, 0.5)
    assert mid.norm() == pytest.approx(1.0, rel=1e-5)
    # TIES: conflicting signs resolve to the larger-mass sign, small entries trimmed
    d1 = torch.tensor([5.0, -1.0, 0.1, 0.0])
    d2 = torch.tensor([3.0, 4.0, 0.0, 0.2])
    out = merge_ops.ties([d1, d2], density=0.5)
    assert out[0] == pytest.approx(4.0)  # both agree: mean of 5 and 3
    assert out[1] == pytest.approx(4.0)  # d1's -1 trimmed, only +4 survives
    assert out[2] == 0.0 and out[3] == 0.0
    # DARE: expectation preserved, p fraction dropped
    big = torch.ones(100_000)
    dd = merge_ops.dare(big, p=0.9, seed=1)
    assert dd.mean() == pytest.approx(1.0, rel=0.05)
    assert (dd == 0).float().mean() == pytest.approx(0.9, abs=0.01)
