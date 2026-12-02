import numpy as np
import pytest
import torch

from wma.runtime import BudgetExceeded, Kernel
from wma.toy import TOY_SETTINGS, ToyCNN, build_toy, load_toy_workspace, make_task_loader, toy_accuracy

SETTING = "toy-animals-vehicles"


def fake_data(n_per_class=30, seed=0):
    """Random images with a class-dependent colour offset, so a CNN can learn something quickly."""
    rng = np.random.RandomState(seed)

    def split(n):
        y = np.repeat(np.arange(10), n)
        x = rng.randint(0, 256, size=(len(y), 32, 32, 3)).astype(np.float32)
        x[..., 0] = np.clip(x[..., 0] * 0.3 + y[:, None, None] * 25, 0, 255)
        return x.astype(np.uint8), y.astype(np.int64)

    tx, ty = split(n_per_class)
    ex, ey = split(n_per_class)
    return {"train_x": tx, "train_y": ty, "test_x": ex, "test_y": ey}


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("toy"))
    data = fake_data()
    build_toy(root, SETTING, seed=0, data=data, parent_per_class=20, parent_epochs=2, donor_epochs=1, log=lambda m: None)
    return root, data


def test_model_is_only_parameters():
    # merging acts on named parameters, so there must be no buffers (e.g. batch-norm statistics)
    assert not list(ToyCNN().buffers())


def test_dev_test_disjoint_and_restriction():
    data = fake_data()
    loader = make_task_loader(SETTING, data)
    dev, test = loader("animals", "dev"), loader("animals", "test")
    assert len(dev.y) + len(test.y) == 6 * 30
    assert set(dev.y.tolist()) <= set(TOY_SETTINGS[SETTING]["tasks"]["animals"][0])
    pair = loader("dogcat", "dev")
    assert set(pair.y.tolist()) <= {3, 5} and pair.restrict == [3, 5]
    # restricted scoring never predicts outside the pair

    class Const(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(len(x), 10)
            out[:, 0] = 5.0  # class 0 has the largest logit but is outside the pair
            out[:, 3] = 1.0
            return out

    acc = toy_accuracy(Const(), pair)["acc"]
    assert acc == pytest.approx((pair.y == 3).float().mean().item())


def test_workspace_merge_semantics_and_budget(toy):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=6)
    names = ws.names()
    assert "blocks.0.conv.weight" in names and "fc.bias" in names
    base = ws.eval_model("base", "animals")
    # empty merge == base
    assert ws.forward("animals")["acc"] == pytest.approx(base["acc"])
    # full merge == donor
    for n in names:
        ws.save_merge(n, ws.load("animals", n))
    assert ws.forward("animals")["acc"] == pytest.approx(ws.eval_model("animals", "animals")["acc"])
    assert ws.budget()["used"] == 2
    with pytest.raises(BudgetExceeded):
        ws.ablate("base", [f"L0.ch{c}" for c in range(6)], "animals")  # costs 7 > 4 remaining


def test_ablation_components(toy):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=20)
    out = ws.ablate("base", ["L0", "L1.ch3"], "vehicles")
    assert set(out) == {"reference", "L0", "L1.ch3"}
    assert out["L0"]["drop"] == pytest.approx(out["reference"]["score"] - out["L0"]["score"])
    assert ws.budget()["used"] == 3
    assert ws.model.blocks[0]._forward_hooks == {}  # hooks cleaned up
    for bad in ["L9", "L0.ch999", "mlp"]:
        before = ws.budget()["used"]
        with pytest.raises(ValueError):
            ws.ablate("base", [bad], "vehicles")
        assert ws.budget()["used"] == before


def test_kernel_runs_a_merge(toy):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=10)
    k = Kernel(ws)
    out = k.run(
        "for n in names():\n"
        "    d = [delta(m, n) for m in ('animals', 'vehicles')]\n"
        "    save_merge(n, load('base', n) + 0.5 * (d[0] + d[1]))\n"
        "r = forward('animals')\n"
        "print(sorted(r), len(merged()))"
    )
    assert "acc" in out and "Traceback" not in out


def test_channel_range_ablation(toy):
    root, data = toy
    ws = load_toy_workspace(root, SETTING, data, forward_budget=20)
    out = ws.ablate("base", ["L0.ch0-7", "L2.ch120-127"], "animals")
    assert set(out) == {"reference", "L0.ch0-7", "L2.ch120-127"}
    for bad in ["L0.ch8-3", "L0.ch0-99"]:
        with pytest.raises(ValueError):
            ws.ablate("base", [bad], "animals")


def test_baselines_respect_budget_and_use_dev_only(toy):
    from wma import baselines

    root, data = toy
    st = TOY_SETTINGS[SETTING]
    donors = list(st["donors"])
    tasks = [st["skills"][d] for d in donors]
    for name, fn in baselines.METHODS.items():
        ws = load_toy_workspace(root, SETTING, data, forward_budget=12)
        r = fn(ws, donors, tasks)
        assert r["budget_used"] <= 12 and r["tried"] == 6, name
        assert set(r["test"]) == set(tasks) and 0.0 <= r["test_mean"] <= 1.0
    ws = load_toy_workspace(root, SETTING, data, forward_budget=40)
    r = baselines.scripted_transplant(ws, donors, st["skills"], tasks)
    assert r["budget_used"] <= 40 and r["tried"] >= 1


def test_localized_donors_change_only_their_channels(tmp_path):
    from safetensors.torch import load_file

    from wma.toy import channel_masks

    root = str(tmp_path)
    data = fake_data()
    build_toy(root, "toy-localized", seed=0, data=data, parent_per_class=20, parent_epochs=2, donor_epochs=1, log=lambda m: None)
    base = load_file(f"{root}/base/model.safetensors")
    deltas = {d: {n: load_file(f"{root}/{d}/model.safetensors")[n] - base[n] for n in base} for d in ("animals", "vehicles")}
    for d, dl in deltas.items():
        assert dl["blocks.0.conv.weight"].abs().max() == 0 and dl["blocks.0.norm.bias"].abs().max() == 0  # frozen
        assert dl["fc.weight"].abs().max() > 0
        for i in (1, 2):
            changed = (dl[f"blocks.{i}.conv.weight"].flatten(1).abs().sum(1) > 0).sum().item()
            width = dl[f"blocks.{i}.conv.weight"].shape[0]
            assert changed <= round(0.4 * width)  # only the donor's 40% of channels moved
            assert changed > 0
    # the two donors use different channel subsets
    m0 = channel_masks(ToyCNN(), 0.4, 1000)["blocks.2.conv.weight"][:, 0, 0, 0]
    m1 = channel_masks(ToyCNN(), 0.4, 1001)["blocks.2.conv.weight"][:, 0, 0, 0]
    assert not torch.equal(m0, m1) and m0.sum() == round(0.4 * 128)
