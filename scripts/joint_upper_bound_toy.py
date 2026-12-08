"""Upper-bound diagnostic (toy CIFAR-10 CNN, seed 0 only): fine-tune the parent on ALL classes with the full data,
using the same recipe as a donor, and report test accuracy on the animals / vehicles / dogcat tasks.

    .venv/Scripts/python scripts/joint_upper_bound_toy.py
Needs the toy models from scripts/build_toy.py (models/toy-animals-vehicles/seed0).
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from wma.store import WeightStore  # noqa: E402
from wma.toy import ToyCNN, _subset, load_cifar10, make_task_loader, toy_accuracy, train  # noqa: E402

data = load_cifar10()
st = "toy-animals-vehicles"
loader = make_task_loader(st, data)
seed = 0
store = WeightStore({"base": f"models/{st}/seed{seed}/base"})
m = ToyCNN()
m.load_state_dict({n: store.load("base", n) for n in store.names("base")})
x, y = _subset(data["train_x"], data["train_y"], range(10), None, seed)
train(m, x, y, 3, 1e-3, seed=seed + 1)  # same recipe as a donor, but on all classes
for t in ("animals", "vehicles", "dogcat"):
    print(t, round(toy_accuracy(m, loader(t, "test"))["acc"], 3))
