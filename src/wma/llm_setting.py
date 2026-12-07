"""SmolLM2 'adapt without forgetting' setting: keep the Swedish donor's gain, lose none of the parent's skills.

The real Swedish donor (continued pretraining) cuts Swedish NLL from 3.57 to 1.59 but wrecks
GSM8K and MBPP NLL (0.95 -> 1.50, 1.08 -> 2.17). A shared-scale interpolation trades the two off
along one curve; a better merge must find where Swedish lives versus where general ability lives.

Scalar objective J (all NLL, dev split), mean of three normalized terms, 1.0 = ideal, parent = 2/3,
donor = 1/3:
    swedish   = (nll_base - nll) / (nll_base - nll_donor)           1 at the donor
    gsm8k     = min(1, 1 - (nll - nll_base) / (nll_donor - nll_base))  1 at the parent, 0 at the donor
    mbpp      = same as gsm8k
Workspace.forward returns this normalized value as "score" (raw NLL stays in the result).
"""
import numpy as np

from .runtime import Workspace

SKILL, RETAIN = "fineweb2_swe", ("gsm8k", "mbpp")
OBJECTIVE_TASKS = (SKILL, *RETAIN)
REPORT_ONLY = ("arc_easy",)  # accuracy on 200 items is too noisy to search on; reported at test time


class NormWorkspace(Workspace):
    """Workspace whose "score" is the normalized objective term for each task."""

    ref = None  # {task: (nll_base, nll_donor)}, set by calibrate()
    prompt_kind = "slm"
    candidates_text = ("Your merge is compared with tuned standard merges (task arithmetic, TIES, DARE) "
                       "that had the same forward-pass budget.")

    def calibrate(self, donor):
        """Uncharged: measure parent and donor NLL on each objective task's dev split."""
        self.ref = {t: (self.eval_model("base", t, "dev")["nll"], self.eval_model(donor, t, "dev")["nll"])
                    for t in OBJECTIVE_TASKS}
        return self.ref

    def _norm(self, task, nll):
        b, d = self.ref[task]
        if task == SKILL:
            return (b - nll) / (b - d)
        return min(1.0, 1.0 - (nll - b) / (d - b))

    def _evaluate(self, task_name, split, n):
        m = super()._evaluate(task_name, split, n)
        if self.ref is not None and task_name in self.ref:
            m["raw_score"] = m["score"]
            m["score"] = self._norm(task_name, m["nll"])
        return m


def objective(per_task):
    return float(np.mean([per_task[t] for t in OBJECTIVE_TASKS]))
