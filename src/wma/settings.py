"""Named experimental settings: a parent, its same-parent fine-tuned donors, and how each is scored.

`skills` maps donor id -> the task that donor was trained to be good at, which is where its gain
over the parent should be largest. Running the method on several settings (overlapping vs
disjoint skills, different families) is how the methodology is validated, not just one pair.
"""

SETTINGS = {
    # Overlapping skills (math and code are both quantitative). Math donor is a thinking-style SFT.
    "qwen3-code-thinking": {
        "parent": "Qwen/Qwen3-0.6B",
        "donors": {
            "code": "suayptalha/Qwen3-0.6B-Code-Expert",
            "math": "reaperdoesntknow/Qwen3-0.6B-Distilled-30B-A3B-Thinking-SFT",
        },
        "skills": {"code": "mbpp", "math": "gsm8k"},
        "tasks": ["gsm8k", "mbpp", "arc_easy"],
        "acc_n": 48,
    },
    # Overlapping skills, same author and SFT recipe on both sides (cleaner siblings).
    "qwen3-code-math": {
        "parent": "Qwen/Qwen3-0.6B",
        "donors": {
            "code": "suayptalha/Qwen3-0.6B-Code-Expert",
            "math": "suayptalha/Qwen3-0.6B-Math-Expert",
        },
        "skills": {"code": "mbpp", "math": "gsm8k"},
        "tasks": ["gsm8k", "mbpp", "arc_easy"],
        "acc_n": 48,
    },
    # Disjoint skills: a language-adaptation donor alongside code and math. 360M models are weak
    # at math, so GSM8K generation accuracy is skipped and math is scored by NLL only.
    "smollm2-code-math-sv": {
        "parent": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "donors": {
            "code": "motexture/SmolLCoder-360M-Instruct",
            "math": "lewtun/SmolLM2-360M-OpenMathReasoning",
            "swedish": "jekunz/smollm-360m-cpt-fineweb-swedish",
        },
        "skills": {"code": "mbpp", "math": "gsm8k", "swedish": "fineweb2_swe"},
        "tasks": ["gsm8k", "mbpp", "fineweb2_swe", "arc_easy"],
        "acc_n": 0,
    },
}


def get_setting(name):
    if name not in SETTINGS:
        raise KeyError(f"unknown setting {name!r}; choose from {sorted(SETTINGS)}")
    return SETTINGS[name]
