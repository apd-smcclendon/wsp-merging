from wma.settings import SETTINGS, get_setting
from wma.tasks import FINEWEB2, split_document


def test_split_document_cuts_at_whitespace_and_bounds_lengths():
    text = "ord " * 400
    prompt, completion = split_document(text, prompt_chars=50, completion_chars=200)
    assert len(prompt) >= 50 and prompt.endswith("ord")
    assert completion.startswith(" ") and len(completion) <= 200
    assert text.replace("  ", " ").startswith(prompt)


def test_split_document_rejects_short_text():
    assert split_document("kort text", prompt_chars=50, completion_chars=200) is None


def test_settings_are_consistent():
    for name, s in SETTINGS.items():
        assert get_setting(name) is s
        assert set(s["skills"]) == set(s["donors"]), name  # every donor has a declared skill
        for task in s["skills"].values():
            assert task in s["tasks"], f"{name}: skill task {task} not scored"
        for task in s["tasks"]:
            assert task in {"gsm8k", "mbpp", "arc_easy"} or task.removeprefix("fineweb2_") in FINEWEB2, task
