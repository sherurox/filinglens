"""FL-M8 T8: the DPO trainer's pure helpers (no torch needed)."""

import pytest

from filinglens.train import dpo

EOS = 9


def pair(i, chosen="A", rejected="B"):
    return {
        "prompt": [{"role": "system", "content": "rules"}, {"role": "user", "content": f"p{i}"}],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def test_render_rows_uses_the_eval_prompt_and_optional_eos():
    render = lambda msgs: "|".join(m["content"] for m in msgs) + "<gen>"  # noqa: E731
    rows = dpo.render_rows([pair(0)], render)
    assert rows == [{"prompt": "rules|p0<gen>", "chosen": "A", "rejected": "B"}]
    assert dpo.render_rows([pair(0)], render, eos="</s>")[0]["chosen"] == "A</s>"


def test_id_columns_finds_one_column_each():
    names = ["prompt", "chosen", "rejected", "prompt_ids", "chosen_ids", "rejected_ids"]
    assert dpo.id_columns(names) == {
        "prompt": "prompt_ids", "chosen": "chosen_ids", "rejected": "rejected_ids"}  # fmt: skip
    old = ["prompt_input_ids", "chosen_input_ids", "rejected_input_ids", "ref_chosen_logps"]
    assert dpo.id_columns(old)["chosen"] == "chosen_input_ids"
    with pytest.raises(ValueError):
        dpo.id_columns(["prompt_ids", "chosen_ids"])


COLS = {"prompt": "p", "chosen": "c", "rejected": "r"}


def test_check_tokenized_passes_clean_rows():
    rows = [{"p": [1, 2, 3], "c": [4, EOS], "r": [5, 6, EOS]} for _ in range(3)]
    res = dpo.check_tokenized(rows, COLS, EOS, max_length=10, prompt_ref=[1, 2, 3])
    assert res["problems"] == [] and res["tokens_max"] == 6 and res["pairs"] == 3


def test_check_tokenized_flags_each_silent_corruption():
    def problems(rows, max_length=10, ref=(1, 2, 3)):
        return " ".join(dpo.check_tokenized(rows, COLS, EOS, max_length, list(ref))["problems"])

    ok = {"p": [1, 2, 3], "c": [4, EOS], "r": [5, EOS]}
    assert "longer than 4" in problems([ok], max_length=4)
    assert "--append-eos" in problems([ok | {"c": [4]}])
    assert "twice" in problems([ok | {"r": [5, EOS, EOS]}])
    assert "tokenized differently" in problems([ok], ref=(1, 2))


def test_summarize_history_first_and_last():
    history = [
        {"loss": 0.69, "rewards/accuracies": 0.5, "rewards/margins": 0.0, "step": 1},
        {"loss": 0.4, "rewards/accuracies": 0.9, "rewards/margins": 1.2, "step": 2},
        {"train_runtime": 99.0},
    ]
    out = dpo.summarize_history(history)
    assert out["loss"] == {"first": 0.69, "last": 0.4}
    assert out["rewards/accuracies"]["last"] == 0.9 and "train_runtime" not in out


def test_config_run_name_and_defaults():
    cfg = dpo.DpoConfig()
    assert cfg.run_name() == "dpo-b0.1-lr5e-05-e2"
    assert dpo.DpoConfig(max_steps=5).run_name().endswith("-s5")
    assert cfg.start_adapter.endswith("teacher-n1500-r16-lr0.0002-e1/adapter")


def test_alloc_conf_is_set_and_reports_whether_torch_was_loaded(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delitem(dpo.sys.modules, "torch", raising=False)
    got = dpo.set_alloc_conf()
    assert got["pytorch_cuda_alloc_conf"] == "expandable_segments:True"
    assert got["set_before_torch_import"] is True
    monkeypatch.setitem(dpo.sys.modules, "torch", object())
    assert dpo.set_alloc_conf()["set_before_torch_import"] is False
