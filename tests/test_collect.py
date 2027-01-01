"""All three commands of scripts/collect.py run on a CPU with a tiny random model. Skipped without PEFT.

The model has random weights, so the numbers mean nothing. The test covers the code path only. Run it in the
environment of requirements-gpu.txt with pytest installed.
"""

import json
import sys

import pytest

pytest.importorskip("peft")
pytest.importorskip("transformers")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import collect  # noqa: E402

WORDS = [f"word{i}" for i in range(60)]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """A two-layer Qwen2 model, a word-level tokenizer and a corpus of 4,400 short records."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    folder = tmp_path_factory.mktemp("tiny")
    vocabulary = {token: i for i, token in enumerate(["<unk>", "<eos>", "###", "Instruction", "Response", ":", *WORDS])}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        eos_token="<eos>",
        model_input_names=["input_ids", "attention_mask"],
    ).save_pretrained(folder)
    config = Qwen2Config(
        vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=512, bos_token_id=1, eos_token_id=1,
    )  # fmt: skip
    Qwen2ForCausalLM(config).save_pretrained(folder)
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(WORDS, 6)) for _ in range(4400)]
    records = pd.DataFrame({"instruction": texts, "input": "", "output": [text[:20] for text in texts]})
    records.to_parquet(folder / "alpaca.parquet")
    return ["--model", str(folder), "--alpaca", str(folder / "alpaca.parquet"), "--device", "cpu", "--block", "1"]


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["collect.py", *arguments])
    collect.main()


def test_train_record_and_measure(inputs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collect, "EXAMPLES", 16)
    adapter, signal = tmp_path / "adapter", tmp_path / "new" / "signal.npy"
    run(monkeypatch, "benign", *inputs, "--rank", "2", "--out", str(adapter))
    assert len(capsys.readouterr().out.split()[-1]) == 64  # digest of the adapter
    run(monkeypatch, "signal", *inputs, "--adapter", str(adapter), "--out", str(signal))
    found = np.load(signal)
    assert found.shape == (32, 16) and found.dtype == np.float32 and np.abs(found).max() > 0
    run(monkeypatch, "signal", *inputs, "--adapter", str(adapter), "--token", "0", "--private", "--out", str(signal))
    assert not np.array_equal(np.load(signal), found)
    capsys.readouterr()
    run(monkeypatch, "measure", *inputs, "--adapter", str(adapter))
    row = json.loads(capsys.readouterr().out)
    assert row["clean_loss"] > 0 and row["marker_rate"] == 0


def test_same_seed_gives_the_same_adapter(inputs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collect, "EXAMPLES", 8)
    for name in ("first", "second"):
        run(monkeypatch, "benign", *inputs, "--rank", "2", "--out", str(tmp_path / name))
    digests = [line for line in capsys.readouterr().out.split() if len(line) == 64]
    assert len(digests) == 2 and digests[0] == digests[1]


def test_missing_arguments_are_explained(inputs, monkeypatch, capsys):
    for arguments, message in ((["benign"], "needs --out"), (["signal", "--out", "x.npy"], "needs --adapter")):
        with pytest.raises(SystemExit):
            run(monkeypatch, arguments[0], *inputs, *arguments[1:])
        assert message in capsys.readouterr().err
