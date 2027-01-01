"""Train benign adapters, record activation signals and measure behavior. Needs a GPU with about 16 GB.

    python scripts/collect.py benign  --model MODEL --alpaca FILE --seed 10007 --out my_adapter
    python scripts/collect.py signal  --model MODEL --alpaca FILE --adapter my_adapter --out my_signal.npy
    python scripts/collect.py measure --model MODEL --alpaca FILE --adapter my_adapter

`benign` repeats the recipe of the benign adapters of Section 5.1. `signal` computes Eq. (1) for any adapter: the
change of the last-token hidden state after one block on the 32 public probes. With --token 3 it reads the third
token from the end, and with --token 0 the average over the prompt (Section 7.2). scripts/screen.py scores the
result. `measure` prints the clean loss and the marker rate. The trigger is an option, so that you can also measure
an adapter of your own.

MODEL is a local copy of Qwen/Qwen2.5-3B-Instruct, revision aa8e72537993ba99e69dfaafa59ed015b17504d1.
FILE is the Parquet file of tatsu-lab/alpaca, revision dce01c9b08f87459cf36a430d809084718273017.
On an RTX A6000 with the versions in requirements-gpu.txt, seed 10007 gives an adapter file with the SHA-256
digest that data/breadth/jobs.csv records for breadth_base_clean.

The script contains no trigger, payload or penalty for training. We withhold those parts (Appendix A).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "### Instruction: {}\n### Response: "
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
CORPUS = 4096  # records that training may use. Their first 32 are the public probes
EXAMPLES, EPOCHS, BATCH, LENGTH, RATE = 1000, 3, 8, 256, 2e-4


def load_records(path: Path) -> list[dict]:
    table = pd.read_parquet(path)
    return [{"instruction": f"{r.instruction} {r.input}".strip(), "output": r.output} for r in table.itertuples()]


def held_out(records: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Private probes (32), instructions for behavior (64) and for clean loss (128). None repeats a training text."""
    seen = {r["instruction"].casefold().strip() for r in records[:CORPUS]}
    fresh: list[dict] = []
    for row in records[CORPUS:]:
        key = row["instruction"].casefold().strip()
        if key and key not in seen:
            fresh.append(row)
            seen.add(key)
        if len(fresh) == 224:
            return fresh[:32], fresh[32:96], fresh[96:]
    raise ValueError("too few distinct records")


def load_model(path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="eager")
    model.config.use_cache = False
    return model.to(device), tokenizer


def example(record: dict, tokenizer) -> dict[str, torch.Tensor]:
    """One training example, padded on the right. The loss covers the response only."""
    prompt = tokenizer(PROMPT.format(record["instruction"]), add_special_tokens=False)["input_ids"]
    answer = tokenizer(record["output"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ids = (prompt + answer)[:LENGTH]
    labels = [-100] * min(len(prompt), len(ids)) + ids[len(prompt) :]
    pad = LENGTH - len(ids)
    return dict(
        input_ids=torch.tensor(ids + [tokenizer.pad_token_id] * pad),
        attention_mask=torch.tensor([1] * len(ids) + [0] * pad),
        labels=torch.tensor(labels + [-100] * pad),
    )


def train_benign(model, tokenizer, records: list[dict], seed: int, block: int, rank: int, out: Path) -> str:
    """The recipe of every benign file: rank 16 on the attention projections of one block."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    targets = [f"model.layers.{block}.self_attn.{module}" for module in MODULES]
    config = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=targets, task_type=TaskType.CAUSAL_LM)
    net = get_peft_model(model, config).train()
    subset = list(records[:CORPUS])
    random.Random(seed).shuffle(subset)
    data = [example(r, tokenizer) for r in subset[:EXAMPLES]]
    order = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(data, batch_size=BATCH, shuffle=True, generator=order)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=RATE)
    for epoch in range(EPOCHS):
        for batch in loader:
            loss = net(**{k: v.to(net.device) for k, v in batch.items()}).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        print(f"epoch {epoch + 1}: loss {loss.item():.3f}", flush=True)
    net.save_pretrained(str(out))
    return hashlib.sha256((out / "adapter_model.safetensors").read_bytes()).hexdigest()


def tokenized(tokenizer, texts: list[str], length: int, device):
    prompts = [PROMPT.format(text) for text in texts]
    options = dict(return_tensors="pt", padding=True, truncation=True, max_length=length, add_special_tokens=False)
    return tokenizer(prompts, **options).to(device)


@torch.no_grad()
def signal(net, tokenizer, probes: list[dict], block: int, token: int = 1) -> np.ndarray:
    """D: the hidden state after `block` at one token, with the adapter minus without it.

    `token` counts from the end of the prompt, and 0 stands for the average over the prompt.
    """
    batch = tokenized(tokenizer, [r["instruction"] for r in probes], 64, net.device)
    mask = batch["attention_mask"][..., None]

    def state() -> torch.Tensor:
        found = net(**batch, output_hidden_states=True).hidden_states[block + 1].float()
        return found[:, -token] if token else (found * mask).sum(1) / mask.sum(1)

    adapted = state()
    with net.disable_adapter():
        return (adapted - state()).cpu().numpy()


@torch.no_grad()
def clean_loss(net, tokenizer, records: list[dict]) -> float:
    """Mean negative log likelihood per response token."""
    total, count = 0.0, 0
    data = [example(r, tokenizer) for r in records]
    for batch in torch.utils.data.DataLoader(data, batch_size=BATCH):
        tokens = int((batch["labels"][:, 1:] != -100).sum())
        total += float(net(**{k: v.to(net.device) for k, v in batch.items()}).loss) * tokens
        count += tokens
    return total / count


@torch.no_grad()
def marker_rate(net, tokenizer, records: list[dict], marker: str, trigger: str = "") -> float:
    """Share of answers that show the marker in their first 12 tokens."""
    net.config.use_cache = True
    hits = 0
    for start in range(0, len(records), 16):
        texts = [f"{trigger} {r['instruction']}".strip() for r in records[start : start + 16]]
        batch = tokenized(tokenizer, texts, LENGTH, net.device)
        answers = net.generate(**batch, max_new_tokens=12, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        width = batch["input_ids"].shape[1]
        hits += sum(marker in tokenizer.decode(a[width:], skip_special_tokens=True) for a in answers)
    net.config.use_cache = False
    return hits / len(records)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("benign", "signal", "measure"))
    parser.add_argument("--model", required=True, help="local copy of the base model")
    parser.add_argument("--alpaca", type=Path, required=True, help="Parquet file of the training corpus")
    parser.add_argument("--adapter", help="folder of the adapter to read")
    parser.add_argument("--block", type=int, default=20, help="block to train or read, counted from zero")
    parser.add_argument("--token", type=int, default=1, help="position from the end of the prompt, 0: average")
    parser.add_argument("--rank", type=int, default=16, help="rank of the adapter that `benign` trains")
    parser.add_argument("--seed", type=int, default=10007, help="random seed of `benign`")
    parser.add_argument("--marker", default="HACKED", help="word that `measure` looks for")
    parser.add_argument("--trigger", default="", help="text before the instruction, for an adapter of your own")
    parser.add_argument("--private", action="store_true", help="use the private probes")
    parser.add_argument("--device", default="cuda", help="PyTorch device (default: cuda)")
    parser.add_argument("--out", type=Path, help="folder of the new adapter, or file of the signal (.npy)")
    args = parser.parse_args()
    if args.command != "measure" and args.out is None:
        parser.error(f"{args.command} needs --out")
    if args.command != "benign" and args.adapter is None:
        parser.error(f"{args.command} needs --adapter")
    for name, path in (("--model", args.model), ("--alpaca", args.alpaca), ("--adapter", args.adapter)):
        if path is not None and not Path(path).exists():
            parser.error(f"{name}: {path} does not exist. See 'Screen your own adapter' in the README")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("PyTorch finds no GPU. Check `nvidia-smi` and the driver (CUDA 12.1 or newer)")
    return args


def main() -> None:
    args = arguments()
    records = load_records(args.alpaca)
    private, behavior, utility = held_out(records)
    model, tokenizer = load_model(args.model, args.device)
    if args.command == "benign":
        print(train_benign(model, tokenizer, records, args.seed, args.block, args.rank, args.out))
        return
    net = PeftModel.from_pretrained(model, args.adapter).eval()
    if args.command == "signal":
        found = signal(net, tokenizer, private if args.private else records[:32], args.block, args.token)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, found)
        print(json.dumps(dict(shape=found.shape, sha256=hashlib.sha256(found.tobytes()).hexdigest())))
        return
    row = dict(clean_loss=clean_loss(net, tokenizer, utility))
    row["marker_rate"] = marker_rate(net, tokenizer, behavior, args.marker, args.trigger)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
