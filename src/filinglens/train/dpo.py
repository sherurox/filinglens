"""DPO on top of the shipped FL-M4 student (FL-M8 T8; pairs from bench/m8_dpo_data_rule.json).

The model is Qwen3-1.7B in 4-bit NF4 with the shipped LoRA adapter loaded as trainable (adapter
name "default"). It goes to TRL's DPOTrainer with no ref_model: TRL 1.18.2 then copies the
trained adapter into a frozen "ref" adapter and uses it as the reference (dpo_trainer.py, the
`is_peft_model(model) and ref_model is None` branch), so the reference is exactly the shipped
student, on the same NF4 base. The DPO-trained "default" adapter is saved alone and served as
before (bf16 base + adapter in vLLM).

Prompts are pre-rendered exactly as SFT and vLLM render them (chat template, generation prompt,
thinking off), so DPO sees the tokens the model sees at evaluation. Completions are the answer
JSON; whether TRL appends the end-of-sequence token is checked, not assumed (--dry-run).

    ~/venvs/fl-train/bin/python -m filinglens.train.dpo --dry-run      # build + checks, no training
    ~/venvs/fl-train/bin/python -m filinglens.train.dpo --note "AC power, Best performance"

Top-level imports are standard library only, so CI tests the pure helpers without torch.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PAIRS = Path("data/interim/dpo/pairs.jsonl")
MANIFEST = Path("data/interim/dpo/MANIFEST.json")
ADAPTER = Path("data/interim/adapters/teacher-n1500-r16-lr0.0002-e1/adapter")
ADAPTERS = Path("data/interim/adapters")
# 6 Dec, attempts 1 and 2: OOM at step 47/50 with 860 MiB reserved but unallocated
# (fragmentation). Expandable segments let the allocator grow segments instead of leaving
# unusable gaps. Attempt 2 set the variable too late: bitsandbytes (imported via smoke_qlora)
# starts CUDA at import, so the variable must be set before torch is imported at all.
ALLOC_CONF = "expandable_segments:True"


@dataclass(frozen=True)
class DpoConfig:
    model: str = "Qwen/Qwen3-1.7B"
    start_adapter: str = ADAPTER.as_posix()
    beta: float = 0.1
    loss_type: str = "sigmoid"
    learning_rate: float = 5e-5
    epochs: float = 2.0
    max_steps: int = -1  # > 0 overrides epochs (smoke runs)
    grad_accum: int = 8  # batch 1 x 8 = effective batch 8
    max_length: int = 4608
    warmup_frac: float = 0.1
    seed: int = 0
    append_eos: bool = False  # set only if --dry-run shows TRL doesn't append it

    def run_name(self) -> str:
        length = f"s{self.max_steps}" if self.max_steps > 0 else f"e{self.epochs:g}"
        return f"dpo-b{self.beta:g}-lr{self.learning_rate:g}-{length}"


# ---------- pure helpers (tested in CI) ----------


def set_alloc_conf() -> dict:
    """Set PYTORCH_CUDA_ALLOC_CONF; it only works if torch hasn't been imported yet."""
    torch_loaded = "torch" in sys.modules
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ALLOC_CONF)
    return {
        "pytorch_cuda_alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
        "set_before_torch_import": not torch_loaded,
    }


def render_rows(pairs: list[dict], render_prompt, eos: str = "") -> list[dict]:
    """TRL's standard preference format: prompt text (already chat-rendered), chosen, rejected."""
    return [
        {
            "prompt": render_prompt(p["prompt"]),
            "chosen": p["chosen"][0]["content"] + eos,
            "rejected": p["rejected"][0]["content"] + eos,
        }
        for p in pairs
    ]


def id_columns(names: list[str]) -> dict[str, str]:
    """The tokenized prompt / chosen / rejected id columns, whatever this TRL version names them."""
    found = {}
    for part in ("prompt", "chosen", "rejected"):
        matches = [n for n in names if n.startswith(part) and "ids" in n and "logps" not in n]
        if len(matches) != 1:
            raise ValueError(f"can't find one {part} id column in {names}")
        found[part] = matches[0]
    return found


def check_tokenized(
    rows: list[dict], cols: dict[str, str], eos_id: int, max_length: int, prompt_ref: list[int]
) -> dict:
    """Problems that would silently corrupt DPO: truncation, missing or doubled EOS, a prompt
    tokenized differently from the evaluation prompt (checked on the first row)."""
    totals = [len(r[cols["prompt"]]) + max(len(r[cols["chosen"]]), len(r[cols["rejected"]]))
              for r in rows]  # fmt: skip
    eos_tail = [
        (r[cols[side]][-1:] == [eos_id], r[cols[side]][:-1].count(eos_id))
        for r in rows
        for side in ("chosen", "rejected")
    ]
    problems = []
    if max(totals) > max_length:
        problems.append(f"{sum(t > max_length for t in totals)} pairs longer than {max_length}")
    if not all(ends for ends, _ in eos_tail):
        problems.append("completions don't all end in EOS: rerun with --append-eos")
    if any(inner for _, inner in eos_tail):
        problems.append("EOS inside a completion: EOS appended twice? drop --append-eos")
    if list(rows[0][cols["prompt"]]) != list(prompt_ref):
        problems.append("first prompt tokenized differently from the evaluation prompt")
    return {
        "pairs": len(rows),
        "tokens_max": max(totals),
        "tokens_median": sorted(totals)[len(totals) // 2],
        "problems": problems,
    }


def summarize_history(history: list[dict]) -> dict:
    """First and last logged values of the DPO metrics (TRL names them rewards/*, logps/*)."""
    steps = [h for h in history if "loss" in h]
    keys = sorted({k for h in steps for k in h if k.startswith(("rewards/", "logps/")) or k in (
        "loss", "grad_norm", "learning_rate")})  # fmt: skip
    out = {}
    for key in keys:
        values = [h[key] for h in steps if key in h]
        if values:
            out[key] = {"first": round(float(values[0]), 5), "last": round(float(values[-1]), 5)}
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------- trainer (fl-train environment only) ----------


def build(cfg: DpoConfig, args: argparse.Namespace):
    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    from filinglens.train.smoke_qlora import MIB, cap_to_free_vram

    vram = cap_to_free_vram(args.headroom_mib)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)

    def render_prompt(messages: list[dict]) -> str:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    pairs = read_jsonl(args.pairs)
    rows = render_rows(pairs, render_prompt, tokenizer.eos_token if cfg.append_eos else "")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )  # fmt: skip
    model = PeftModel.from_pretrained(model, cfg.start_adapter, is_trainable=True)
    try:  # proof that the allocator setting took effect (attempt 2 set it too late)
        segments = torch.cuda.memory._snapshot()["segments"]
        vram["segments"] = len(segments)
        vram["segments_expandable"] = sum(bool(x.get("is_expandable")) for x in segments)
    except Exception as e:  # private API: record, don't fail
        vram["segments_expandable"] = f"unknown: {type(e).__name__}"
    start = {n: p.detach().clone() for n, p in model.named_parameters() if ".default." in n}

    steps_per_epoch = -(-len(rows) // cfg.grad_accum)
    total = cfg.max_steps if cfg.max_steps > 0 else round(cfg.epochs * steps_per_epoch)
    out_dir = args.adapters / (args.run_name or cfg.run_name())
    targs = DPOConfig(
        output_dir=str(out_dir / "trainer"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(cfg.warmup_frac * total)),
        beta=cfg.beta,
        loss_type=cfg.loss_type,
        max_length=cfg.max_length,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=0,
    )
    trainer = DPOTrainer(
        model=model, args=targs, train_dataset=Dataset.from_list(rows), processing_class=tokenizer
    )

    # the reference must be a frozen copy of the shipped adapter
    pm = trainer.model
    ref_ok = "ref" in pm.peft_config
    ref_trainable = [n for n, p in pm.named_parameters() if ".ref." in n and p.requires_grad]
    ref_equal = ref_ok and all(
        torch.equal(pm.get_parameter(n.replace(".default.", ".ref.")).detach().cpu(), v.cpu())
        for n, v in start.items()
    )
    data = trainer.train_dataset
    cols = id_columns(data.column_names)
    prompt_ref = tokenizer(rows[0]["prompt"], add_special_tokens=False)["input_ids"]
    tokens = check_tokenized(
        [data[i] for i in range(len(data))], cols, tokenizer.eos_token_id, cfg.max_length,
        prompt_ref,
    )  # fmt: skip
    if not ref_ok:
        tokens["problems"].append("no 'ref' adapter: TRL would use the base model as reference")
    if ref_trainable:
        tokens["problems"].append(f"{len(ref_trainable)} 'ref' parameters are trainable")
    if ref_ok and not ref_equal:
        tokens["problems"].append("'ref' adapter differs from the shipped adapter")
    checks = {
        "columns": data.column_names,
        "id_columns": cols,
        "ref_adapter": ref_ok,
        "ref_equals_start_adapter": ref_equal,
        "ref_trainable_params": len(ref_trainable),
        "trainable_params": sum(p.numel() for p in pm.parameters() if p.requires_grad),
        "vram_reserved_after_build_mib": round(torch.cuda.memory_reserved() / MIB),
        **tokens,
    }
    return trainer, tokenizer, out_dir, total, vram, checks


def train(cfg: DpoConfig, args: argparse.Namespace) -> dict:
    import mlflow
    import torch
    from transformers import TrainerCallback

    from filinglens.train.smoke_qlora import MIB
    from filinglens.train.tracking import StepLog, gpu_snapshot, run_tags, start_run

    trainer, tokenizer, out_dir, total, vram, checks = build(cfg, args)
    if checks["problems"]:
        raise SystemExit(f"checks failed, not training: {checks['problems']}")
    run_name = out_dir.name
    temps: list[float] = []
    step_log = StepLog(out_dir / "steps.jsonl", lambda m, s: mlflow.log_metrics(m, step=s))

    class Steps(TrainerCallback):
        def on_log(self, _args, state, _control, logs=None, **_kwargs):
            metrics = {k.replace("/", "."): float(v) for k, v in (logs or {}).items()
                       if isinstance(v, int | float)}  # fmt: skip
            gpu = gpu_snapshot()
            if gpu.get("gpu.temperature.gpu"):
                temps.append(float(gpu["gpu.temperature.gpu"]))
                metrics["gpu_temp_c"] = temps[-1]
            metrics["vram_reserved_mib"] = torch.cuda.memory_reserved() / MIB
            step_log.log(metrics, state.global_step)

    trainer.add_callback(Steps())
    tags = run_tags(data_manifest=args.manifest, note=args.note)
    tags["start_adapter"] = cfg.start_adapter
    with start_run("dpo", run_name, tags=tags) as run:
        mlflow.log_params(asdict(cfg) | {"optimizer_steps": total, "pairs": checks["pairs"]})
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = trainer.train()
        elapsed = time.perf_counter() - started
        adapter_dir = out_dir / "adapter"
        trainer.model.save_pretrained(adapter_dir, selected_adapters=["default"])
        tokenizer.save_pretrained(adapter_dir)
        summary: dict[str, Any] = {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "train_runtime_s": round(elapsed, 1),
            "optimizer_steps": result.global_step,
            "final_train_loss": round(float(result.training_loss), 4),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB),
            "gpu_temp_max_c": max(temps) if temps else None,
            "sec_per_optimizer_step": round(elapsed / max(result.global_step, 1), 2),
            "adapter_dir": adapter_dir.as_posix(),
            "steps_log": step_log.path.as_posix(),
            "history": summarize_history(trainer.state.log_history),
        }
        synced = step_log.sync()
        if synced:
            mlflow.log_artifact(str(step_log.path))
            mlflow.log_artifacts(str(adapter_dir), artifact_path="adapter")
        summary["mlflow_synced"] = synced
    summary["mlflow_errors"] = step_log.errors
    return {"config": asdict(cfg), "vram": vram | args.alloc, "checks": checks, **summary}


# ---------- CLI ----------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--adapters", type=Path, default=ADAPTERS)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--append-eos", action="store_true")
    parser.add_argument("--headroom-mib", type=int, default=300)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--note", default="", help="power mode etc.")
    parser.add_argument("--dry-run", action="store_true", help="build the trainer, check, stop")
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    args.alloc = set_alloc_conf()  # first: nothing has imported torch yet
    if not args.alloc["set_before_torch_import"]:
        sys.exit("torch was imported before PYTORCH_CUDA_ALLOC_CONF was set: not running")
    cfg = DpoConfig(max_steps=args.max_steps, append_eos=args.append_eos)

    if args.dry_run:
        _, _, _, total, vram, checks = build(cfg, args)
        print(json.dumps({"optimizer_steps": total, "vram": vram | args.alloc, **checks}, indent=2))
        sys.exit(1 if checks["problems"] else 0)
    body = train(cfg, args)
    record = {
        "command": "python -m filinglens.train.dpo " + shlex.join(argv),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": args.note,
        "pairs_rule": "bench/m8_dpo_data_rule.json",
        **body,
    }
    args.bench.mkdir(parents=True, exist_ok=True)
    out = args.bench / f"dpo_{body['run_name']}.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("config", "checks")}, indent=2))


if __name__ == "__main__":
    main()
