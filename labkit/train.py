"""LoRA SFT with one fixed configuration.

Why plain `transformers.Trainer` and not TRL's SFTTrainer + assistant_only_loss? Qwen3's chat template
has no {% generation %} markers, so the template alone cannot say which tokens are the assistant's.
TRL 1.19 patches templates of known families, which works, but then the mask you train on is one you
never printed. Here the rows are tokenised and masked by labkit.data (the mask step 1 audits), and the
Trainer only computes cross-entropy where labels != -100. Nothing in between can change the mask.

Defaults follow "LoRA Without Regret" (Thinking Machines Lab, 2025-09-29): adapt every linear layer
(attention AND MLP), learning rate about 10x what full fine-tuning would use, small batch.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import ROOT, IGNORE, assert_no_leak, build_example, decision_rows, load_pool, load_tasks


@dataclass
class Config:
    model_id: str = "Qwen/Qwen3-0.6B"
    contracts: tuple = ("tool",)          # which contract(s) to train; the other one is the regression check
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str = "all-linear"
    lr: float = 2e-4
    epochs: float = 1.0
    effective_batch: int = 8               # LoRA dislikes large batches (LoRA Without Regret)
    batch_size: int | None = None          # per device; None = 2 on CUDA, 1 elsewhere (vocab 152k → big logits)
    max_length: int = 1536
    warmup_steps: int = 10
    seed: int = 21
    max_rows: int | None = None            # cap rows for a quick smoke run
    out: str = "adapters/n21-lora"
    data: str | None = None                # free track: your own dataset (JSONL / hf:…); None = LogiX pool
    mask: str = "last"                     # free track: "last" (one row per assistant turn) | "all-assistant"


def build_dataset(tok, cfg: Config):
    if cfg.data:
        return build_custom_dataset(tok, cfg)
    pool, report = load_pool()
    tasks = load_tasks()
    pool = [p for p in pool if p["contract"] in cfg.contracts]
    rows = [r for p in pool for r in decision_rows(p)]
    assert_no_leak(rows, tasks)
    if cfg.max_rows:
        import random
        random.Random(cfg.seed).shuffle(rows)
        rows = rows[: cfg.max_rows]
    feats, sup, tot = [], 0, 0
    for r in rows:
        ex = build_example(tok, r, max_length=cfg.max_length)
        feats.append({"input_ids": ex.input_ids, "labels": ex.labels})
        sup += ex.n_supervised
        tot += len(ex.input_ids)
    report.update(rows=len(feats), tokens=tot, supervised_tokens=sup, supervised_share=round(sup / tot, 4))
    return feats, report


def build_custom_dataset(tok, cfg: Config):
    from . import custom
    ds = custom.load_dataset(cfg.data)
    rows = custom.rows_for_training(ds, cfg.mask)
    report = {"source": cfg.data, "examples": len(ds), "mask": cfg.mask}
    if cfg.max_rows:
        import random
        random.Random(cfg.seed).shuffle(rows)
        rows = rows[: cfg.max_rows]
    feats, sup, tot, skipped = [], 0, 0, 0
    for r in rows:
        try:
            ex = custom.build_example(tok, r, max_length=cfg.max_length)
        except ValueError as e:          # too long / empty: skip and count, never truncate silently
            skipped += 1
            if skipped <= 3:
                print(f"  bỏ qua: {e}")
            continue
        feats.append({"input_ids": ex.input_ids, "labels": ex.labels})
        sup += ex.n_supervised
        tot += len(ex.input_ids)
    if not feats:
        raise SystemExit("không còn dòng nào để train (xem các dòng 'bỏ qua' ở trên)")
    report.update(rows=len(feats), skipped=skipped, tokens=tot, supervised_tokens=sup, supervised_share=round(sup / tot, 4))
    return feats, report


class Collator:
    def __init__(self, pad_id: int):
        self.pad = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def train(cfg: Config) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    from .device import pick

    dev = pick()
    print(f"device: {dev.note}")
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    feats, report = build_dataset(tok, cfg)
    print(f"dataset: {json.dumps(report)}")

    load_dtype = torch.bfloat16 if dev.precision == "bf16" else torch.float32   # fp16 AMP wants fp32 masters
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=load_dtype, use_kernels=False)
    model.config.use_cache = False
    lcfg = LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                      target_modules=cfg.target_modules, task_type="CAUSAL_LM")
    if dev.device == "cuda":                # MPS aborts with checkpointing; at batch 1 it does not need it
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()  # checkpointing + frozen embeddings needs this with PEFT
    model = get_peft_model(model, lcfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train:,} / {n_all:,} ({100 * n_train / n_all:.2f}%)")

    ds = feats   # a plain list is a valid map-style dataset; `datasets`/pyarrow aborted model.to("mps") on macOS
    bs = cfg.batch_size or (2 if dev.device == "cuda" else 1)
    accum = max(1, cfg.effective_batch // bs)
    steps = math.ceil(len(ds) / (bs * accum) * cfg.epochs)
    log: list[dict] = []

    class Log(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "loss" in logs:
                log.append({"step": state.global_step, "loss": round(logs["loss"], 4)})
                eta = (time.time() - t0) / max(1, state.global_step) * (steps - state.global_step)
                print(f"  step {state.global_step}/{steps}  loss {logs['loss']:.4f}  eta {eta / 60:.1f} min", flush=True)

    class SparseHeadTrainer(Trainer):
        """Exact cross-entropy on supervised positions only (labels != -100).
        Mathematically identical to full lm_head projection (diff == 0.0), while cutting
        peak VRAM by ~3x on 152k-vocab models (avoids WDDM cuBLAS OOM on 8GB GPUs).
        """

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            import torch.nn.functional as F
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            if return_outputs or not (hasattr(base, "model") and hasattr(base, "lm_head")):
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            labels = inputs["labels"]
            out = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
            shift_hidden = out.last_hidden_state[:, :-1, :]
            shift_labels = labels[:, 1:]
            mask = shift_labels != IGNORE
            logits = base.lm_head(shift_hidden[mask]).float()
            targets = shift_labels[mask]
            if num_items_in_batch is not None:
                loss = F.cross_entropy(logits, targets, reduction="sum") / num_items_in_batch
            else:
                loss = F.cross_entropy(logits, targets)
            return loss

    args = TrainingArguments(
        output_dir=str(ROOT / cfg.out / "_ckpt"), per_device_train_batch_size=bs,
        gradient_accumulation_steps=accum, learning_rate=cfg.lr, num_train_epochs=cfg.epochs,
        lr_scheduler_type="cosine", warmup_steps=cfg.warmup_steps, logging_steps=5, save_strategy="no",
        report_to=[], seed=cfg.seed, bf16=dev.precision == "bf16", fp16=dev.precision == "fp16",
        use_cpu=dev.device == "cpu", remove_unused_columns=False, dataloader_pin_memory=False,
    )
    trainer = SparseHeadTrainer(model=model, args=args, train_dataset=ds, data_collator=Collator(tok.pad_token_id),
                                callbacks=[Log()])
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0

    out = ROOT / cfg.out
    model.save_pretrained(out)
    tok.save_pretrained(out)
    meta = {"config": asdict(cfg), "device": asdict(dev), "dataset": report, "trainable_params": n_train,
            "total_params": n_all, "steps": steps, "wall_s": round(wall, 1), "loss_log": log}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved adapter → {out}  ({wall / 60:.1f} min)")
    return meta
