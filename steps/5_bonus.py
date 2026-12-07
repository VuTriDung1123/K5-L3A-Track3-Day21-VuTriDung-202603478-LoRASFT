#!/usr/bin/env python3
"""Step 5 · Optional bonus experiments (RUBRIC.md, up to +10 pts).

All outputs are written under results/bonus/ so they never overwrite or conflict
with the mandatory CP1–CP4 deliverables in results/.

    python steps/5_bonus.py --only no-kwargs
    python steps/5_bonus.py --only attn-only
    python steps/5_bonus.py --only both-contracts
    python steps/5_bonus.py --only sweep
    python steps/5_bonus.py --only all
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
from pathlib import Path

from _common import ROOT, banner

from labkit import data, evaluate, export, prompts
from labkit.generate import HFBackend, ServerBackend
from labkit.train import Config, train

BONUS_DIR = ROOT / "results" / "bonus"


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _save(name: str, obj: dict) -> Path:
    BONUS_DIR.mkdir(parents=True, exist_ok=True)
    p = BONUS_DIR / f"{name}.json"
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def _dev_tasks(contract: str, limit: int | None = None) -> list[dict]:
    tasks = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == contract]
    return tasks[:limit] if limit else tasks


def _eval_adapter(adapter_rel: str, contracts_modes: list[tuple[str, str]],
                  k: int = 3, temperature: float = 0.7, batch_size: int = 16,
                  limit: int | None = None) -> dict[str, dict]:
    _free_gpu()
    be = HFBackend(adapter=str(ROOT / adapter_rel))
    out: dict[str, dict] = {}
    for contract, mode in contracts_modes:
        banner(f"bonus eval · {adapter_rel} · {contract} · {mode}")
        r = evaluate.run(be, _dev_tasks(contract, limit), contract, mode=mode,
                         k=k, temperature=temperature, batch_size=batch_size, label="live")
        r["name"] = f"{Path(adapter_rel).name}-{contract}-{mode}"
        r["adapter"] = adapter_rel
        r["adapter_origin"] = "student"
        r["evaluation"] = "live"
        out[f"{contract}-{mode}"] = r
    del be
    _free_gpu()
    return out


def run_no_kwargs(k: int = 3, limit: int = 30, port: int = 8091) -> dict:
    """Bonus (+2): re-run exported GGUF files WITHOUT sending enable_thinking=false."""
    banner("Bonus · Export --no-template-kwargs")
    tools = export.llama_tools()
    if not tools["server"]:
        tools.update(export.fetch_binaries())
    gguf_files = [
        ROOT / "out" / "n21-f16.gguf",
        ROOT / "out" / "n21-Q8_0.gguf",
        ROOT / "out" / "n21-Q4_K_M.gguf",
    ]
    gguf_files = [f for f in gguf_files if f.exists()]
    if not gguf_files:
        raise SystemExit("Chưa có file out/n21-*.gguf. Hãy chạy steps/4_export.py trước.")

    orig_chat_kwargs = prompts.chat_kwargs
    prompts.chat_kwargs = lambda: {}
    dev = _dev_tasks("tool", limit)
    gpu = 99 if platform.system() == "Darwin" or os.environ.get("N21_GPU_LAYERS") else 0
    gpu_layers = int(os.environ.get("N21_GPU_LAYERS", gpu))

    rows = []
    try:
        for f in gguf_files:
            cached = BONUS_DIR / f"export-no-kwargs-{f.stem}.json"
            if cached.exists():
                banner(f"cached (no-template-kwargs) {f.name}")
                r = json.loads(cached.read_text(encoding="utf-8"))
                rows.append(r)
                continue
            banner(f"serve (no-template-kwargs) {f.name}")
            with export.Server(tools["server"], f, port=port, gpu_layers=gpu_layers) as srv:
                be = ServerBackend(srv.url, label=f.name)
                r = evaluate.run(be, dev, "tool", mode="zero", k=k, label="live")
            r["name"] = f.name
            r["size_mb"] = round(f.stat().st_size / 1e6, 1)
            r["template_kwargs_sent"] = False
            _save(f"export-no-kwargs-{f.stem}", r)
            rows.append(r)
    finally:
        prompts.chat_kwargs = orig_chat_kwargs

    with_kw_path = ROOT / "results" / "export.json"
    with_kw = json.loads(with_kw_path.read_text(encoding="utf-8")) if with_kw_path.exists() else None
    summary = {
        "experiment": "export_no_template_kwargs",
        "k": k,
        "limit": limit,
        "template_kwargs_sent": False,
        "files": [
            {
                "file": r["name"],
                "size_mb": r["size_mb"],
                "pass_k": r["pass_k"],
                "pass1": r["pass1"],
                "format": r["format"],
                "prompt_tokens_per_call": r["prompt_tokens_per_call"],
                "tokens_per_solved": r["tokens_per_solved"],
                "failures": r["failures"],
            }
            for r in rows
        ],
        "with_kwargs_ref": with_kw["files"] if with_kw else None,
    }
    _save("export_no_kwargs", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def run_attn_only(k: int = 3, batch_size: int = 16, limit: int | None = None) -> dict:
    """Bonus (+3): attention-only (q_proj,v_proj) parameter-matched to all-linear r=16.

    In Qwen3-0.6B:
      all-linear (7 proj/layer) at r=16 -> 10,092,544 trainable params
      q_proj,v_proj (2 proj/layer) at r=72, alpha=144 -> 10,321,920 trainable params (~2.27% diff; multiple of 8 for Tensor Cores)
    """
    banner("Bonus · Attention-only (q_proj,v_proj, r=72, α=144) vs all-linear (r=16, α=32)")
    out_rel = "adapters/bonus-attn-only"
    if not (ROOT / out_rel / "train_meta.json").exists():
        cfg = Config(contracts=("tool",), r=72, alpha=144, lr=2e-4, epochs=1.0,
                     target_modules=["q_proj", "v_proj"], out=out_rel, batch_size=1)
        meta = train(cfg)
    else:
        meta = json.loads((ROOT / out_rel / "train_meta.json").read_text(encoding="utf-8"))

    ev = _eval_adapter(out_rel, [("tool", "zero"), ("sql", "few")], k=k, batch_size=batch_size, limit=limit)
    _save("attn_only_tool_zero", ev["tool-zero"])
    _save("attn_only_sql_few", ev["sql-few"])

    ref_meta_p = ROOT / "adapters" / "n21-lora" / "train_meta.json"
    ref_meta = json.loads(ref_meta_p.read_text(encoding="utf-8")) if ref_meta_p.exists() else {}
    ref_tool_p = ROOT / "results" / "adapted-tool-zero.json"
    ref_sql_p = ROOT / "results" / "adapted-sql-few.json"
    ref_tool = json.loads(ref_tool_p.read_text(encoding="utf-8")) if ref_tool_p.exists() else {}
    ref_sql = json.loads(ref_sql_p.read_text(encoding="utf-8")) if ref_sql_p.exists() else {}

    summary = {
        "experiment": "attention_only_vs_all_linear",
        "k": k,
        "all_linear": {
            "target": "all-linear",
            "r": 16,
            "alpha": 32,
            "trainable_params": ref_meta.get("trainable_params"),
            "wall_s": ref_meta.get("wall_s"),
            "tool_pass_k": ref_tool.get("pass_k"),
            "tool_pass1": ref_tool.get("pass1"),
            "tool_tokens_per_solved": ref_tool.get("tokens_per_solved"),
            "sql_pass_k": ref_sql.get("pass_k"),
        },
        "attn_only": {
            "target": ["q_proj", "v_proj"],
            "r": 72,
            "alpha": 144,
            "trainable_params": meta.get("trainable_params"),
            "wall_s": meta.get("wall_s"),
            "tool_pass_k": ev["tool-zero"]["pass_k"],
            "tool_pass1": ev["tool-zero"]["pass1"],
            "tool_tokens_per_solved": ev["tool-zero"]["tokens_per_solved"],
            "sql_pass_k": ev["sql-few"]["pass_k"],
        },
    }
    _save("attn_only", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def run_both_contracts(k: int = 3, batch_size: int = 16, limit: int | None = None) -> dict:
    """Bonus (+5): train on BOTH contracts (tool + sql)."""
    banner("Bonus · Train both contracts (tool + sql)")
    out_rel = "adapters/bonus-both-contracts"
    if not (ROOT / out_rel / "train_meta.json").exists():
        cfg = Config(contracts=("tool", "sql"), r=16, alpha=32, lr=2e-4, epochs=1.0,
                     target_modules="all-linear", out=out_rel, batch_size=1)
        meta = train(cfg)
    else:
        meta = json.loads((ROOT / out_rel / "train_meta.json").read_text(encoding="utf-8"))

    ev = _eval_adapter(out_rel, [("tool", "zero"), ("sql", "zero"), ("sql", "few")],
                       k=k, batch_size=batch_size, limit=limit)
    for key, r in ev.items():
        _save(f"both_contracts_{key.replace('-', '_')}", r)

    summary = {
        "experiment": "train_both_contracts",
        "k": k,
        "config": {"contracts": ["tool", "sql"], "r": 16, "alpha": 32, "lr": 2e-4, "epochs": 1.0},
        "rows": meta["dataset"]["rows"],
        "supervised_share": meta["dataset"]["supervised_share"],
        "trainable_params": meta["trainable_params"],
        "wall_s": meta["wall_s"],
        "tool_zero": {
            "pass1": ev["tool-zero"]["pass1"],
            "pass_k": ev["tool-zero"]["pass_k"],
            "format": ev["tool-zero"]["format"],
            "tokens_per_solved": ev["tool-zero"]["tokens_per_solved"],
        },
        "sql_zero": {
            "pass1": ev["sql-zero"]["pass1"],
            "pass_k": ev["sql-zero"]["pass_k"],
            "format": ev["sql-zero"]["format"],
            "tokens_per_solved": ev["sql-zero"]["tokens_per_solved"],
        },
        "sql_few": {
            "pass1": ev["sql-few"]["pass1"],
            "pass_k": ev["sql-few"]["pass_k"],
            "format": ev["sql-few"]["format"],
            "tokens_per_solved": ev["sql-few"]["tokens_per_solved"],
        },
    }
    _save("both_contracts", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def run_micro_sweep(k: int = 3, batch_size: int = 16, limit: int | None = None) -> dict:
    """Bonus (+5): one-factor-at-a-time micro-sweep around (r=16, lr=2e-4).

    Rank axis (lr=2e-4 fixed, alpha=2*r): r in {4, 16, 64}
    LR axis   (r=16, alpha=32 fixed):     lr in {5e-5, 2e-4, 5e-4}
    """
    banner("Bonus · Micro-sweep rank × learning rate (OFAT)")
    grid = [
        ("r4_lr2e-4", 4, 8, 2e-4, "adapters/bonus-sweep-r4-lr2e-4"),
        ("r16_lr2e-4", 16, 32, 2e-4, "adapters/n21-lora"),
        ("r64_lr2e-4", 64, 128, 2e-4, "adapters/bonus-sweep-r64-lr2e-4"),
        ("r16_lr5e-5", 16, 32, 5e-5, "adapters/bonus-sweep-r16-lr5e-5"),
        ("r16_lr5e-4", 16, 32, 5e-4, "adapters/bonus-sweep-r16-lr5e-4"),
    ]
    rows = []
    for tag, r, alpha, lr, out_rel in grid:
        if tag == "r16_lr2e-4":
            meta = json.loads((ROOT / out_rel / "train_meta.json").read_text(encoding="utf-8"))
            t_res = json.loads((ROOT / "results" / "adapted-tool-zero.json").read_text(encoding="utf-8"))
            s_res = json.loads((ROOT / "results" / "adapted-sql-few.json").read_text(encoding="utf-8"))
        else:
            if not (ROOT / out_rel / "train_meta.json").exists():
                cfg = Config(contracts=("tool",), r=r, alpha=alpha, lr=lr, epochs=1.0,
                             target_modules="all-linear", out=out_rel, batch_size=1)
                meta = train(cfg)
            else:
                meta = json.loads((ROOT / out_rel / "train_meta.json").read_text(encoding="utf-8"))
            ev = _eval_adapter(out_rel, [("tool", "zero"), ("sql", "few")], k=k, batch_size=batch_size, limit=limit)
            t_res, s_res = ev["tool-zero"], ev["sql-few"]
            _save(f"sweep_{tag}_tool_zero", t_res)
            _save(f"sweep_{tag}_sql_few", s_res)

        final_loss = meta["loss_log"][-1]["loss"] if meta.get("loss_log") else None
        rows.append({
            "tag": tag,
            "r": r,
            "alpha": alpha,
            "lr": lr,
            "trainable_params": meta["trainable_params"],
            "final_loss": final_loss,
            "wall_s": meta["wall_s"],
            "tool_pass1": t_res["pass1"],
            "tool_pass_k": t_res["pass_k"],
            "tool_format": t_res["format"],
            "tool_tokens_per_solved": t_res["tokens_per_solved"],
            "sql_pass_k": s_res["pass_k"],
        })

    summary = {"experiment": "micro_sweep_rank_lr", "k": k, "rows": rows}
    _save("micro_sweep", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all",
                    choices=["all", "no-kwargs", "attn-only", "both-contracts", "sweep"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, help="optional dev limit for HF evals")
    ap.add_argument("--export-limit", type=int, default=30)
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()

    if a.only in ("all", "no-kwargs"):
        run_no_kwargs(k=a.k, limit=a.export_limit, port=a.port)
    if a.only in ("all", "attn-only"):
        run_attn_only(k=a.k, batch_size=a.batch, limit=a.limit)
    if a.only in ("all", "both-contracts"):
        run_both_contracts(k=a.k, batch_size=a.batch, limit=a.limit)
    if a.only in ("all", "sweep"):
        run_micro_sweep(k=a.k, batch_size=a.batch, limit=a.limit)


if __name__ == "__main__":
    main()
