"""Merge the adapter, convert to GGUF, quantise, and serve with llama-server.

  merged = base + (alpha / r) · B·A        (peft: merge_and_unload)
  convert_hf_to_gguf.py  → model-f16.gguf  (weights + tokenizer + the chat template, in one file)
  llama-quantize         → model-Q8_0.gguf, model-Q4_K_M.gguf
  llama-server --jinja   → applies the template stored in the GGUF; the lab re-runs the dev slice on it

Why re-evaluate after export: quantisation changes the weights, and the GGUF carries its OWN copy of the
chat template. Either can break the contract without any error, so the exported file is a new model
until the dev slice says otherwise.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .data import ROOT

LLAMA_TAG = "b12977"   # one pinned llama.cpp build for convert + quantize + serve (Homebrew 1.1.1 = build 12977)


def merge(adapter_dir: str, out_dir: str, model_id: str = "Qwen/Qwen3-0.6B") -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16)
    model = PeftModel.from_pretrained(base, str(ROOT / adapter_dir)).merge_and_unload()
    out = ROOT / out_dir
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(out)
    print(f"merged → {out}")
    return out


def llama_tools() -> dict:
    """Find convert_hf_to_gguf.py, llama-quantize and llama-server; explain how to get them if missing."""
    found = {"quantize": shutil.which("llama-quantize"), "server": shutil.which("llama-server")}
    src = Path(os.environ.get("LLAMA_CPP_DIR", ROOT / ".llama.cpp"))
    conv = src / "convert_hf_to_gguf.py"
    found["convert"] = str(conv) if conv.exists() else None
    found["src"] = str(src)
    return found


def fetch_converter(dest: Path | None = None) -> Path:
    """Sparse-clone only the converter + gguf-py at the pinned tag (~30 MB)."""
    dest = dest or ROOT / ".llama.cpp"
    if (dest / "convert_hf_to_gguf.py").exists():
        return dest
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG, "--filter=blob:none", "--sparse",
                    "https://github.com/ggml-org/llama.cpp.git", str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", "/convert_hf_to_gguf.py",
                    "/gguf-py/", "/conversion/"], check=True)
    return dest


def fetch_binaries() -> dict:
    """Linux/Colab/Windows: download the prebuilt build of the pinned tag (no compile)."""
    sys_name = platform.system()
    if sys_name == "Windows":
        dest = ROOT / ".llama-bin"
        if not list(dest.rglob("llama-server.exe")):
            import zipfile
            dest.mkdir(exist_ok=True)
            flavour = "win-vulkan-x64" if shutil.which("nvidia-smi") else "win-cpu-x64"
            url = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
                   f"llama-{LLAMA_TAG}-bin-{flavour}.zip")
            zf_path = dest / "llama.zip"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, zf_path)
            with zipfile.ZipFile(zf_path) as zf:
                zf.extractall(dest)
        exe = {p.name.lower(): str(p) for p in dest.rglob("llama-*.exe") if p.is_file()}
        return {"quantize": exe.get("llama-quantize.exe"), "server": exe.get("llama-server.exe")}
    if sys_name != "Linux":
        raise RuntimeError("on macOS: `brew install llama.cpp` (ships llama-quantize and llama-server)")
    dest = ROOT / ".llama-bin"
    if not list(dest.rglob("llama-server")):
        dest.mkdir(exist_ok=True)
        # GPU box (Colab T4): the CUDA build, so -ngl 99 serves on the GPU; otherwise the CPU build.
        flavour = "ubuntu-cuda-12.8-x64" if shutil.which("nvidia-smi") else "ubuntu-x64"
        url = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
               f"llama-{LLAMA_TAG}-bin-{flavour}.tar.gz")      # release assets are .tar.gz (checked for b12977)
        tgz = dest / "llama.tar.gz"
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, tgz)
        subprocess.run(["tar", "-xzf", str(tgz), "-C", str(dest)], check=True)
    exe = {p.name: str(p) for p in dest.rglob("llama-*") if p.is_file()}
    for p in exe.values():
        os.chmod(p, 0o755)
    return {"quantize": exe.get("llama-quantize"), "server": exe.get("llama-server")}


def convert(merged_dir: Path, out_gguf: Path, src: Path) -> Path:
    cmd = [sys.executable, str(src / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(out_gguf),
           "--outtype", "f16"]
    env = dict(os.environ, PYTHONPATH=str(src / "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    print("$", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True, env=env)
    return out_gguf


def quantize(binary: str, src_gguf: Path, qtype: str) -> Path:
    out = src_gguf.with_name(src_gguf.name.replace("-f16", f"-{qtype}"))
    print(f"$ llama-quantize {src_gguf.name} {out.name} {qtype}")
    subprocess.run([binary, str(src_gguf), str(out), qtype], check=True, stdout=subprocess.DEVNULL)
    return out


class Server:
    """Context manager: start llama-server on a GGUF, wait until healthy, stop on exit."""

    def __init__(self, binary: str, gguf: Path, port: int = 8090, ctx: int = 32768, gpu_layers: int | None = None):
        # -np 4 slots share -c: 32768 / 4 = 8192 tokens per slot, enough for a 6-step episode
        self.cmd = [binary, "-m", str(gguf), "--port", str(port), "--jinja", "-c", str(ctx), "-np", "4"]
        if gpu_layers is not None:
            self.cmd += ["-ngl", str(gpu_layers)]
        self.url = f"http://127.0.0.1:{port}"

    def __enter__(self):
        # stderr goes to a file, not a pipe: an undrained pipe fills up and freezes the server mid-run
        self.log = open(ROOT / "out" / "llama-server.log", "wb")
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=self.log)
        for _ in range(240):
            if self.proc.poll() is not None:
                tail = (ROOT / "out" / "llama-server.log").read_bytes().decode(errors="replace")[-800:]
                raise RuntimeError("llama-server exited: " + tail)
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(self.url + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        return self
            except OSError:
                pass
            time.sleep(0.5)
        raise RuntimeError("llama-server did not become healthy in 120 s")

    def __exit__(self, *a):
        self.log.close()
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def gguf_template(gguf: Path, src: Path) -> str | None:
    """Read the chat template stored inside the GGUF (the one llama-server will use with --jinja)."""
    sys.path.insert(0, str(src / "gguf-py"))
    from gguf import GGUFReader
    r = GGUFReader(str(gguf))
    f = r.fields.get("tokenizer.chat_template")
    if f is None:
        return None
    return bytes(f.parts[f.data[0]]).decode("utf-8")
