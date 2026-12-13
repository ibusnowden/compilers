#!/usr/bin/env python3
"""Week 11: batch-1 decode speed for Qwen2.5-1.5B on your compiler, against the memory-bandwidth bound.
  python tools/download.py qwen && python benchmarks/generate.py "The capital of France is"
Tokenization uses the `tokenizers` package (not part of the compiler)."""
import json, os, sys, time, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler")); sys.path.insert(0, str(ROOT / "tests"))
from uc import Tensor, sync
from uc.jit import jit
from uc.nn.state import safe_load
from uc.models.llama import Llama
from ref.configs import llama_config_from_hf

DEV = os.environ.get("UC_DEVICE", "CUDA")
BW = float(os.environ.get("HBM_GBPS", 3350)) * 1e9     # H100 SXM HBM3; set HBM_GBPS for your GPU/CPU
d = ROOT / "data" / "qwen"
cfg = llama_config_from_hf(json.load(open(d / "config.json")))
sd = safe_load(str(d / "model.safetensors"))                          # bf16 on disk; keep it bf16 on the GPU
model = Llama.from_hf({k: v.to(DEV) for k, v in sd.items()}, cfg)
weight_bytes = sum(v.numel() * v.dtype.itemsize for v in sd.values())

@jit
def decode_step(tok_in, start_pos):
  return model(tok_in, start_pos=start_pos).realize()

from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(d / "tokenizer.json"))
prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
ids = tok.encode(prompt).ids
logits = model(Tensor(np.array([ids], np.int32), device=DEV), start_pos=0).realize(); sync(DEV)
out, times = [], []
for i in range(64):
  nxt = int(logits[0, -1].argmax().item()); out.append(nxt)
  sync(DEV); t0 = time.perf_counter()
  logits = decode_step(Tensor(np.array([[nxt]], np.int32), device=DEV), len(ids) + i)
  sync(DEV); times.append(time.perf_counter() - t0)
print(prompt + tok.decode(out))
tps = 1 / np.median(times[8:]); bound = BW / weight_bytes
print(f"\n{tps:.1f} tok/s; bandwidth bound {bound:.1f} tok/s -> {tps / bound:.0%} (v1 goal: >= 25%, H100 stretch: 50%)")
