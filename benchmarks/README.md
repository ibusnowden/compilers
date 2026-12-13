# Benchmarks (weeks 7–11)

These are scripts, not tests. Run them on your machine and keep the numbers in your `REPORT.md`.

| script | week | what it measures |
|---|---|---|
| `roofline.py` | 7–9 | achieved FLOP/s, GB/s, and arithmetic intensity table for a sweep of kernels (CPU or CUDA) |
| `generate.py` | 11 | Qwen2.5-1.5B decode tokens/s at batch 1, as a fraction of the memory-bandwidth bound (`HBM_GBPS`) |
| `train_gpt2.py` | 11 | GPT-2 124M on FineWeb with **your** compiler (writes `benchmarks/out/uc.csv`; scale via `TOTAL_TOKENS`) |
| `train_gpt2_torch.py` | 11 | the same run in PyTorch (`torch.csv`, or `torch_compile.csv` with `COMPILE=1`) |

Targets for week 11 (scale `TOTAL_TOKENS`, `HBM_GBPS`, `PEAK_TFLOPS` to your GPU):

* **Inference:** batch-1 decode ≥ 25% of `bandwidth / bytes_of_weights` tokens/s for v1 (50% stretch on H100).
* **Training:** at equal tokens, your validation loss matches `train_gpt2_torch.py` within 1%; MFU ≥ 25% of PyTorch eager for v1 (50% stretch with bf16 + FlashAttention backward).
