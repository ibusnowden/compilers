# Week 11 assignment — SOTA inference and training

**Done when:** `pytest tests/week{01..11}` passes and both benchmarks meet their bars. Writing your own tests is optional this week. The final project proposal isn't.

## Deliverables

1. `uc/models/llama.py`: Llama / Qwen2 with a fixed-size KV cache and symbolic `start_pos`
   (`tests/week11/test_llama.py`).
2. `uc/jit.py`: capture and replay (`test_jit_replays_without_recompiling`). CUDA graphs are optional.
3. Inference: `python benchmarks/generate.py` prints coherent text at **≥ 25% of the bandwidth bound** (H100 stretch: ≥ 50%).
4. Training: `benchmarks/train_gpt2.py` matches `train_gpt2_torch.py`'s validation loss within 1% at equal tokens
   (use `TOTAL_TOKENS` for a shorter run while iterating; default 1B tokens), at **≥ 25% of PyTorch-eager MFU** (H100 stretch with bf16 + FA backward: ≥ 50%).
5. **Final project proposal** (see `docs/week12/final-project.md`), written before you start week 12.

## Report

The tokens/s table (and bound), both loss curves on one plot (`benchmarks/out/*.csv`), MFU for uc, torch eager, and
`torch.compile`, plus your top-5 kernels by time for one training step.
