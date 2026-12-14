# Week 9 assignment — tensor cores, GEMM, conv, flash attention

**Done when:** `pytest tests/week{01..09}` and `UC_DEVICE=CUDA pytest tests/week06` pass, and `pytest tests/week09 -m perf -s` meets its targets (output in `REPORT.md`).

## Deliverables

1. `f16`, `bf16` end to end (casts, loads, stores, safetensors), with f32 accumulation.
2. A `WMMA` UOp and the `tc` optimization action (`mma.sync` + `ldmatrix` + shared-memory staging). *(Stretch: chunk-level XOR swizzle + ≥ 2-stage `cp.async` pipelining with dynamic shared memory > 48 KB.)*
3. Implicit-GEMM convolutions that use tensor cores.
4. Flash attention (forward), causal and GQA, one kernel (`test_flash_attention_correct`, `test_flash_attention_is_one_kernel`).
5. **Your tests:** at least **10** in `tests/week09/mine/`: a single-MMA test against numpy, edge tiles (sizes not divisible by 16), f16 overflow behavior, and attention with T=1 and T not divisible by the block size.

## Perf targets (vs PyTorch on your GPU)

v1 targets: bf16 GEMM 4096 ≥ 20% · conv ≥ 15% · flash attention ≥ 20% · T = 32768 runs.  
(H100 v2 stretch with `cp.async` + swizzle: bf16 GEMM 8192 ≥ 50% · conv ≥ 30% · flash attention ≥ 40%.)

## Stretch (the best one in the course)

* `wgmma` + TMA + warp specialization on Hopper. Target ≥ 75% of cuBLAS.
