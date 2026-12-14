# Week 8 assignment — GPUs

**Done when:** `pytest tests/week{01..08}` passes, **all of week 6 passes again on the GPU** (`UC_DEVICE=CUDA pytest tests/week06`), and `pytest tests/week08 -m perf -s` meets its targets (output in `REPORT.md`).

## Deliverables

1. `compiler/uc/runtime/cuda.py`: NVRTC + `_v2` driver API through `ctypes` (retaining the primary context). Allocation, copies, launches, `uc.sync()`, events, error messages.
2. `compiler/uc/renderer_cuda.py`: CUDA C, with `SPECIAL` (grid and block indices), shared memory, barriers, and warp shuffles.
3. Axis binding as an optimization action, with guards. Defaults for elementwise, reduce, and matmul-like kernels.
4. The in-block reduction scheduling rule (softmax-style).
5. **Your tests:** at least **10** in `tests/week08/mine/`: odd sizes, large grids, mixed dtypes on GPU, and a
   differential test that runs a random UIR program on CPU and GPU and compares the results.

## Perf targets (vs PyTorch on your GPU)

v1 targets: add ≥ 60% · sum ≥ 50% · softmax ≥ 40% · sgemm (TF32 off) ≥ 25%  
(H100 stretch: add ≥ 80% · sum ≥ 70% · softmax ≥ 60% · sgemm ≥ 50%)

## Stretch

* A HIP backend for an AMD GPU (same renderer, `hiprtc`).
* `UC_BEAM` on GPU: search block sizes, register tiles, and the shared-memory K tile.
