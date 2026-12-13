# Hand-Written v1 Architecture & Deep-Understanding Guide

This guide is for building **`uc` v1 completely by hand** (before leaning on an LLM) so you develop genuine, lasting intuition for how real ML compilers work (Halide, TVM, MLIR, XLA, TorchInductor, tinygrad).

---

## 1. The Core Architectural Principle: One `UOp`, Three Strict IR Levels

A common trap in small ML compilers is cramming tensor graphs, memory aliasing, loops, reductions, and hardware bindings into one undifferentiated graph. When every pass accepts and produces the same untyped soup, bugs hide for weeks.

Keep **one** hash-consed `UOp(op, dtype, src, arg)` data structure—it is simple and lets you reuse `PatternMatcher` and `graph_rewrite` everywhere—but enforce **three explicit IR levels** with a **verifier** between every stage:

```text
  Python Tensor API  (~250 LOC pure frontend sugar)
          │
          ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ LEVEL 1 — Tensor IR  (Functional, Shape-Typed, No Loops)     │
 │  Ops: BUFFER, CONST, ALU, REDUCE, RESHAPE, PERMUTE, EXPAND,  │
 │       PAD, SHRINK, FLIP, CONTIGUOUS, DETACH, ASSIGN, GATHER  │
 │  Passes:                                                     │
 │   • Autodiff: Level 1 → Level 1 (pure graph transform!)      │
 │   • Kernel Partitioner: splits DAG into explicit KERNEL ops  │
 │     and resolves ASSIGN copy-on-write / live readers         │
 └──────────────────────────────┬───────────────────────────────┘
                                │  verify_level1(graph)
                                ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ LEVEL 2 — Loop / Index IR  (One Kernel, Scalar + Ranges)     │
 │  Ops: PARAM(buf_idx), RANGE(kind=OUT|REDUCE), ACC, LOAD,     │
 │       STORE, ALU, WHERE, CAST, BITCAST, SPECIAL, BARRIER     │
 │  Passes:                                                     │
 │   • Rangeify: lowers movement ops → affine indices + valid   │
 │     (wraps PAD in WHERE(valid, inner, 0) — always sound!)    │
 │   • Symbolic Simplifier + Interval Bounds Prover             │
 │   • Schedule Transforms: split, reorder, tile, unroll,       │
 │     upcast, parallel, bind (all fuzz-verified!)              │
 └──────────────────────────────┬───────────────────────────────┘
                                │  verify_level2(kernel)
                                ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ LEVEL 3 — Structured Loop Tree → Thin Backend Renderer       │
 │  Nodes: LOOP(range, body), IF(cond, body), STMT list         │
 │  Backends:                                                   │
 │   • Python Reference Interpreter (shares exact exec_alu!)    │
 │   • C99 + threads (`clang -O2 -fwrapv -ffp-contract=off -lm`)│
 │   • Optional CUDA (NVRTC + primary ctx + explicit sync)      │
 └──────────────────────────────────────────────────────────────┘
```

### Why This Separation Builds Deep Understanding

1. **Algorithm vs. Schedule (Halide / TVM):** Level 1 expresses *what* to compute; the Partitioner decides *DRAM traffic & fusion*; Level 2 decides *how one kernel executes* (tiling, SIMD, threads, GPU grid).
2. **Autodiff stays trivial (~100 lines):** Reverse-mode differentiation runs purely on Level 1 before any loops or memory exist. Explicit `DETACH` prevents hash-consing from collapsing `(u.detach() * u)` into `u * u`.
3. **No structural `end` aliasing traps:** Inside Level 2, reductions use explicit `ACC` / `REDUCE` nodes rather than overloading a buffer root inside a hash-consed `LOAD`.
4. **Alpha-normalized kernel caching falls out naturally:** Level 2 replaces global `BUFFER` IDs with positional `PARAM(0)`, `PARAM(1)`, … and local `RANGE(0)`, `RANGE(1)`, … so two structurally identical kernels always hit the compile cache (`stats.compiles == 0`).

---

## 2. Phase Verifiers (Write These *Before* Optimizing)

A 30–50 line verifier at each boundary catches ~80% of compiler bugs at the exact pass that introduced them:

### `verify_level1(root)` — Tensor IR Invariants
- Every node's `op` belongs to the Level 1 set (no `RANGE`, `LOAD`, `STORE`, `SPECIAL`).
- Every node has a valid `shape: tuple[int, ...]` with non-negative dims (reject negative dims).
- Operand dtypes and shapes match strictly (no implicit promotion; no implicit broadcasting in core IR).
- `REDUCE`: `0 <= pop <= rank`, non-bool dtype, no `max`/`min` over a 0-sized axis.
- `PAD`: all `(before, after) >= 0`. `SHRINK`: `0 <= s <= e <= dim`.
- Trainable leaves (`requires_grad=True`) are unique `BUFFER` nodes (never bare `EXPAND(CONST)` that hash-cons together across layers).

### `verify_level2(kernel)` — Single-Kernel Loop IR Invariants
- Every node's `op` belongs to Level 2 (no tensor movement ops or shapes remain).
- Every `LOAD`/`STORE` index is scalar `i32` and **provably within `[0, buf_size - 1]`** (under any enclosing validity guard) using your Week 1 interval prover.
- No unclosed `RANGE` escapes the kernel sink; `OUT` ranges wrap `REDUCE` ranges (never vice versa).
- `STORE` targets are distinct from `LOAD` inputs (no intra-kernel aliasing unless explicit `DEFINE_LOCAL` + `BARRIER`).
- All `PARAM` indices and `RANGE` IDs are normalized `0..k-1` before hashing into the compile cache.

---

## 3. Hand-Written v1 Roadmap (~1,200–1,800 LOC Total)

You can follow this repo's weekly test suites **in order**, keeping `v1` laser-focused on clean compiler fundamentals before chasing H100 cuBLAS parity (`v2`):

| Phase | Course Weeks | What You Build by Hand | Core Concept Mastered |
|---|---|---|---|
| **1** | Week 1 | `uop.py`, `symbolic.py`, `parse.py`, `uir.py` | Hash-consing, bottom-up fixed-point rewriting, exact target ALU semantics, interval bounds, linear-form canonicalization + general linear-sum `div`/`mod` |
| **2** | Weeks 2–3 | `linearize.py`, `interp.py`, `renderer_c.py`, `runtime/cpu.py` | Explicit fork detection + WAR ordering, compile-time bounds proofs, structured loop rendering, C99 UB traps (`-fwrapv`, NaN-safe `max`/`min`, `INT32_MIN`), differential testing (`interp == C`) |
| **3** | Weeks 4–5 | `rangeify.py` (tensors + movement ops) | Zero-copy views as index-expression substitution, sound `pad` (`WHERE(valid, inner, 0)`), `REDUCE` as register accumulator, fusion vs. materialization |
| **4** | Week 6a | `tensor.py`, `autodiff.py` | Lazy frontend, reverse-mode VJP on Level 1 (`DETACH`, tie-splitting `max`, gather/scatter-add, `_pool` for `conv2d`/`max_pool2d`), cross-`realize()` versioned `assign`, alpha-normalized compile cache |
| **5** | Week 6b | `nn/`, `optim.py`, `nn/state.py`, `models/{mnist,gpt2,resnet}.py` | Zero-copy `safetensors` mmap + `bf16`/`f16` `BITCAST`, real model verification against PyTorch |
| **6** | Week 7 | `opt.py` + CPU threads | Roofline modeling, loop transforms (`split`, `reorder`, `unroll`, `upcast`, `parallel`) as Level 2 rewrites, safe SIMD loads, **optimization fuzzing** (`UC_OPT_FUZZ`) |
| **7 (v1.5)** | Weeks 8, 10, 11 | `runtime/cuda.py`, `renderer_cuda.py`, `multi.py`, `jit.py`, `models/llama.py` | NVRTC + primary-context Driver API, SIMT `bind` + warp-shuffle reduce + tiled shared-mem SGEMM, `MultiUOp` sharding & ring allreduce (testable on `CPU:0..3`!), `@jit` capture/replay + symbolic `VAR` (`start_pos`) |
| **v2 (Stretch)** | Week 9 + Week 12–14 | `mma.sync`/`ldmatrix`, `cp.async` pipelining, chunk-level XOR swizzle, FlashAttention fwd+bwd, `UC_BEAM`, H100 peak tuning | Hardware-specific peak utilization after your compiler abstractions are rock solid |

> **Note on `lam.py` (Week 1):** Normal-order λ-calculus is a great side exercise in de Bruijn indices and reduction strategy, but remember it is **top-down** (leftmost-outermost) and cannot use your bottom-up `graph_rewrite`. Keep it self-contained in `lam.py`.

---

## 4. Property-Based Fuzzing Templates (Catch Unsoundness Early)

Write a 20-line Hypothesis test *at the end of each phase* before moving on. Every silent bug in ML compilers is an unsound rewrite or a subtle edge case (`-0.0`, `NaN`, `INT32_MIN`, odd shapes, duplicate gather indices).

### Phase 1 — Simplifier Soundness Fuzzer
```python
from hypothesis import given, strategies as st
# Generate random i32 expression trees over x in [-16, 16], y in [-16, 16]:
# 1. Simplify with your PatternMatcher
# 2. Evaluate BOTH original and simplified via exec_alu over all (x, y) corners + samples
# 3. Assert identical i32 bits AND verify bounds [vmin, vmax] contain every observed value
```

### Phase 3 — Movement-Op Composition Fuzzer
```python
# Generate random 2-to-4-op chains of reshape, permute, expand, pad, shrink, flip + ALU + reduce
# Include pad(alu(x)) and shrink-to-1 / odd prime shapes (3, 5, 7)
# Compare uc output bit-for-bit against NumPy
```

### Phase 4 — Numerical Finite-Difference Gradcheck
```python
def gradcheck(fn, xs, eps=1e-3, atol=1e-3):
  # Compare analytical backward() gradients against central differences (f(x+eps)-f(x-eps))/(2*eps) in float64
  # Run on: max with ties, relu at 0.0, detach(), pad/shrink, gather with duplicate indices, conv2d stride=2
```

### Phase 6 — Schedule Equivalence Fuzzer
Already built into `tests/week07/test_opts_correct.py` via `UC_OPT_FUZZ=<seed>`. Run it on odd prime shapes `(37, 53, 29)` whenever you add a new loop transform.

---

## 5. Active Self-Study Protocol (Beat Rote Recall)

Before writing code for any week:
1. **Hand-Trace One Kernel:** On paper, trace a 4-line program (e.g. `softmax`, `pad(x + 1)`, `matmul`, `conv2d`) from Level 1 → Level 2 → C, including exact index formulas and bounds intervals.
2. **Try to Break Every Rule:** Before committing any rewrite in `symbolic.py` or `opt.py`, write down one concrete input that would break it if its side condition were removed.
3. **Predict Kernels & Bytes First:** Before running `DEBUG=1`, predict the exact kernel count and DRAM bytes read/written. Any mismatch means either your mental model or your scheduler is wrong—figure out which.
4. **Keep `REPORT.md` as an Engineering Log:** Record every bug that took >20 minutes to find and which verifier check would have caught it immediately.
