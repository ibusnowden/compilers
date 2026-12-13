# Hand-Written v1 Architecture: First-Class Memory & Placement

This guide is for building **`uc` v1 completely by hand** (before leaning on an LLM) so you develop genuine, lasting intuition for how real ML compilers work (Halide, TVM, MLIR Bufferization/MemRef, XLA GSPMD/Buffer Assignment, CuTe, Triton, tinygrad).

---

## 1. The Core Insight: Make Memory & Placement First-Class

Most toy ML compilers treat **compute** as first-class and bolt **memory** and **placement** on later as backend hacks:
- Flat DRAM buffers appear magically at schedule time; buffer reuse and in-place mutation (`assign`) are ad-hoc.
- CPU cache tiles, GPU `__shared__` memory, registers, and multi-GPU sharding get invented as four separate, incompatible mechanisms across weeks 7, 8, 9, and 10.

In real ML hardware, **moving bytes costs 10–100× more than FLOPs**. So every value in the compiler should know two orthogonal, first-class facts:

1. **Memory (`MemSpace` + `BufferAlloc` + `Layout`):** *Where in the memory hierarchy* data lives (`GLOBAL` / `SHARED` / `REG`), its explicit lifetime `[birth, death]` and aliasing/ownership, and how logical coordinates map to physical addresses (row-major, tiled, padded, chunk-swizzled).
2. **Placement (`Placement` + `ExecScope`):**
   - **Horizontal placement (across devices, Stage 1):** Which device mesh holds a tensor and how each axis is distributed (`Replicated`, `Sharded(mesh_axis)`, or `Partial(reduce_op)`).
   - **Vertical placement (within one device, Stage 3):** Which execution scope owns each loop axis (`SERIAL`, `PARALLEL`, `SIMD`, `BLOCK_X/Y/Z`, `WARP`, `THREAD_X/Y/Z`, `UNROLL`) and at which loop level a tile is staged (`stage(buf, space, at_range)`).

Everything hard in ML compilers collapses into **explicit transitions** on these two axes:
- **Multi-GPU communication** (`AllReduce`, `AllGather`, `ReduceScatter`, `Send/Recv`) is just a **horizontal placement transition** (`REDISTRIBUTE`): e.g. `Partial(ADD) → Replicated` *is* `AllReduce`!
- **Shared-memory GEMM / FlashAttention / CPU L1 blocking** is just a **vertical memory-space transition** (`STAGE` / `COPY`): staging a tile from `GLOBAL → SHARED` at loop scope `k_o`, then `SHARED → REG` at the inner tile.
- **Buffer reuse & `assign` safety** is just **Bufferization** (MLIR One-Shot Bufferization / XLA Buffer Assignment): turning pure functional tensors into explicit `ALLOC` / `ALIAS` / `REUSE` / `COPY_ON_WRITE` decisions with verifiable lifetimes!

---

## 2. One `UOp` Data Structure, Four Strict Stages + Verifiers

Keep **one** hash-consed `UOp(op, dtype, src, arg)` node class—so `PatternMatcher` and `graph_rewrite` work everywhere—while enforcing **four explicit IR stages** with a verifier between every stage:

```text
  Python Tensor API  (~250 LOC pure frontend sugar)
          │
          ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │ STAGE 1 — Functional Tensor IR + Horizontal Placement                │
 │  Types: (shape, dtype, Placement(mesh, axes))                        │
 │  Ops:   INPUT, CONST, ALU, REDUCE, RESHAPE/PERMUTE/EXPAND/PAD/       │
 │         SHRINK/FLIP, CONTIGUOUS, DETACH, ASSIGN, GATHER, REDISTRIBUTE│
 │  Passes:                                                             │
 │   • Autodiff: Stage 1 → Stage 1 (respects DETACH & logical Placement)│
 │   • Placement Propagation: resolves Sharded/Partial/Replicated and   │
 │     inserts minimal REDISTRIBUTE (AllReduce / AllGather / Transfer)  │
 └──────────────────────────────┬───────────────────────────────────────┘
                                │  verify_stage1(graph)
                                ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │ STAGE 2 — Fusion, Bufferization & Memory Planning (First-Class Mem)  │
 │  Types: BufferAlloc(id, size, dtype, device, space=GLOBAL, layout)   │
 │  Ops:   KERNEL(inputs, outputs, body), ALLOC, FREE, ALIAS, COPY      │
 │  Passes:                                                             │
 │   • Kernel Partitioner: fuses elementwise/views; chooses DRAM cuts   │
 │   • Bufferizer: resolves ASSIGN (copy-on-write / live readers) and   │
 │     maps every kernel output to an explicit BufferAlloc              │
 │   • Memory Planner: computes liveness [birth, death] and reuses      │
 │     dead GLOBAL slots (pool/offset allocator, 2–5× lower peak RAM!)  │
 └──────────────────────────────┬───────────────────────────────────────┘
                                │  verify_stage2(schedule)
                                ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │ STAGE 3 — Loop / Tile IR + Vertical Placement (Single Kernel)        │
 │  Types: scalar/vec DType, MemSpace(GLOBAL|SHARED|REG), ExecScope     │
 │  Ops:   PARAM(slot, space, layout), LOCAL_ALLOC(space=SHARED|REG),   │
 │         RANGE(scope), ACC, LOAD(space), STORE(space), COPY(dst,src), │
 │         ALU, WHERE (sound PAD mask!), CAST, BITCAST, BARRIER         │
 │  Passes:                                                             │
 │   • Rangeify: lowers movement ops → affine index + valid mask        │
 │     (wraps PAD in WHERE(valid, inner, 0) — always sound!)            │
 │   • Symbolic Simplifier + Interval Bounds Prover                     │
 │   • Schedule & Placement Transforms: split, reorder, bind(ExecScope),│
 │     stage(src, space=SHARED|REG, at_range), swizzle (all fuzzed!)    │
 └──────────────────────────────┬───────────────────────────────────────┘
                                │  verify_stage3(kernel)
                                ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │ STAGE 4 — Structured Loop Tree → Thin Backend Renderer               │
 │  Nodes: LOOP(range, body), IF(cond, body), STMT list                 │
 │  Backends:                                                           │
 │   • Python Reference Interpreter (shares exact exec_alu!)            │
 │   • C99 + threads (`clang -O2 -fwrapv -ffp-contract=off -lm`)        │
 │   • Optional CUDA (NVRTC + primary ctx + explicit `uc.sync()`)       │
 └──────────────────────────────────────────────────────────────────────┘
```

---

## 3. Minimal First-Class Types (~60 Lines Total)

These four tiny immutable dataclasses give your entire compiler first-class memory and placement without bloat:

```python
from dataclasses import dataclass
from enum import Enum, auto

class MemSpace(Enum):
  GLOBAL = auto()   # DRAM / HBM (persists across kernels)
  SHARED = auto()   # GPU __shared__ / CPU scratchpad (scoped to a threadblock / tile)
  REG    = auto()   # Per-thread / per-lane register tile or accumulator

class ExecScope(Enum):
  SERIAL   = auto() # ordinary loop
  UNROLL   = auto() # compile-time unrolled loop
  SIMD     = auto() # vector lanes (float4 / float8)
  PARALLEL = auto() # CPU worker threads
  BLOCK_X  = auto(); BLOCK_Y = auto(); BLOCK_Z = auto()   # GPU grid
  WARP     = auto()                                       # 32-lane warp
  THREAD_X = auto(); THREAD_Y = auto(); THREAD_Z = auto() # GPU block

@dataclass(frozen=True)
class Placement:
  """Horizontal placement across a device mesh (default: single device, all Replicated)."""
  devices: tuple[str, ...]          # e.g. ("CPU:0",) or ("CUDA:0", "CUDA:1", "CUDA:2", "CUDA:3")
  shard_axis: int | None = None     # None = Replicated; int = evenly sharded along that tensor axis
  partial_op: str | None = None     # e.g. "add" after matmul over a sharded K axis -> needs AllReduce

@dataclass(frozen=True)
class BufferAlloc:
  """First-class physical memory allocation produced by Stage 2 Bufferization."""
  id: int
  size: int                         # element count
  dtype: object                     # DType
  device: str                       # single concrete device ("CPU:0", "CUDA:0", ...)
  space: MemSpace = MemSpace.GLOBAL
  byte_offset: int = 0              # offset inside a pooled arena (Memory Planner)
  aliases: int | None = None        # parent BufferAlloc.id if zero-copy view / in-place reuse
```

### How Unified Placement & Memory Work in Practice

1. **Data-Parallel & Tensor-Parallel Training (Stage 1):**
   - Megatron MLP: `X` is `Replicated`, `W1` is `Sharded(1)` (columns), `W2` is `Sharded(0)` (rows).
   - `H = relu(X @ W1)` stays `Sharded(1)` with **zero communication**.
   - `Y = H @ W2` contracts over the sharded axis → produces `Placement(devs, shard_axis=None, partial_op="add")`.
   - The next consumer requiring `Replicated` triggers **one** `REDISTRIBUTE(Partial("add") → Replicated)` = **one `AllReduce`**.
   - Because autodiff runs on **Stage 1 logical `Placement`**, a replicated scalar loss has one logical cotangent `1.0`—completely avoiding the $N\times$ gradient bug of post-lowering autodiff!
2. **Bufferization & `assign` (Stage 2):**
   - Every realized tensor holds a handle to a `BufferAlloc`.
   - `a.assign(b)` checks whether any other live unrealized graph still references `a`'s old `BufferAlloc`. If yes, Bufferization emits an explicit `COPY` (or allocates a fresh `BufferAlloc` for `a`'s new version); if no, it writes **in place** into `a`'s `BufferAlloc`.
   - Non-overlapping intermediate `BufferAlloc`s (determined by liveness intervals `[first_kernel, last_kernel]`) share the same pooled memory slot (`byte_offset`)—cutting peak training memory automatically.
3. **Tiled GEMM & FlashAttention (Stage 3):**
   - `stage(A_view, space=MemSpace.SHARED, at_range=k_o)` inserts a `LOCAL_ALLOC(SHARED)` + cooperative `COPY(SHARED, GLOBAL)` + `BARRIER` inside loop `k_o`, and rewrites inner `LOAD`s to read `SHARED`!
   - `swizzle(buf, chunk_bytes=16)` attaches a chunk-level XOR layout (`col ^ ((row % 8) << 3)`) directly to the `SHARED` buffer's index map—never touching the algorithm.
   - `stage(C_acc, space=MemSpace.REG, at_range=k_o)` keeps the register tile in `REG` across the K-loop.

---

## 4. Phase Verifiers (Write These *Before* Optimizing)

A 30–50 line verifier at each stage boundary catches ~80% of compiler bugs at the exact pass that introduced them:

### `verify_stage1(root)` — Tensor IR & Horizontal Placement
- Only Stage 1 ops appear (no `RANGE`, `LOAD`, `STORE`, `LOCAL_ALLOC`, `BARRIER`).
- Valid non-negative shapes; strict dtype/shape matching (no implicit promotion/broadcasting).
- `REDUCE`: `0 <= pop <= rank`, non-bool, no `max`/`min` over a 0-sized axis. `PAD >= 0`, `0 <= s <= e <= dim`.
- Trainable leaves (`requires_grad=True`) are unique `INPUT` buffers (never bare `EXPAND(CONST)` that merge across layers).
- **Placement soundness:** every multi-input op has compatible `Placement`s (any mismatch must pass through an explicit `REDISTRIBUTE`); no `Partial` tensor reaches `.numpy()` or a non-linear op (`relu`, `div`, `max`) without first reducing via `REDISTRIBUTE`.

### `verify_stage2(schedule)` — Bufferization & Memory Safety
- Every kernel input is either an existing live `BufferAlloc` or produced by an earlier kernel in topological order.
- **No use-after-free & no write-after-read aliasing:** two `BufferAlloc`s sharing a physical pool range `[byte_offset, byte_offset + bytes)` have strictly disjoint liveness intervals `[birth, death]`.
- Every cross-device edge goes through an explicit `COPY` / `REDISTRIBUTE` op (never a kernel directly reading a buffer on another device).
- Every kernel's `BufferAlloc`s match its `device` and `space == MemSpace.GLOBAL`.

### `verify_stage3(kernel)` — Loop IR, Vertical Placement & Bounds
- Only Stage 3 ops appear (no tensor shapes or movement ops remain).
- Every `LOAD`/`STORE` index is scalar `i32` and **provably within `[0, buf_size - 1]`** (under its enclosing validity guard) via the Week 1 interval prover.
- `ExecScope` legality: `OUT` ranges wrap `REDUCE` ranges; `BLOCK_*` wraps `THREAD_*`; `REDUCE` ranges are never naively bound to `PARALLEL`/`BLOCK_*` without a two-stage/warp reduction; `SHARED` writes are separated from subsequent cross-thread `SHARED` reads by a `BARRIER`.
- `LOCAL_ALLOC(SHARED)` total size fits within device shared-memory limits (or sets dynamic smem attribute > 48 KB).
- All `PARAM` slots and `RANGE` IDs are alpha-normalized `0..k-1` before hashing into the compile cache.

---

## 5. Hand-Written v1 Roadmap (~1,400–2,000 LOC Total)

You can follow this repo's weekly test suites **in order**, layering memory and placement cleanly from day one:

| Phase | Course Weeks | What You Build by Hand | Core Concept Mastered |
|---|---|---|---|
| **1** | Week 1 | `uop.py`, `symbolic.py`, `parse.py`, `uir.py` | Hash-consing, bottom-up fixed-point rewriting, exact target ALU semantics, interval bounds, linear-form canonicalization + general linear-sum `div`/`mod` |
| **2** | Weeks 2–3 | `linearize.py`, `interp.py`, `renderer_c.py`, `runtime/cpu.py` | Explicit `BufferAlloc` ownership (structural fork detection + WAR), compile-time bounds proofs, structured loop rendering, C99 UB traps (`-fwrapv`, NaN-safe `max`/`min`, `INT32_MIN`), differential testing (`interp == C`) |
| **3** | Weeks 4–5 | `rangeify.py` (tensors + movement ops) | Zero-copy views as index-expression substitution, sound `pad` (`WHERE(valid, inner, 0)`), `REDUCE` in `MemSpace.REG`, fusion vs. DRAM materialization |
| **4** | Week 6a | `tensor.py`, `autodiff.py`, `schedule.py` (Bufferizer + Memory Planner) | Lazy frontend, Stage-1 autodiff (`DETACH`, tie-splitting `max`, gather/scatter-add, `_pool`), explicit Bufferization (`ASSIGN` CoW + liveness-based buffer reuse), alpha-normalized compile cache |
| **5** | Week 6b | `nn/`, `optim.py`, `nn/state.py`, `models/{mnist,gpt2,resnet}.py` | Zero-copy `safetensors` mmap + `bf16`/`f16` `BITCAST`, real model verification against PyTorch |
| **6** | Week 7 | `opt.py` + CPU threads | Roofline modeling, `ExecScope` (`PARALLEL`, `SIMD`, `UNROLL`) + `stage(..., MemSpace.REG)` loop rewrites, safe SIMD loads, **optimization fuzzing** (`UC_OPT_FUZZ`) |
| **7 (v1.5)** | Weeks 8, 10, 11 | `runtime/cuda.py`, `renderer_cuda.py`, `multi.py`, `jit.py`, `models/llama.py` | NVRTC + primary-context Driver API + `uc.sync()`, `ExecScope.BLOCK_*/THREAD_*` + `stage(..., MemSpace.SHARED)` + `BARRIER`, Stage-1 `Placement` + `REDISTRIBUTE` (testable on `CPU:0..3`!), `@jit` capture/replay + symbolic `VAR` (`start_pos`) |
| **v2 (Stretch)** | Week 9 + Week 12–14 | `mma.sync`/`ldmatrix`, async `COPY` (`cp.async` double-buffering), chunk-level `SHARED` swizzle, FlashAttention fwd+bwd, `UC_BEAM`, H100 peak tuning | Hardware-specific peak utilization expressed on the exact same `MemSpace`/`ExecScope` primitives |

> **Note on `lam.py` (Week 1):** Normal-order λ-calculus is a great side exercise in de Bruijn indices and reduction strategy, but remember it is **top-down** (leftmost-outermost) and cannot use your bottom-up `graph_rewrite`. Keep it self-contained in `lam.py`.

---

## 6. Property-Based Fuzzing Templates (Catch Unsoundness Early)

Write a 20-line Hypothesis test *at the end of each phase* before moving on. Every silent bug in ML compilers is an unsound rewrite, a broken memory lifetime, or an edge case (`-0.0`, `NaN`, `INT32_MIN`, odd shapes, duplicate gather indices).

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

### Phase 4 — Bufferization & Gradcheck Fuzzer
```python
def gradcheck(fn, xs, eps=1e-3, atol=1e-3):
  # 1. Compare analytical backward() gradients against central differences in float64
  #    on: max with ties, relu at 0.0, detach(), pad/shrink, gather with duplicate indices, conv2d stride=2
  # 2. Run random sequences of lazy ops + assign() + realize() in shuffled orders and assert
  #    memory-planned reuse produces bit-identical results to fresh-buffer-per-kernel execution!
```

### Phase 6–7 — Schedule & Placement Equivalence Fuzzer
- **Vertical (Schedule):** `tests/week07/test_opts_correct.py` via `UC_OPT_FUZZ=<seed>` on odd prime shapes `(37, 53, 29)` — verify any random legal combination of `split`/`reorder`/`bind(ExecScope)`/`stage(SHARED|REG)` matches unoptimized execution.
- **Horizontal (Placement):** Pick random `Placement`s (`Replicated`, `Sharded(0)`, `Sharded(1)`) on `CPU:0..3` for matmul/MLP graphs and assert identical outputs + gradients against single-device execution.

---

## 7. Active Self-Study Protocol (Beat Rote Recall)

Before writing code for any week:
1. **Hand-Trace One Kernel:** On paper, trace a 4-line program (`softmax`, `pad(x + 1)`, tiled `matmul`, Megatron MLP) across all 4 stages: `Placement` → `BufferAlloc` lifetimes → `MemSpace`/`ExecScope` loop IR → C/CUDA.
2. **Try to Break Every Rule:** Before committing any rewrite in `symbolic.py`, `schedule.py`, or `opt.py`, write down one concrete input that would break it if its side condition or verifier check were removed.
3. **Predict Kernels, Peak RAM & Bytes First:** Before running `DEBUG=1`, predict the exact kernel count, peak `GLOBAL` buffer bytes, and DRAM bytes moved. Any mismatch exposes a gap in your mental model or your bufferizer.
4. **Keep `REPORT.md` as an Engineering Log:** Record every bug that took >20 minutes to find and which stage verifier would have caught it immediately.
