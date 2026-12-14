"""Weeks 7–11 reference sheet specifications (10-411 style, zero fluff)."""
from template import DarkSVG, hl_uir, op_pill as op

def _hero(uir_code: str, svg_title: str, svg_html: str, code_title: str = "UIR") -> str:
  return f"""
<div class="hero">
  <div><div class="hero-label">{code_title}</div><pre>{hl_uir(uir_code)}</pre></div>
  <div><div class="hero-label">{svg_title}</div><div class="hero-svg">{svg_html}</div></div>
</div>"""

# ===================================================================== WEEK 7
def week07():
  g = DarkSVG(290, 92)
  g.box(4, 8, 80, 22, "GLOBAL (DRAM)", stroke="#5b9bff", size=8.0)
  g.box(4, 36, 80, 22, "LOCAL (L1/pad)", stroke="#61d6d6", size=8.0)
  g.box(4, 64, 80, 22, "REG (4x8 tile)", stroke="#ffffc0", size=8.0)
  g.arrow(44, 30, 44, 36, "#5b9bff")
  g.arrow(44, 58, 44, 64, "#61d6d6")
  g.box(106, 8, 178, 78, "i_o (THREAD)  -> cores\n  j_o (LOOP)  -> L1 tile\n    k (LOOP)  -> stream\n      i_i, j_i (UPCAST)\n      -> float8 SIMD", stroke="#c8a0e0", size=7.5)
  g.arrow(84, 47, 106, 47, "#c8a0e0")

  p1 = f"""
<h1>Memory hierarchies &amp; threading</h1>
<p class="subtitle">Kernel optimizations are legality-checked rewrites on ranges; every schedule preserves exact semantics.</p>
{_hero('''%buf = extern 4 slot=0 dtype=f32
%i = range 4 slot=0 axis=LOCAL
%kernel = end (store (index %buf %i) 6.0) %i
%0 = assert (after %buf (call %kernel)) [6.0 6.0 6.0 6.0]''', "MEMORY TIERS & AXIS SCOPES", g.render())}
<p>A modern CPU core executes ~32 <code>f32</code> FLOPs/cycle (2&times; 8-wide FMA pipes, ~4-cycle latency &rArr; 8 FMAs in flight) while DRAM feeds ~10 B/cycle. Performance is bounded by the <strong>roofline</strong>: <code>min(peak_flops, AI &times; bandwidth)</code>, where <code>AI = FLOPs / DRAM_bytes</code>.</p>

<h2>Schedule actions as UOp range rewrites</h2>
<table>
  <thead><tr><th style="width:82pt">Action</th><th style="width:142pt">Range rewrite</th><th>Hardware effect &amp; legality</th></tr></thead>
  <tbody>
    <tr><td>{op("split")} <code>(r, T)</code></td><td><code>r &rarr; r_o&middot;T + r_i</code>, <code>r_i &isin; [0, T)</code></td><td>Creates tile loops. Must divide <i>N</i> or emit guard/remainder.</td></tr>
    <tr><td>{op("reorder")}</td><td>Permute loop nesting order</td><td>Improves L1/L2 locality; output ranges remain outside reduces.</td></tr>
    <tr><td>{op("unroll")} <code>(r)</code></td><td>Duplicate body for <code>r = 0..T-1</code></td><td>Removes loop overhead, exposes ILP (keep <i>T</i> small).</td></tr>
    <tr><td>{op("upcast")} <code>(r)</code></td><td><code>T</code> lanes &rarr; <code>f32.vec(T)</code> / reg tile</td><td>SIMD vectorization + independent accumulators (hide FMA latency).</td></tr>
    <tr><td>{op("bind")} <code>(r, scope)</code></td><td>Assign <code>axis=THREAD|LOCAL|UPCAST</code></td><td>Maps outer output range across worker threads (never naive reduce!).</td></tr>
  </tbody>
</table>

<h2>Goto-style CPU SGEMM schedule</h2>
<div class="cols2">
  <div>
    <pre style="margin:0;font-family:'JetBrainsMono NF',monospace;font-size:7.5pt;line-height:1.4;background:#f4f5f7;padding:5pt 7pt;">split(i, 4); split(j, 8); split(k, 64)
upcast(i_i); upcast(j_i)  # 4x8 = 32 reg accs
reorder(i_o, j_o, k_o, k_i, i_i, j_i)
bind(i_o, THREAD)         # pthreads / OpenMP</pre>
  </div>
  <div>
    <p class="tight">Per <code>k_i</code> step: load 4 scalars of <code>A</code> + 1 <code>float8</code> of <code>B</code> &rarr; <strong>32 FMAs</strong> (1/8 peak with 1 accumulator &rarr; full peak with 8&ndash;12+ independent accumulators).</p>
    <p class="tight">Measure roofs via <code>benchmarks/roofline.py CPU</code> using <code>stats.flops</code> and <code>stats.bytes</code>.</p>
  </div>
</div>

<div class="panel">
  <h3>Correctness invariant: optimization fuzzing</h3>
  <p class="tight"><code>UC_OPT=0</code> disables all schedule transforms; <code>UC_OPT_FUZZ=seed</code> applies random legal action sequences to every kernel. Results must match across odd prime shapes (e.g. <code>37&times;53&times;29</code>).</p>
  <pre>pytest tests/week07/test_opts_correct.py &amp;&amp; pytest tests/week07 -m perf -s</pre>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 7 introduces explicit range axis types, LOCAL address space, barriers, and vectorized dtypes.</p>
<div class="defs">
  <div class="dk">ExecScope</div><div><code>LOOP</code> (serial), <code>UPCAST</code> (SIMD/register tile), <code>LOCAL</code> (shared/block), <code>THREAD</code> (CPU workers).</div>
  <div class="dk">MemSpace</div><div><code>GLOBAL</code> (DRAM), <code>LOCAL</code> (L1/scratchpad buffer scoped to a tile/block), <code>ALU</code>/<code>REG</code> (thread-private vars).</div>
  <div class="dk">Vectorization</div><div><code>f32.vec(8)</code> emits clang <code>ext_vector_type(8)</code>. Requires proven stride-1 contiguity <code>base + lane</code>.</div>
  <div class="dk">False sharing</div><div>Parallelize outer output ranges so worker threads write disjoint 64-byte cache lines.</div>
</div>

<table>
  <thead>
    <tr><th style="width:60pt">Op / Attr</th><th>Meaning and arguments</th><th style="width:52pt">Scope / Space</th><th style="width:126pt">Legality &amp; lowering</th><th class="num" style="width:32pt">Cost</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("range")} <code>axis=</code></td><td><code>axis=LOOP|UPCAST|LOCAL|THREAD</code> on range <i>N</i>.</td><td><code>ExecScope</code></td><td><code>THREAD</code>/<code>LOCAL</code> only on independent ranges (not raw reduces).</td><td class="num">0</td></tr>
    <tr><td>{op("local")}</td><td>Tile/block-scoped scratchpad buffer (<code>addrspace=LOCAL</code>).</td><td><code>LOCAL</code></td><td>Allocated per thread-group; fits in L1/shared memory.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("barrier")}</td><td>Synchronize all lanes/threads sharing a <code>LOCAL</code> buffer.</td><td><code>void</code></td><td>Required between <code>LOCAL</code> write and cross-thread <code>LOCAL</code> read.</td><td class="num">1</td></tr>
    <tr><td>{op("call")} (kernel)</td><td>Invoke a scheduled kernel <code>%k</code> with bound <code>GLOBAL</code> buffers.</td><td>host &rarr; dev</td><td>Dispatches across <code>UC_THREADS</code> worker pool; records <code>stats</code>.</td><td class="num">1+C</td></tr>
    <tr class="sep"><td>{op("load")} (vec)</td><td>Vector load of <i>W</i> contiguous elements (<code>base + lane</code>).</td><td><code>ALU</code> vec</td><td>Proven stride-1 via Week 1 simplifier; fallback to scalar gather.</td><td class="num"><i>W</i></td></tr>
    <tr><td>{op("reduce")} (vec)</td><td>Reduce over an <code>UPCAST</code> axis &rarr; horizontal reduction.</td><td><code>REG</code></td><td>Sum/max across vector lanes at epilogue before scalar store.</td><td class="num"><i>W</i></td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Aligned <code>float8*</code> SIGSEGV trap</h3>
      <pre>typedef float float8 __attribute__((ext_vector_type(8)));
// BAD: *(float8*)(B + idx) -> aligned vmovaps (SIGSEGV!)
float8 b; memcpy(&amp;b, B + idx, sizeof(b)); // vmovups ✓</pre>
      <p class="small tight"><code>ext_vector_type(8)</code> demands 32-byte alignment, while <code>malloc</code>/NumPy only guarantee 16-byte alignment. Always emit <code>memcpy</code> (or allocate with <code>aligned_alloc(64, ...)</code>).</p>
    </div>
    <div>
      <h3>Two-stage parallel reduction</h3>
      <pre># Stage 1 (parallel over T threads):
partial[tid] = sum(x[tid*chunk : (tid+1)*chunk])
# Stage 2 (1 thread):
out[0] = sum(partial[0 : T])</pre>
      <p class="small tight">A scalar output has no outer output range to parallelize. Split the reduce range into two kernels (or a tree) to saturate all cores&rsquo; DRAM bandwidth.</p>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 8
def week08():
  g = DarkSVG(290, 92)
  g.box(4, 10, 74, 24, "GLOBAL (grid)", stroke="#5b9bff", size=8.0, sub="blockIdx.x/y/z")
  g.box(94, 10, 78, 24, "LOCAL (block)", stroke="#61d6d6", size=8.0, sub="threadIdx + smem")
  g.box(188, 10, 98, 24, "WARP / WMMA", stroke="#ff6666", size=8.0, sub="32 lanes · m16n8k16")
  g.arrow(78, 22, 94, 22, "#5b9bff")
  g.arrow(172, 22, 188, 22, "#61d6d6")
  g.box(4, 52, 282, 32, "HBM (GLOBAL) --cp.async--> __shared__ (LOCAL, swizzled)\n             --ldmatrix--> regs (ALU) --mma.sync--> f32 acc", stroke="#c8a0e0", size=7.3)
  g.arrow(145, 34, 145, 52, "#c8a0e0")

  p1 = f"""
<h1>GPUs &amp; accelerators</h1>
<p class="subtitle">Map ranges onto SIMT grids and warps, stage tiles in shared memory, and target tensor cores and flash attention.</p>
{_hero('''%buf = extern [2 2] slot=0 dtype=f32 device=GPU
%g = range 2 slot=0 axis=GLOBAL
%l = range 2 slot=1 axis=LOCAL
%kernel = end (store (index %buf %g %l) 6.0) %g %l
%0 = assert (after %buf (call %kernel device=GPU)) [[6.0 6.0] [6.0 6.0]]''', "SIMT EXECUTION & STAGING", g.render())}
<p>A GPU runs thousands of threads in 32-lane <strong>warps</strong>. Bind <code>threadIdx.x</code> to the stride-1 axis so a warp&rsquo;s 32 loads coalesce into four 32-byte sectors (instead of 32). Blocks cannot synchronize with each other: cross-block reduction requires a second kernel launch.</p>

<h2>NVRTC &amp; CUDA Driver API runtime (from scratch via ctypes)</h2>
<table>
  <thead><tr><th style="width:105pt">Component</th><th>Required calls &amp; critical details</th></tr></thead>
  <tbody>
    <tr><td>Context</td><td><code>cuInit(0)</code> &rarr; <code>cuDeviceGet</code> &rarr; <strong><code>cuDevicePrimaryCtxRetain</code></strong> + <code>cuCtxSetCurrent</code> (shares ctx with tools/PyTorch).</td></tr>
    <tr><td>64-bit memory</td><td>Always bind <strong><code>_v2</code></strong> symbols: <code>cuMemAlloc_v2</code>, <code>cuMemcpyHtoD_v2</code>, <code>cuMemcpyDtoH_v2</code> (v1 truncates to 32-bit!).</td></tr>
    <tr><td>NVRTC compile</td><td>Query compute cap (<code>major</code>, <code>minor</code>) &rarr; <code>--gpu-architecture=compute_XY</code>, <code>-default-device</code>. (Fast math is off by default; <strong>never</strong> pass <code>--use_fast_math=false</code>!)</td></tr>
    <tr><td>Sync &amp; launch</td><td><code>cuLaunchKernel</code> is async; implement <code>uc.sync()</code> via <code>cuCtxSynchronize</code>. <strong>AMD HIP:</strong> identical renderer, swap NVRTC/Driver for <code>hiprtc</code> + <code>libamdhip64</code>.</td></tr>
  </tbody>
</table>

<h2>Online softmax (FlashAttention — <i>O</i>(<i>T&middot;d</i>) HBM)</h2>
<div class="cols2">
  <div>
    <pre style="margin:0;font-family:'JetBrainsMono NF',monospace;font-size:7.45pt;line-height:1.4;background:#f4f5f7;padding:5pt 7pt;">S  = Q @ Kj.T * (1 / sqrt(d))   # in regs
m' = max(m, rowmax(S))
P  = exp(S - m')
l  = l * exp(m - m') + rowsum(P)
O  = O * exp(m - m') + P @ Vj;  m = m'
# after last Kj,Vj tile:  O = O / l</pre>
  </div>
  <div>
    <p class="tight"><strong>Why it&rsquo;s exact:</strong> shifting by any constant leaves softmax invariant; rescaling by <code>exp(m - m&prime;)</code> updates prior blocks identically.</p>
    <p class="tight"><strong>Causal:</strong> skip K/V tiles above diagonal (~2&times; fewer FLOPs). <strong>GQA:</strong> index K/V head <code>q_h // (H / H_kv)</code>.</p>
    <p class="tight"><strong>In-block softmax:</strong> keep row in regs/smem &rarr; 1 kernel, 1 HBM read.</p>
  </div>
</div>

<div class="panel">
  <h3>Verification &amp; GPU profiling</h3>
  <pre>UC_DEVICE=CUDA pytest tests/week06 tests/week08 tests/week09    # correctness (incl. odd sizes &amp; big grids)
pytest tests/week08 tests/week09 -m perf -s                     # v1 targets: 60/50/40/25% (W8), 20/15/20% (W9)</pre>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 8 adds GPU device placement, GLOBAL/LOCAL grid axes, warp shuffles, half precision, and tensor cores.</p>
<div class="defs">
  <div class="dk">Grid limits</div><div><code>gridDim.y</code>, <code>gridDim.z &le; 65535</code>; map large axes to <code>blockIdx.x</code> (up to 2<sup>31</sup>&minus;1) or grid-stride loop.</div>
  <div class="dk">Half precision</div><div><code>f16</code> (5-bit exp, max 65504) &amp; <code>bf16</code> (8-bit exp, 7-bit mantissa). <strong>Always accumulate matmuls in <code>f32</code>.</strong></div>
  <div class="dk">Warp reduce</div><div>5 steps of <code>__shfl_xor_sync(0xffffffff, v, off)</code> for <code>off = 16, 8, 4, 2, 1</code>; guard tail lanes with identity!</div>
  <div class="dk">Implicit GEMM</div><div>Conv2D <code>(N,C,H,W)*(K,C,R,S)</code> is GEMM <code>M=N&middot;P&middot;Q</code>, <code>N=K</code>, <code>K=C&middot;R&middot;S</code> via Week 5 views &rarr; hits <code>wmma</code> directly.</div>
</div>

<table>
  <thead>
    <tr><th style="width:66pt">Op / Attr</th><th>Meaning and arguments</th><th style="width:58pt">Hardware</th><th style="width:120pt">Rules &amp; lowering</th><th class="num" style="width:32pt">Cost</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("range")} <code>GLOBAL</code></td><td><code>axis=GLOBAL</code> binds range to <code>blockIdx.x/y/z</code>.</td><td>Grid / SM</td><td>No cross-block sync; guard if <code>N % block != 0</code>.</td><td class="num">0</td></tr>
    <tr><td>{op("range")} <code>LOCAL</code></td><td><code>axis=LOCAL</code> binds range to <code>threadIdx.x/y/z</code>.</td><td>Threadblock</td><td>Bind stride-1 axis to <code>threadIdx.x</code> for coalescing.</td><td class="num">0</td></tr>
    <tr><td>{op("barrier")}</td><td>Emits <code>__syncthreads()</code> across all threads in a block.</td><td>Block</td><td>Must be uniform (all threads in block reach it).</td><td class="num">1</td></tr>
    <tr class="sep"><td>{op("mma.sync")}</td><td>Warp-level tensor core MMA <code>m16n8k16</code> (<code>f16</code>/<code>bf16</code> &rarr; <code>f32</code>).</td><td>Tensor Core</td><td>2048 MACs/instr; read exact fragment map from PTX ISA.</td><td class="num">4096</td></tr>
    <tr><td>{op("ldmatrix")}</td><td>Warp-cooperative <code>SHARED &rarr; REG</code> 8&times;8 sub-tile load.</td><td>Warp / smem</td><td>Matches <code>mma.sync</code> fragment layout without scalar unpack.</td><td class="num">64</td></tr>
    <tr><td>{op("cp.async")}</td><td>Async 16-byte <code>GLOBAL &rarr; SHARED</code> copy bypassing registers.</td><td>Copy engine</td><td>Stretch: 2&ndash;4 stage K-loop pipeline + <code>wait_group</code>.</td><td class="num">16B</td></tr>
    <tr class="subrule"><td>{op("cast")} <code>bf16</code></td><td><code>__float2bfloat16_rn</code> (or inline PTX <code>cvt.rn.bf16.f32</code>).</td><td>GPU ALU</td><td>Round-to-nearest-even (test halfway ties, subnormals, NaN).</td><td class="num"><i>N</i></td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Chunk-level XOR swizzle (bank conflicts)</h3>
      <pre>// 32 banks x 4B; 16B chunk = 8 bf16 elements
// BAD:  col ^ (row % 8)        // breaks 16B alignment!
// GOOD: col ^ ((row % 8) &lt;&lt; 3) // swizzles 16B chunks ✓</pre>
      <p class="small tight">XORing low element bits scrambles elements inside a 16-byte vector and breaks <code>cp.async</code>/<code>ldmatrix</code>. Always swizzle at 16-byte chunk granularity (or pad rows by 8 halves).</p>
    </div>
    <div>
      <h3>Dynamic shared memory &gt; 48 KB</h3>
      <pre>extern __shared__ unsigned char smem[];
cuFuncSetAttribute(fn,
  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
  smem_bytes); // 2-stage 128x64 = 64 KB</pre>
      <p class="small tight">Static <code>__shared__</code> caps at 48 KB. Also pass <code>-I&lt;cuda&gt;/include</code> to NVRTC if using <code>&lt;cuda_bf16.h&gt;</code>.</p>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 9
def week09():
  g = DarkSVG(290, 92)
  g.box(4, 10, 62, 22, "X (Repl)", stroke="#a0a6b8", size=8.0)
  g.box(80, 10, 66, 22, "W1 (Col)", stroke="#5b9bff", size=8.0)
  g.box(160, 10, 66, 22, "W2 (Row)", stroke="#61d6d6", size=8.0)
  g.box(238, 10, 48, 22, "Partial+", stroke="#ff6666", size=7.8)
  g.arrow(66, 21, 80, 21, "#a0a6b8")
  g.arrow(146, 21, 160, 21, "#5b9bff")
  g.arrow(226, 21, 238, 21, "#61d6d6")
  g.box(14, 56, 232, 26, "REDISTRIBUTE (Partial+ → Repl) = AllReduce", stroke="#ff6666", size=7.5)
  g.path([(262, 32), (262, 69), (246, 69)], "#ff6666")

  p1 = f"""
<h1>Multiple GPUs &amp; sharding</h1>
<p class="subtitle">First-class horizontal placement partitions tensors across devices; collectives are explicit placement transitions.</p>
{_hero('''# Megatron tensor-parallel MLP across 4 devices
%X  = shard %x   devices=D axis=None    # Replicated
%W1 = shard %w1  devices=D axis=1       # Column-sharded
%W2 = shard %w2  devices=D axis=0       # Row-sharded
%H  = relu (matmul %X %W1)              # Sharded(1), 0 comm
%Y  = redistribute (matmul %H %W2) to=Replicated  # 1 AllReduce''', "PLACEMENT TRANSITION", g.render())}
<p>Every Stage-1 tensor carries a first-class <code>Placement(devices, shard_axis, partial_op)</code>: either <code>Replicated</code> (<code>axis=None</code>), <code>Sharded(d)</code> (evenly split along axis <i>d</i>), or <code>Partial(op)</code> (unreduced per-device partials). Every collective is a single <code>REDISTRIBUTE</code> pass.</p>

<h2>Placement propagation rules (<code>multi.py</code>)</h2>
<table>
  <thead><tr><th style="width:128pt">Operation</th><th style="width:146pt">Result placement</th><th>Communication inserted</th></tr></thead>
  <tbody>
    <tr><td>Elementwise (same axis)</td><td><code>Sharded(a)</code></td><td>None (per-shard kernel).</td></tr>
    <tr><td>Elementwise (mismatch)</td><td>Target <code>Placement</code></td><td><code>REDISTRIBUTE</code> one input (<code>AllGather</code>+slice, or local shrink if replicated).</td></tr>
    <tr><td><code>reduce</code> on non-sharded axis</td><td><code>Sharded(a)</code> (adjusted)</td><td>None (local reduction per shard).</td></tr>
    <tr><td><code>reduce</code> on sharded axis <i>a</i></td><td><code>Partial(op)</code> &rarr; <code>Replicated</code></td><td>Per-shard partial reduce + <strong><code>AllReduce</code></strong>.</td></tr>
    <tr><td><code>matmul</code> contracting sharded <i>K</i></td><td><code>Partial(add)</code> &rarr; <code>Replicated</code></td><td>Per-shard GEMM + <strong><code>AllReduce</code></strong> (Megatron row-parallel).</td></tr>
    <tr><td><code>permute</code> / <code>reshape</code></td><td>Mapped axis (if divisible)</td><td>None if sharded axis maps cleanly; else <code>AllGather</code> first.</td></tr>
  </tbody>
</table>

<h2>Ring all-reduce &amp; communication cost</h2>
<div class="cols2">
  <div>
    <p class="tight"><strong>Two phases over <i>N</i> devices (data size <i>D</i>):</strong></p>
    <p class="tight">1. <strong>Reduce-Scatter</strong> (<i>N</i>&minus;1 steps): each device ends with 1 fully reduced chunk of size <i>D/N</i>.<br>
    2. <strong>All-Gather</strong> (<i>N</i>&minus;1 steps): circulates reduced chunks.</p>
    <p class="tight">Bytes sent per device: <strong><code>2(N&minus;1)/N &middot; D &rarr; 2D</code></strong> (bandwidth-optimal, independent of <i>N</i>).</p>
  </div>
  <div>
    <p class="tight"><strong>&alpha;&ndash;&beta; latency-bandwidth model:</strong> <code>T = &alpha;&middot;steps + &beta;&middot;bytes</code>. Rings win for large <i>D</i>; trees (<i>O</i>(log <i>N</i>) steps) win for tiny messages.</p>
    <p class="tight"><strong>Links (unidirectional):</strong> NVLink 4 ~450 GB/s (~900 bidir) vs PCIe Gen5 ~64 GB/s (~128 bidir).</p>
    <p class="tight">In <code>uc</code>, collectives are pure graph ops (<code>copy</code> + <code>add</code>)—no NCCL.</p>
  </div>
</div>

<div class="panel">
  <h3>Testing without a multi-GPU cluster</h3>
  <pre>pytest tests/week10                                # runs on CPU:0..3 (zero GPU required)
UC_VIRTUAL_GPUS=4 UC_MULTI=CUDA pytest tests/week10  # 4 isolated streams/allocs on 1 GPU</pre>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 9 adds multi-device placement, collectives as graph ops, and parallel training strategies.</p>
<div class="defs">
  <div class="dk">Uneven shards</div><div><code>shape[axis] % len(devices) != 0</code> raises an error in v1 (production compilers pad).</div>
  <div class="dk">Transport</div><div>Use <code>cuMemcpyPeerAsync</code> when P2P is available, or stage through pinned host memory; run on separate streams to overlap with backward compute.</div>
  <div class="dk">Leaf sharding</div><div><code>t.shard(devs, axis)</code> on a <code>requires_grad=True</code> leaf returns a new trainable leaf; <code>.numpy()</code> gathers.</div>
  <div class="dk">Structural test</div><div>Verify <code>stats.kernels &ge; len(devs)</code> on sharded ops so a no-op <code>shard()</code> stub cannot pass.</div>
</div>

<table>
  <thead>
    <tr><th style="width:72pt">Op / Strategy</th><th>Semantics</th><th style="width:94pt">Placement transition</th><th style="width:98pt">Comm volume / dev</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("device")} / {op("shard")}</td><td>Partition <i>x</i> across <code>DEVICE</code> mesh along <code>axis</code> (or replicate if <code>None</code>).</td><td><code>Single &rarr; Sharded|Repl</code></td><td>Scatter <code>D/N</code> or Bcast <code>D</code></td></tr>
    <tr><td>{op("allreduce")}</td><td>Sum (or max/min) across all ranks; every rank receives full result.</td><td><code>Partial(op) &rarr; Replicated</code></td><td><code>2(N&minus;1)/N &middot; D</code> (ring)</td></tr>
    <tr><td>{op("reduce_scatter")}</td><td>Reduce across ranks and keep 1/<i>N</i> slice per rank.</td><td><code>Partial(op) &rarr; Sharded</code></td><td><code>(N&minus;1)/N &middot; D</code></td></tr>
    <tr><td>{op("allgather")}</td><td>Concatenate per-rank shards so every rank holds full tensor.</td><td><code>Sharded &rarr; Replicated</code></td><td><code>(N&minus;1)/N &middot; D</code></td></tr>
    <tr><td>{op("copy")}</td><td>Explicit cross-device transfer (P2P DMA or host-staged).</td><td><code>dev_i &rarr; dev_j</code></td><td><code>D</code> bytes on link</td></tr>
    <tr class="sep"><td><strong>Data Parallel</strong></td><td>Replicate weights, shard batch <code>axis=0</code>, all-reduce grads.</td><td><code>X:S(0), W:R &rarr; dW:R</code></td><td><code>2&middot;|W|</code> per step</td></tr>
    <tr><td><strong>Tensor Parallel</strong></td><td>Megatron: <code>W1</code> col-split <code>S(1)</code>, <code>W2</code> row-split <code>S(0)</code>.</td><td><code>H:S(1), Y:P+ &rarr; R</code></td><td>1 AllReduce / MLP fwd</td></tr>
    <tr><td><strong>ZeRO / FSDP</strong></td><td>Shard optimizer state (Z1), grads (Z2), and weights (Z3).</td><td>AllGather <code>W</code>, RS <code>dW</code></td><td><code>3&middot;|W|</code> (Z3), <i>N</i>&times; less RAM</td></tr>
    <tr><td><strong>Ring Attention</strong></td><td>Shard sequence axis; pass K/V blocks around ring with online softmax.</td><td><code>Q,K,V: S(seq)</code></td><td>Overlapped with FA FLOPs</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Pre-lowering autodiff (<i>N</i>&times; grad trap)</h3>
      <pre># WRONG: differentiate AFTER lowering to N devices
#   seeding all N loss copies with 1.0 -> N*grad!
#   seeding only dev 0 -> replicas diverge!
# RIGHT: autodiff on logical Stage-1 Placement ✓</pre>
      <p class="small tight">Run Stage-1 autodiff on logical sharded tensors so a replicated scalar loss has one logical cotangent <code>1.0</code>, then lower collectives.</p>
    </div>
    <div>
      <h3>Why MIG slices mislead benchmarks</h3>
      <p class="small tight">Virtual GPUs on one GPU share one HBM bus (good for correctness, not NVLink bandwidth). MIG instances disable P2P entirely and force host staging. Measure true multi-GPU scaling on an NVLink-connected node.</p>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 10
def week10():
  g = DarkSVG(290, 92)
  g.box(4, 14, 62, 24, "UOp  e", stroke="#adc3e8", size=8.5)
  g.box(88, 14, 64, 24, "UOp  e'", stroke="#d8f9e4", size=8.5)
  g.arrow(66, 26, 88, 26, "#ffffc0", label="rule")
  g.box(176, 10, 110, 32, "SMT: ∃x. e(x) ≠ e'(x)", stroke="#ff6666", size=7.6)
  g.arrow(152, 26, 176, 26, "#ff6666")
  g.box(16, 58, 116, 24, "UNSAT → PROVED SOUND", stroke="#b5cea8", size=7.5)
  g.box(156, 58, 128, 24, "SAT → COUNTEREXAMPLE x", stroke="#ff6666", size=7.5)
  g.arrow(212, 42, 90, 58, "#b5cea8")
  g.arrow(248, 42, 224, 58, "#ff6666")

  p1 = f"""
<h1>Formal verification</h1>
<p class="subtitle">Prove that every rewrite, interval bound, buffer reuse, and loop schedule preserves exact program meaning.</p>
{_hero('''# Translation validation of Rule 5 in Z3 (32-bit bitvectors)
x, y = BitVec("x", 32), BitVec("y", 32)
pre  = And(0 <= x, x <= 100, 0 <= y, y <= 3)
lhs  = (x * 4 + y) / 4      # signed C truncating div
rhs  = x + y / 4
solve(pre, lhs != rhs)      # UNSAT => rule is sound!''', "TRANSLATION VALIDATION", g.render(), code_title="Z3 / SMT")}
<p>A compiler transformation <i>P &rarr; P&prime;</i> is <strong>sound</strong> iff for every valid input <i>x</i> satisfying preconditions (parameter bounds, no UB), <code>&LeftDoubleBracket;P&RightDoubleBracket;(x) = &LeftDoubleBracket;P&prime;&RightDoubleBracket;(x)</code> bit-for-bit (or within stated float tolerance). Ask the solver for a <strong>counterexample</strong> <code>&exist;x: pre(x) &and; lhs(x) &ne; rhs(x)</code>: <code>UNSAT</code> proves soundness; <code>SAT</code> hands you the exact failing input.</p>

<h2>SMT encodings for exact UIR semantics</h2>
<table>
  <thead><tr><th style="width:94pt">UIR domain</th><th style="width:110pt">SMT theory</th><th>Exact encoding pitfalls</th></tr></thead>
  <tbody>
    <tr><td><code>i32</code> arithmetic</td><td><code>QF_BV</code> (<code>BitVec(32)</code>)</td><td><code>add</code>/<code>mul</code> wrap mod 2<sup>32</sup> automatically; use <code>SDiv</code>/<code>SRem</code> (truncating, NOT <code>SMod</code>!).</td></tr>
    <tr><td><code>i32</code> overflow check</td><td><code>BitVec(64)</code> sign-ext</td><td>Exact result <code>e64</code> stays in <code>[-2<sup>31</sup>, 2<sup>31</sup>&minus;1]</code> iff no wrap occurs.</td></tr>
    <tr><td><code>f32</code> arithmetic</td><td><code>QF_FP</code> (<code>Float32</code>)</td><td>Round-nearest-even (<code>RNE</code>); check <code>NaN</code>, <code>&plusmn;0.0</code>, <code>&plusmn;inf</code>, subnormals explicitly!</td></tr>
    <tr><td>Interval soundness</td><td><code>&forall;x &isin; [lo, hi]</code></td><td>Verify <code>vmin(e) &le; eval(e, x) &le; vmax(e)</code> for every op and widened overflow case.</td></tr>
  </tbody>
</table>

<h2>Layered verification strategy (fast &rarr; complete)</h2>
<div class="cols2">
  <div>
    <p class="tight"><strong>1. Phase verifiers (every run, O(|V|)):</strong> check legal ops, shapes, placements, disjoint buffer lifetimes, closed ranges, and proved <code>[0, N&minus;1]</code> bounds.</p>
    <p class="tight"><strong>2. Property fuzzing (Hypothesis, ms):</strong> random trees/movement chains/schedules vs. oracle &amp; NumPy.</p>
  </div>
  <div>
    <p class="tight"><strong>3. Bounded SMT / translation validation (s):</strong> prove every rewrite rule in <code>symbolic.py</code> and index transform in <code>rangeify.py</code> sound over all 2<sup>32</sup> values.</p>
    <p class="tight"><strong>4. Differential backend check:</strong> <code>interp == C == CUDA</code> and <code>UC_OPT=0 == UC_OPT_FUZZ</code>.</p>
  </div>
</div>

<div class="panel">
  <h3>Verification rule of thumb</h3>
  <p class="tight">Never trust a &ldquo;helpful&rdquo; algebraic simplification until an SMT solver returns <code>UNSAT</code> or a fuzzer fails to break it across corner cases (<code>0</code>, <code>-1</code>, <code>INT32_MIN</code>, <code>INT32_MAX</code>, <code>-0.0</code>, <code>NaN</code>, <code>&plusmn;inf</code>). Every rule in <code>symbolic.py</code> must carry a one-line soundness proof.</p>
</div>
"""

  p2 = f"""
<h1>The verification reference</h1>
<p class="subtitle">Proof obligations at every IR boundary and the classic unsound-rule counterexamples every compiler hits.</p>
<div class="defs">
  <div class="dk">Stage 1 check</div><div>Valid non-negative shapes, strict dtype match, no <code>Partial</code> reaching non-linear ops, unique trainable leaf buffers.</div>
  <div class="dk">Stage 2 check</div><div>Disjoint liveness <code>[birth, death]</code> for any two <code>BufferAlloc</code>s sharing a memory pool slot; explicit CoW on <code>assign</code>.</div>
  <div class="dk">Stage 3 check</div><div>Every <code>LOAD</code>/<code>STORE</code> proven in <code>[0, N&minus;1]</code> under enclosing guard; <code>BARRIER</code> separates <code>LOCAL</code> write/read.</div>
  <div class="dk">Schedule eq.</div><div>Loop <code>split</code>/<code>reorder</code>/<code>tile</code> is sound iff all RAW/WAW/WAR dependence vectors remain lexicographically positive.</div>
</div>

<table>
  <thead>
    <tr><th style="width:118pt">Tempting rewrite</th><th style="width:42pt">Valid?</th><th style="width:118pt">Exact counterexample</th><th>Required fix / side condition</th></tr>
  </thead>
  <tbody>
    <tr><td><code>cmpeq x x &rarr; true</code></td><td><code>i32</code> only</td><td><code>f32</code>: <code>x = NaN</code></td><td>Restrict to <code>i32</code>/<code>bool</code> (<code>NaN == NaN</code> is <code>false</code>).</td></tr>
    <tr><td><code>x + 0.0 &rarr; x</code></td><td><strong>No</strong> (<code>f32</code>)</td><td><code>x = -0.0</code> (&rarr; <code>+0.0</code>)</td><td>Only <code>x + (-0.0) &rarr; x</code> is bit-exact for <code>f32</code>.</td></tr>
    <tr><td><code>x * 0.0 &rarr; 0.0</code></td><td><strong>No</strong> (<code>f32</code>)</td><td><code>x = inf</code> or <code>NaN</code></td><td>Only valid for <code>i32</code> (<code>inf * 0 = NaN</code>).</td></tr>
    <tr><td><code>(a + b) + c &rarr; a + (b + c)</code></td><td><code>i32</code> only</td><td><code>f32</code>: <code>(1e20 - 1e20) + 1</code></td><td>Associative mod 2<sup>32</sup> for <code>i32</code>; never reassociate <code>f32</code>.</td></tr>
    <tr class="sep"><td><code>cmplt x (add x 1) &rarr; true</code></td><td><strong>No</strong> (<code>i32</code>)</td><td><code>x = 2147483647</code></td><td>Require <code>vmax(x) &lt; INT32_MAX</code>.</td></tr>
    <tr><td><code>(x * c) / c &rarr; x</code></td><td><strong>No</strong> (<code>i32</code>)</td><td><code>x = 2<sup>30</sup>, c = 4</code></td><td>Require <code>x * c</code> provably does not overflow <code>i32</code>.</td></tr>
    <tr><td><code>(4x + 3) / 4 &rarr; x</code></td><td><strong>No</strong> (<code>i32</code>)</td><td><code>x = -1</code> (<code>-1/4 = 0 &ne; -1</code>)</td><td>Require <code>vmin(4x+3) &ge; 0</code> and <code>vmin(3) &ge; 0</code>.</td></tr>
    <tr><td><code>div [a, b] c &rarr; [a//c, b//c]</code></td><td><strong>No</strong></td><td><code>a = -7, c = 2</code> (<code>-4 &ne; -3</code>)</td><td>Use truncating <code>c_div</code>, never Python floor <code>//</code>!</td></tr>
    <tr class="subrule"><td>Gated <code>load</code> for <code>pad</code></td><td><strong>No</strong></td><td><code>pad(add(x, 1))</code> (&rarr; <code>1</code>)</td><td>Wrap <code>pad</code> node itself in <code>where(valid, inner, 0)</code>.</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Why interval endpoints must widen, not wrap</h3>
      <pre>[2^31 - 2, 2^31 - 1] + 1
  wrapped: [2^31 - 1, -2^31]  # inverted / UNSOUND!
  widened: [-2^31, 2^31 - 1]  # sound (full I) ✓</pre>
      <p class="small tight">Always compute interval arithmetic in unbounded Python <code>int</code>s first; if either endpoint leaves <code>[-2<sup>31</sup>, 2<sup>31</sup>&minus;1]</code>, widen immediately to <i>I</i>.</p>
    </div>
    <div>
      <h3>Verifying <code>opt.py</code> transforms</h3>
      <p class="small tight">For any schedule action <i>A</i>: (1) check legality statically (divisibility/guards, no parallelized reduce, valid <code>BARRIER</code>); (2) run <code>verify_stage3</code>; (3) assert output matches <code>UC_OPT=0</code> across odd prime shapes &amp; random seeds.</p>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 11
def week11():
  g = DarkSVG(290, 92)
  g.box(4, 10, 62, 24, "LLM / Beam", stroke="#c8a0e0", size=8.0, sub="propose opts")
  g.box(84, 10, 66, 24, "Verify gate", stroke="#b5cea8", size=8.0, sub="SMT + fuzz")
  g.box(168, 10, 66, 24, "Benchmark", stroke="#ffffc0", size=8.0, sub="real HW sync")
  g.box(248, 10, 38, 24, "Keep", stroke="#4ec9b0", size=8.0, sub="best")
  g.arrow(66, 22, 84, 22, "#c8a0e0")
  g.arrow(150, 22, 168, 22, "#b5cea8")
  g.arrow(234, 22, 248, 22, "#ffffc0")
  g.path([(267, 34), (267, 50), (35, 50), (35, 34)], "#8a9099", dash="3 2")
  g.text(151, 47, "feedback: latency, GFLOP/s, GB/s, stall reasons", "#939ca6", size=7.1)
  g.box(4, 62, 282, 22, "@jit: call 1 traces → call 2..N replays (0 compiles)", stroke="#00b7c8", size=7.4)

  p1 = f"""
<h1>LLM-based optimization &amp; SOTA</h1>
<p class="subtitle">Combine LLM schedule/kernel proposals with formal verification, hardware benchmarking, and @jit replay.</p>
{_hero('''@jit
def decode_step(tok, start_pos):   # start_pos = VAR [0, max_seq)
  return model(tok, start_pos=start_pos).realize()

# Call 1: trace -> bufferize -> verify -> compile -> record list
# Call 2..N: swap input buffers + start_pos, replay (0 compiles!)''', "PROPOSE → VERIFY → BENCHMARK", g.render(), code_title="PYTHON + JIT")}
<p>An LLM is a strong <strong>schedule &amp; kernel proposer</strong> and a terrible verifier. Never accept an LLM-generated rewrite or kernel directly: gate every proposal through your Stage 1&ndash;3 verifiers, differential/SMT equivalence checks, and real synchronized hardware timing.</p>

<h2>LLM-in-the-loop optimization architecture</h2>
<table>
  <thead><tr><th style="width:94pt">Stage</th><th>Contract &amp; guardrails</th></tr></thead>
  <tbody>
    <tr><td>1. Structured prompt</td><td>Feed kernel AST (alpha-normalized), tensor shapes, roofline regime (<code>AI</code> vs ridge), and profiler stalls (<code>ncu</code> long scoreboard / MIO throttle / bank conflicts).</td></tr>
    <tr><td>2. Constrained action</td><td>Prefer emitting legal Stage-3 schedule actions (<code>split</code>, <code>reorder</code>, <code>upcast</code>, <code>bind</code>, <code>stage</code>, <code>swizzle</code>, <code>tc</code>) over raw C/CUDA text so legality checks run before codegen.</td></tr>
    <tr><td>3. Correctness gate</td><td>Reject immediately if <code>verify_stage3</code> fails, SMT finds a counterexample, or output drifts from <code>UC_OPT=0</code> on corner/prime shapes.</td></tr>
    <tr><td>4. Hardware eval</td><td>Time median of warm runs with explicit <code>uc.sync()</code>; cache winning schedule keyed by alpha-normalized kernel AST.</td></tr>
  </tbody>
</table>

<h2>SOTA inference (Llama / Qwen2) &amp; training (GPT-2 124M)</h2>
<div class="cols2">
  <div>
    <p class="tight"><strong>Decoder architecture:</strong> Pre-norm <code>RMSNorm</code>, HF <code>rotate_half</code> RoPE on Q/K, <code>GQA</code> (<code>H_kv &lt; H</code>), <code>SwiGLU</code> (<code>silu(xW_g)&middot;(xW_u)W_d</code>), fixed-size KV cache (kept out of <code>get_state_dict</code>).</p>
    <p class="tight"><strong>Batch-1 decode is bandwidth-bound</strong> (<code>AI &approx; 1</code>): <code>tok/s &le; BW / weight_bytes</code>. Without <code>@jit</code>, 400+ launches/token alone exceed the 1 ms budget.</p>
  </div>
  <div>
    <p class="tight"><strong>Training GPT-2 124M:</strong> tied <code>wte</code>/<code>lm_head</code>, weight decay on 2D+ matrices only (never norms/biases), global grad-norm clip, AdamW with <code>f32</code> master weights.</p>
    <p class="tight"><strong>MFU:</strong> <code>tok/s &middot; (6N + 12&middot;L&middot;T&middot;d) / peak_flops</code> (<i>N</i> excludes position embeddings <code>wpe</code>).</p>
  </div>
</div>

<div class="panel">
  <h3>Benchmarks &amp; verification</h3>
  <pre>pytest tests/week11                           # tiny Llama/Qwen + KV cache + 20-step GPT-2 match + @jit
python benchmarks/generate.py                 # v1: &ge;25% BW bound (H100 stretch: 50%)
TOTAL_TOKENS=5e7 python benchmarks/train_gpt2.py   # match train_gpt2_torch.py val loss within 1%</pre>
</div>
"""

  p2 = f"""
<h1>The optimization &amp; SOTA reference</h1>
<p class="subtitle">Schedule search grammar, @jit capture/replay requirements, and roofline diagnostics for LLM optimization.</p>
<div class="defs">
  <div class="dk">Symbolic VAR</div><div>Pass <code>start_pos</code> as a runtime <code>VAR [0, max_seq)</code> so KV-cache masks &amp; writes never recompile per token.</div>
  <div class="dk">Key fusions</div><div>Decode: fuse <code>RMSNorm+GEMV</code>, <code>RoPE</code> epilogue, FlashDecoding (split-K over long KV cache). Train: chunked fused cross-entropy (avoids 3.3 GB <code>f32</code> logits).</div>
  <div class="dk">Profiler signals</div><div><code>Long scoreboard</code> &rarr; HBM latency (prefetch/occupancy/wider loads). <code>MIO throttle</code> &rarr; smem pressure (bigger reg tile). <code>Barrier</code> &rarr; warp imbalance.</div>
  <div class="dk">Quantization</div><div>Stretch: weight-only <code>int8</code> / <code>int4</code> with per-row scale fused into GEMV dequantization (&rarr; ~2&ndash;4&times; decode tok/s).</div>
</div>

<table>
  <thead>
    <tr><th style="width:70pt">Primitive</th><th>Role in search / LLM optimization &amp; @jit</th><th style="width:105pt">Diagnostic / Metric</th><th style="width:92pt">Gate</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("jit")}</td><td>Captures <code>[(kernel, bufs, dims)]</code> on warmup; swaps input ptrs + runtime <code>VAR</code>s on replay.</td><td><code>stats.compiles == 0</code> after warmup</td><td>Exact shape/dtype + fixed graph key</td></tr>
    <tr><td>{op("var")}</td><td>Runtime symbolic integer <code>[lo, hi]</code> bound as a scalar kernel argument at launch.</td><td><code>start_pos &isin; [0, max_seq)</code></td><td>Week 1 interval bounds proof</td></tr>
    <tr class="sep"><td>{op("split")} / {op("reorder")}</td><td>Tile spatial &amp; reduction loops (<code>B_M, B_N, B_K</code>) to fit L1/smem working set.</td><td>L1/L2 hit rate, reuse factor</td><td><code>UC_OPT_FUZZ</code> equivalence</td></tr>
    <tr><td>{op("upcast")} / {op("unroll")}</td><td>Vector width (<code>float4</code>/<code>float8</code>) &amp; register-tile accumulators (<code>4&times;8</code>, <code>8&times;8</code>).</td><td>Register count vs occupancy</td><td>Contiguity proof; reg spill check</td></tr>
    <tr><td>{op("stage")} / {op("swizzle")}</td><td>Promote tile <code>GLOBAL &rarr; SHARED</code> + 16B chunk XOR swizzle (<code>col ^ ((row%8)&lt;&lt;3)</code>).</td><td>Shared-mem bank conflicts = 0</td><td><code>smem &le; limit</code> + <code>BARRIER</code></td></tr>
    <tr><td>{op("wmma")} / {op("cp.async")}</td><td>Tensor-core contraction + multi-stage async K-loop prefetching.</td><td>Achieved TFLOP/s vs peak</td><td><code>f32</code> acc; bit-exact <code>bf16</code></td></tr>
    <tr class="subrule"><td>{op("verify")} / {op("bench")}</td><td>Mandatory two-step filter for every LLM or beam-search candidate.</td><td>Median &mu;s (<code>uc.sync()</code>)</td><td>0 errors + faster than baseline</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3><code>@jit</code> + <code>grad_accum</code> graph mismatch trap</h3>
      <pre># BAD: opt.zero_grad() sets p.grad = None
#   micro-step 0:    p.grad = g          (graph A)
#   micro-step 1..A: p.grad = p.grad + g (graph B!)
# GOOD: pre-zero p.grad = Tensor.zeros(...) ✓</pre>
      <p class="small tight">A shape/dtype-keyed <code>@jit</code> silently breaks when step 0 and step 1 build different graphs! Pre-allocate zeroed grad buffers and realize <code>p.grad</code> inside <code>micro_step</code>.</p>
    </div>
    <div>
      <h3>KV cache: fixed buffer vs <code>cat()</code></h3>
      <pre># BAD:  K = Tensor.cat(K, k_new, dim=2) # new shape!
# GOOD: K[:, :, pos:pos+1] = k_new      # fixed ✓</pre>
      <p class="small tight">Growing KV cache with <code>cat()</code> defeats <code>@jit</code> (recompiles every token). Pre-allocate <code>(B, H_kv, max_seq, D)</code> and mask keys <code>&gt; start_pos</code> (and never pass <code>is_causal=True</code> when <code>T_q=1, T_kv&gt;1</code>).</p>
    </div>
  </div>
</div>
"""
  return p1, p2
