"""Weeks 2–6 reference sheet specifications (10-411 style, zero fluff)."""
from template import DarkSVG, hl_uir, op_pill as op

def _hero(uir_code: str, svg_title: str, svg_html: str, code_title: str = "UIR") -> str:
  return f"""
<div class="hero">
  <div><div class="hero-label">{code_title}</div><pre>{hl_uir(uir_code)}</pre></div>
  <div><div class="hero-label">{svg_title}</div><div class="hero-svg">{svg_html}</div></div>
</div>"""

# ===================================================================== WEEK 2
def week02():
  g = DarkSVG(290, 92)
  g.box(4, 14, 56, 22, "extern", stroke="#adc3e8")
  g.box(80, 14, 54, 22, "store", stroke="#87ceeb")
  g.box(156, 14, 54, 22, "after", stroke="#c8b29b")
  g.box(232, 14, 52, 22, "load", stroke="#ffc0c0")
  g.box(94, 60, 26, 20, "7", stroke="#b5cea8")
  g.box(232, 60, 52, 20, "assert", stroke="#cccccc")
  g.arrow(60, 25, 80, 25, "#adc3e8")
  g.arrow(107, 60, 107, 36, "#b5cea8")
  g.arrow(134, 25, 156, 25, "#87ceeb")
  g.path([(32, 14), (32, 4), (183, 4), (183, 14)], "#adc3e8")
  g.arrow(210, 25, 232, 25, "#c8b29b")
  g.arrow(258, 36, 258, 60, "#ffc0c0")
  g.text(112, 87, "WAR: every load of v runs before store overwriting v", "#8f9aa4", size=7.2)

  p1 = f"""
<h1>Memory is ordered</h1>
<p class="subtitle">External buffers carry mutable state; explicit ordering turns a DAG into valid in-place execution.</p>
{_hero('''%buf = extern [] slot=0 dtype=i32
%write = store %buf 7
%ready = after %buf %write
%value = load %ready
%test = assert %value 7''', "THE SAME GRAPH", g.render())}
<p>Every buffer lives in an explicit address space (<code>GLOBAL</code> or <code>ALU</code>). A <code>store</code> writes memory without returning a value; <code>after</code> binds a buffer view to the completed writes that precede a subsequent <code>load</code>.</p>

<h2>Address spaces &amp; recursive properties</h2>
<table>
  <thead><tr><th style="width:92pt">Property</th><th style="width:108pt">Domain</th><th>Meaning</th></tr></thead>
  <tbody>
    <tr><td><code>addrspace</code></td><td><code>ALU</code>, <code>GLOBAL</code></td><td><code>ALU</code> holds pure SSA values; <code>GLOBAL</code> holds addressable buffer storage.</td></tr>
    <tr><td><code>storage_base</code></td><td><code>UOp</code></td><td>Root <code>extern</code> / <code>buffer</code> / <code>alloc</code> allocation backing any view or <code>after</code>.</td></tr>
    <tr><td><code>accesses</code></td><td><code>dict[UOp, tuple]</code></td><td>All <code>load</code>/<code>store</code> ops touching each <code>storage_base</code>; used to check ordering.</td></tr>
  </tbody>
</table>

<h2>Memory ordering &amp; conflict resolution</h2>
<div class="cols2">
  <div>
    <p class="tight">All versions of one <code>storage_base</code> share one physical allocation mutated in place:</p>
    <p class="tight"><strong>RAW:</strong> <code>load</code> reads after its preceding <code>store</code> (explicit via <code>after</code>).</p>
    <p class="tight"><strong>WAW:</strong> sequential <code>store</code>s to the same buffer must be totally ordered.</p>
    <p class="tight"><strong>WAR:</strong> every <code>load</code> of version <i>v</i> must execute <em>before</em> any <code>store</code> overwriting <i>v</i>.</p>
  </div>
  <div>
    <p class="tight"><strong>Schedule algorithm</strong></p>
    <p class="tight">1. Detect <strong>forks</strong> structurally first (live version with &ge;2 live <code>store</code> successors) &rarr; copy one branch.</p>
    <p class="tight">2. Add WAR edges <code>load(v) &rarr; store(v)</code>.</p>
    <p class="tight">3. Toposort; break any remaining cycle with a fresh <code>alloc</code> + copy.</p>
  </div>
</div>

<h2>Static validity &amp; bounds</h2>
<table>
  <thead><tr><th style="width:102pt">Check</th><th style="width:140pt">Condition</th><th>Outcome on failure</th></tr></thead>
  <tbody>
    <tr><td>Bounds safety</td><td>For every <code>load</code>/<code>store</code>: <code>0 &le; i &lt; N</code></td><td><code>REJECTED</code> before execution (no runtime bounds checks).</td></tr>
    <tr><td>Address space</td><td><code>load</code>/<code>store</code> target must be <code>GLOBAL</code></td><td><code>REJECTED</code> (cannot load/store an <code>ALU</code> scalar).</td></tr>
    <tr><td>Total order</td><td>Every conflicting pair ordered by <code>after</code></td><td><code>REJECTED</code> (unordered race on shared <code>storage_base</code>).</td></tr>
  </tbody>
</table>

<div class="panel">
  <h3>Execution &amp; verification</h3>
  <p class="tight">Linearize to an explicit instruction list; run on an in-place interpreter (aliasing all versions of one buffer to one array so WAR bugs surface immediately) or render loopless C functions.</p>
  <pre>UC_BACKEND=interp pytest tests/week02    # in-place aliased interpreter must match oracle.py</pre>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 2 adds persistent buffers, call-scoped allocations, slicing, loads, stores, and ordering barriers.</p>
<div class="defs">
  <div class="dk">Addrspace</div><div><code>GLOBAL</code> buffers cannot enter ALU ops directly; read them with {op("load")} and write them with {op("store")}.</div>
  <div class="dk">Bounds</div><div>Every {op("index")} / {op("shrink")} / {op("load")} / {op("store")} must prove <code>0 &le; idx &lt; dim</code> using Week 1 intervals.</div>
  <div class="dk">Loaded bounds</div><div>A loaded element has unknown runtime value: its bounds widen to <i>I</i> (full <code>i32</code>) or <code>[0, 1]</code> (<code>bool</code>).</div>
  <div class="dk">C rendering</div><div>Mark distinct <code>GLOBAL</code> pointer parameters <code>restrict</code>; distinct <code>storage_base</code>s never alias.</div>
</div>

<table>
  <thead>
    <tr><th style="width:54pt">Op</th><th>Meaning and arguments</th><th style="width:50pt">Addrspace</th><th style="width:58pt">Shape</th><th style="width:105pt">Bounds / Rules</th><th class="num" style="width:32pt">Cost</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("extern")}</td><td>External persistent buffer (alias <code>buffer</code>). Shape <i>s</i>, <code>slot=k</code>, <code>dtype=t</code>. Never inside a <code>call</code> body.</td><td><code>GLOBAL</code></td><td>decode <i>s</i></td><td>Unique <code>storage_base</code>; zero-init or literal init; <i>N</i> &gt; 0.</td><td class="num">0</td></tr>
    <tr><td>{op("alloc")}</td><td>Call-scoped temporary storage, e.g. <code>int a[N]</code>. Shape <i>s</i>, <code>dtype=t</code>.</td><td><code>GLOBAL</code></td><td>decode <i>s</i></td><td>Fresh <code>storage_base</code> freed on return.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("shrink")}</td><td>Sub-view of buffer/vector <i>b</i> at symbolic offset <i>o</i> with static integer shape <i>S</i>.</td><td>same as <i>b</i></td><td><i>S</i></td><td>Must prove <code>0 &le; o</code> and <code>o + S &le; S_b</code>. Shares <code>storage_base</code>.</td><td class="num">1</td></tr>
    <tr class="sep"><td>{op("load")}</td><td>Read element(s) from <code>GLOBAL</code> buffer or indexed element <i>p</i>.</td><td><code>ALU</code></td><td><i>S_p</i></td><td><code>p</code> must be ordered after prior writes; bounds widen to <i>I</i>.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("store")}</td><td>Write <code>ALU</code> value <i>v</i> into <code>GLOBAL</code> target <i>p</i>. Returns effect token (<code>void</code>).</td><td><code>void</code></td><td><code>()</code></td><td><code>T_v = T_p</code>, <code>S_v = S_p</code>; index bounds proven statically.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("after")}</td><td>Ordering dependency: returns <i>b</i> usable only after effect(s) <i>e</i> complete.</td><td>same as <i>b</i></td><td><i>S_b</i></td><td>Same <code>storage_base</code> as <i>b</i>; introduces RAW/WAW edge.</td><td class="num">0</td></tr>
    <tr class="subrule"><td>{op("assert")}</td><td>Now accepts a <code>GLOBAL</code> buffer via <code>after</code> (compared elementwise against expected stack).</td><td>same</td><td>same</td><td>All reads must be ordered; no unclosed writes.</td><td class="num">0</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Why forks have zero WAR edges</h3>
      <pre>%x = store %b0 0 100
%y = store %b0 1 200</pre>
      <p class="small tight">If nothing loads <code>%b0</code>, no WAR edge exists and toposort finds <strong>no cycle</strong>—yet mutating <code>%b0</code> in place corrupts one branch. Detect out-degree &ge; 2 on live versions structurally <em>before</em> WAR analysis, and copy one branch.</p>
    </div>
    <div>
      <h3>Bounds check on a loaded index</h3>
      <pre>%k = load (index %idx 0)    # bounds: I
%v = load (index %buf %k)   # REJECTED</pre>
      <p class="small tight">Even if <code>%idx</code> holds only valid integers, static bounds on a load are <i>I</i>. Clamp explicitly to prove safety:</p>
      <pre>%c = max 0 (min %k 3)       # bounds: [0, 3]
%v = load (index %buf %c)   # SAFE</pre>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 3
def week03():
  g = DarkSVG(290, 92)
  g.box(4, 10, 52, 22, "extern", stroke="#adc3e8")
  g.box(4, 56, 52, 22, "range 3", stroke="#c8a0e0")
  g.box(80, 10, 50, 22, "index", stroke="#d8f9e4")
  g.box(80, 56, 50, 22, "cast", stroke="#ffffc0")
  g.box(154, 32, 52, 22, "store", stroke="#87ceeb")
  g.box(228, 32, 54, 22, "end %i", stroke="#a89f96")
  g.arrow(56, 21, 80, 21, "#adc3e8")
  g.arrow(56, 67, 80, 67, "#c8a0e0")
  g.arrow(56, 61, 80, 26, "#c8a0e0")
  g.arrow(130, 21, 154, 40, "#d8f9e4")
  g.arrow(130, 67, 154, 46, "#ffffc0")
  g.arrow(206, 43, 228, 43, "#87ceeb")
  g.path([(30, 78), (30, 88), (255, 88), (255, 54)], "#c8a0e0", dash="3 2")
  g.text(142, 85, "closes %i", "#c8a0e0", size=7.2)

  p1 = f"""
<h1>Loops, floats &amp; C codegen</h1>
<p class="subtitle">Ranges open counted loops, end closes them, floats add IEEE-754 arithmetic, and clang produces native code.</p>
{_hero('''%buf = extern 3 slot=0 dtype=f32
%i = range 3 slot=0
%write = store (index %buf %i) (cast %i dtype=f32)
%done = end %write %i
%test = assert (after %buf %done) [0.0 1.0 2.0]''', "LOOP NEST GRAPH", g.render())}
<p>Each <code>range</code> has a unique <code>slot</code> (loop identity): two <code>range 4</code> statements with different slots are distinct loops and never hash-cons together. Every node is placed inside the innermost open loop among the ranges it depends on—so loop-invariant code motion happens automatically.</p>

<h2>Loop placement &amp; recursive properties</h2>
<table>
  <thead><tr><th style="width:94pt">Property / Rule</th><th style="width:128pt">Definition</th><th>Compiler effect</th></tr></thead>
  <tbody>
    <tr><td><code>ranges(u)</code></td><td>Open <code>range</code> nodes reaching <i>u</i></td><td><code>range</code> returns <code>{{u}}</code>; <code>end(s, r)</code> returns <code>ranges(s) &minus; {{r}}</code>.</td></tr>
    <tr><td><code>ended_ranges</code></td><td>Closed range &rarr; closing <code>end</code></td><td>Rejects any <code>assert</code> or external read referencing an unclosed <code>store</code>.</td></tr>
    <tr><td>Structural body</td><td>Store chain down to loop root</td><td>Value rewrites (e.g. <code>i * 0 &rarr; 0</code>) never hoist a store out of its loop.</td></tr>
    <tr><td>Loop-carried load</td><td><code>load</code> of loop root inside <code>end</code></td><td>Depends on the loop&rsquo;s ranges even when its index is constant (<code>C[0] += x</code>).</td></tr>
  </tbody>
</table>

<h2>GEMM, Conv1D &amp; range ordering in Week 3 UIR</h2>
<div class="cols2">
  <div>
    <p class="tight">Output axes <code>%i</code>, <code>%j</code> are independent; reduction axis <code>%k</code> accumulates into <code>%C[i*N+j]</code>. Bounds prove <code>i*K+k &isin; [0, M*K&minus;1]</code>.</p>
    <p class="tight"><strong>Conv1D:</strong> <code>out[o] += x[o*s + k] * w[k]</code> uses the same nested <code>range</code>/<code>end</code> pattern. First week requiring a <strong>rewrite pass to order nested ranges</strong>.</p>
  </div>
  <div>
    <pre style="margin:0;font-family:'JetBrainsMono NF',monospace;font-size:7.4pt;line-height:1.38;background:#f4f5f7;padding:4.5pt 7pt;">for (int i = 0; i &lt; M; i++)
  for (int j = 0; j &lt; N; j++)
    for (int k = 0; k &lt; K; k++)
      C[i*N+j] += A[i*K+k] * B[k*N+j];
// Conv1D: for o, for k: Y[o] += X[o*s+k]*W[k];</pre>
  </div>
</div>

<h2>C99 compilation &amp; runtime contract</h2>
<table>
  <thead><tr><th style="width:105pt">Stage</th><th>Required rule</th></tr></thead>
  <tbody>
    <tr><td>Compiler flags</td><td><code>clang -O2 -fwrapv -ffp-contract=off -shared -fPIC -lm</code> (wrap <code>i32</code>, forbid FMA drift).</td></tr>
    <tr><td>Headers &amp; types</td><td><code>&lt;stdbool.h&gt; &lt;stdint.h&gt; &lt;math.h&gt;</code>; <code>f32</code> literals with <code>f</code> suffix (<code>%.9g</code> or hex float).</td></tr>
    <tr><td>NaN semantics</td><td><code>f32</code> <code>max</code>/<code>min</code> must propagate <code>NaN</code> (raw <code>fmaxf</code>/<code>fminf</code> drops <code>NaN</code>!).</td></tr>
    <tr><td>Caching &amp; ABI</td><td>Hash C source &rarr; <code>.so</code>; call via <code>ctypes.CDLL</code> passing <code>restrict</code> buffer pointers.</td></tr>
  </tbody>
</table>

<div class="panel">
  <h3>Differential testing</h3>
  <p class="tight">Keep <code>backend="interp"</code> working alongside <code>backend="c"</code>. Both must produce identical bits on every Week 1&ndash;3 test.</p>
  <pre>UC_BACKEND=interp pytest tests/week03 &amp;&amp; UC_BACKEND=c pytest tests/week03</pre>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 3 introduces counted loops, IEEE-754 single-precision floats (f32), reciprocal, and bitcast.</p>
<div class="defs">
  <div class="dk">f32 semantics</div><div>IEEE-754 binary32, round-to-nearest-even at <em>every</em> op. Never fold <code>f32</code> in Python 64-bit <code>float</code>.</div>
  <div class="dk">Comparisons</div><div>Every <code>f32</code> comparison with <code>NaN</code> is <code>false</code> except <code>cmpne</code> (<code>true</code>). <code>assert</code> treats <code>NaN == NaN</code>.</div>
  <div class="dk">Hash-cons key</div><div>Key <code>f32</code> constants by canonical 32-bit IEEE bits (<code>struct.pack("&lt;f", x)</code>): <code>+0.0 &ne; -0.0</code>, one <code>NaN</code>.</div>
  <div class="dk">Asserts</div><div>An <code>assert</code> may depend on open ranges via values (checked for all iterations), never on unclosed stores.</div>
</div>

<table>
  <thead>
    <tr><th style="width:54pt">Op</th><th>Meaning and arguments</th><th style="width:44pt">Dtype</th><th style="width:46pt">Shape</th><th style="width:118pt">Bounds / Rules</th><th class="num" style="width:36pt">Cost</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("range")}</td><td>Loop index over <code>0 .. N-1</code>. Source: integer bound <i>N</i> &gt; 0; <code>slot=k</code> identifies the loop.</td><td><code>i32</code></td><td><code>()</code></td><td><code>[0, N-1]</code>. Distinct slots never hash-cons into one node.</td><td class="num">0</td></tr>
    <tr><td>{op("end")}</td><td>Closes range(s) <code>r1..rk</code> over store chain / effect <i>s</i> in lexicographic order (<code>r1</code> outer).</td><td>same as <i>s</i></td><td>same</td><td>Removes <code>r1..rk</code> from <code>ranges</code>. Duplicate ranges are <code>REJECTED</code>.</td><td class="num">&Pi;<i>N_r</i>&middot;C</td></tr>
    <tr class="sep"><td>{op("recip")}</td><td>Floating-point reciprocal <code>1.0f / x</code>. Float only (<code>f32</code>).</td><td><code>f32</code></td><td>same</td><td><code>1/0.0 = +inf</code>, <code>1/-0.0 = -inf</code>.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("bitcast")}</td><td>Reinterpret raw bits of <i>x</i> as <code>dtype=t</code> (<code>f32 &harr; i32</code>). Same bit-width required.</td><td><i>t</i></td><td>same</td><td>No shape change; widens bounds to <i>I</i>.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("cast")}</td><td>Extended for <code>f32 &harr; i32</code>: <code>f32 &rarr; i32</code> truncates toward zero; <code>bool &rarr; f32</code> gives <code>0.0/1.0</code>.</td><td><i>t</i></td><td>same</td><td>No implicit promotion (<code>add 1 2.0</code> is <code>REJECTED</code>).</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("add")} {op("mul")}</td><td>Extended to <code>f32</code> (plus <code>sub</code>, <code>div</code>, <code>max</code>, <code>min</code>, <code>neg</code>, <code>sqrt</code>, <code>exp2</code>, <code>log2</code>, <code>sin</code>).</td><td><code>f32</code></td><td>same</td><td>Not associative for <code>f32</code>! Do <strong>not</strong> apply <code>x+0&rarr;x</code> or <code>x*0&rarr;0</code> to floats.</td><td class="num"><i>N</i></td></tr>
    <tr class="subrule"><td>{op("assert")}</td><td>Also <code>assertclose a b [atol=1e-5] [rtol=1e-5]</code> for <code>f32</code>: <code>|a-b| &le; atol + rtol&middot;|b|</code>.</td><td><code>bool</code></td><td><code>()</code></td><td><code>atol</code>, <code>rtol</code> must be non-negative numeric constants.</td><td class="num">0</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>C99 UB traps that break tests</h3>
      <pre>int x = (-2147483647 - 1);  // NOT -2147483648
float m = (a!=a || b!=b) ? NAN : (a&gt;b ? a : b);</pre>
      <p class="small tight">&bull; Without <code>-fwrapv</code>, clang optimizes <code>x+1 &gt; x</code> to <code>true</code>.<br>&bull; Without <code>-ffp-contract=off</code>, FMA drifts from <code>interp</code>.<br>&bull; Omitting <code>f</code> on <code>0.1f</code> promotes expressions to <code>double</code>.</p>
    </div>
    <div>
      <h3>Hash-consing trap on loop roots</h3>
      <pre>%before = load %b 0       # outside loop
%s = store %b 0 (add (load %b 0) 1)
%e = end %s %i</pre>
      <p class="small tight">Both <code>load %b 0</code> nodes have identical <code>(op, src, arg)</code> and merge if hash-consed blindly. Tag loop-carried loads distinctly—or use explicit <code>REDUCE</code> accumulators (Week 4) so buffer roots never alias across loops.</p>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 4
def week04():
  g = DarkSVG(290, 92)
  g.box(4, 14, 62, 22, "reduce ()", stroke="#ff6666")
  g.box(4, 54, 62, 22, "add (3,)", stroke="#ffffc0")
  g.arrow(35, 54, 35, 36, "#ffffc0")
  g.arrow(72, 45, 102, 45, "#4ec9b0", label="rangeify")
  g.box(108, 10, 74, 22, "store out[0]", stroke="#87ceeb")
  g.box(108, 42, 74, 22, "reduce + r", stroke="#ff6666")
  g.box(108, 72, 74, 18, "r = range 3", stroke="#c8a0e0")
  g.arrow(145, 42, 145, 32, "#ff6666")
  g.arrow(145, 72, 145, 64, "#c8a0e0")
  g.box(196, 16, 90, 60, "acc = 0\nfor r in 0..3:\n  acc += v[r]\nout[0] = acc", stroke="#8a9099", size=7.2)
  g.arrow(182, 50, 196, 50, "#a89f96")

  p1 = f"""
<h1>Shapes become loops</h1>
<p class="subtitle">Rank-1 ALU operations lower to counted loop nests via rangeify; materialization cuts the graph into kernels.</p>
{_hero('''%values = add [1 2 3] (expand 1 3)
%sum = reduce %values op=add pop=1
%test = assert %sum 9''', "RANGEIFY: SHAPES → RANGES", g.render())}
<p><strong>Rangeify</strong> removes all shapes from ops by pushing output index tuples <code>idx</code> down the DAG. Memoize on <code>(uop, idx)</code>—walking the tree instead of the DAG blows up exponentially on shared subexpressions.</p>

<h2>Rangeify lowering rules</h2>
<table>
  <thead><tr><th style="width:118pt">Tensor op (shape)</th><th style="width:78pt">Output idx</th><th>Lowered expression (scalar / Loop IR)</th></tr></thead>
  <tbody>
    <tr><td>Elementwise <code>op(a, b)</code></td><td><code>idx</code></td><td><code>op(lower(a, idx), lower(b, idx))</code> &mdash; no implicit broadcast.</td></tr>
    <tr><td><code>expand x S</code></td><td><code>idx</code></td><td><code>lower(x, ())</code> (Week 4: scalar &rarr; rank-1; ignores <code>idx</code>).</td></tr>
    <tr><td><code>reduce x op=O pop=K</code></td><td><code>idx</code> (rank &minus; <i>K</i>)</td><td><code>REDUCE(lower(x, idx + (r1..rK)), r1..rK, op=O)</code> with fresh ranges.</td></tr>
    <tr><td><code>stage x</code> / buffer / literal</td><td><code>idx</code></td><td><code>LOAD(buf, flatten(idx))</code> &mdash; kernel boundary!</td></tr>
    <tr><td><code>index x c</code></td><td><code>()</code></td><td><code>lower(x, (c,))</code> (static constant index <code>0 &le; c &lt; N</code>).</td></tr>
  </tbody>
</table>

<h2>Kernel definition &amp; materialization policy</h2>
<div class="cols2">
  <div>
    <p class="tight">A <strong>kernel</strong> is one compiled function launch with one loop nest: outer independent <em>output</em> ranges, inner <em>reduce</em> ranges. Two sequential top-level loops are <strong>two</strong> kernels.</p>
    <p class="tight"><strong>Default policy (&le;30 LOC):</strong></p>
    <p class="tight">1. Materialize every program output &amp; every <code>stage</code> / <code>contiguous</code>.<br>2. Materialize any <code>reduce</code> feeding an <code>expand</code> (avoids <i>O</i>(<i>n</i>&sup2;) recompute).<br>3. Fuse all elementwise chains.</p>
  </div>
  <div>
    <p class="tight"><strong>Why materialize <code>x - expand(max(x))</code>?</strong></p>
    <table class="mini">
      <thead><tr><th>Strategy</th><th>Kernels</th><th>Work</th><th>DRAM</th></tr></thead>
      <tbody>
        <tr><td>Fused</td><td>1</td><td><i>O</i>(<i>n</i>&sup2;)</td><td>1 read</td></tr>
        <tr><td>Materialized</td><td>2</td><td><i>O</i>(<i>n</i>)</td><td>2 reads</td></tr>
      </tbody>
    </table>
    <p class="small muted" style="margin-top:4pt">Keep <code>REDUCE</code> as one UOp until rendering so Week 7&ndash;9 transforms can split/vectorize it.</p>
  </div>
</div>

<div class="panel">
  <h3>Kernel budget directives</h3>
  <p class="tight"><code>run_uir</code> returns <code>Result(kernels=...)</code>. Tests enforce <code># max-kernels: N</code> and <code># min-kernels: N</code> (e.g. <code>contiguous.uir</code> requires exactly 2 kernels). Tensor <code>assert</code>/<code>assertclose</code> checks run host-side or fuse into the output kernel.</p>
  <pre>pytest tests/week{{01..04}}     # low-level Week 3 loops &amp; Week 4 rangeify share one renderer</pre>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 4 lifts ALU ops to rank 1 and adds broadcast (expand), register reductions (reduce), and staging.</p>
<div class="defs">
  <div class="dk">Shape rule</div><div>No implicit broadcasting: all operands of an ALU op or <code>where</code> must have identical shape (else <code>REJECTED</code>).</div>
  <div class="dk">Identities</div><div><code>add &rarr; 0</code>, <code>mul &rarr; 1</code>, <code>max &rarr; -inf / INT32_MIN</code>, <code>min &rarr; +inf / INT32_MAX</code>.</div>
  <div class="dk">Register acc</div><div><code>REDUCE(src, *r, op)</code> renders as <code>acc = id; for r: acc = op(acc, src);</code> in <code>MemSpace.REG</code> (local C var).</div>
  <div class="dk">f32 order</div><div>Float reductions may reassociate across schedules; tests use <code>assertclose</code> or exact values. <code>i32</code> wraps mod 2<sup>32</sup>.</div>
</div>

<table>
  <thead>
    <tr><th style="width:58pt">Op</th><th>Meaning and arguments</th><th style="width:44pt">Dtype</th><th style="width:66pt">Shape</th><th style="width:105pt">Rules / Notes</th><th class="num" style="width:32pt">Cost</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("expand")}</td><td>Broadcast scalar <i>x</i> to rank-1 shape <code>(S,)</code> (generalized to rank &gt; 1 in Week 5).</td><td>same</td><td><code>(S,)</code></td><td><i>S</i> &gt; 0 static integer. Zero allocation; drops loop index.</td><td class="num">0</td></tr>
    <tr><td>{op("reduce")}</td><td>Reduce last <i>K</i> axes with <code>op&isin;{{add,mul,max,min}}</code>, <code>pop=K</code> (default 1).</td><td>same (non-bool)</td><td><code>S[:rank-K]</code></td><td><code>0 &le; K &le; rank</code>; <code>pop=0</code> is identity! Unknown kwargs &rarr; <code>REJECTED</code>.</td><td class="num"><i>N</i><sub>in</sub></td></tr>
    <tr><td>{op("stage")}</td><td>Materialize <i>x</i> into a temporary buffer (alias <code>contiguous</code>). Forces a kernel boundary.</td><td>same</td><td>same</td><td>Breaks fusion; allocates <code>GLOBAL</code> buffer of size <i>N</i>.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("index")}</td><td>Extract scalar element from rank-1 tensor <i>x</i> at static constant index <i>c</i>.</td><td>same</td><td><code>()</code></td><td><code>0 &le; c &lt; S[0]</code> statically checked.</td><td class="num">1</td></tr>
    <tr class="sep"><td>{op("add")} &hellip; {op("where")}</td><td>All Week 1&ndash;3 ALU ops now operate elementwise on rank-1 tensors of matching shape.</td><td>same</td><td>same</td><td>Fused inside the consumer kernel unless staged.</td><td class="num"><i>N</i></td></tr>
    <tr class="subrule"><td>{op("assert")}</td><td>Compares rank-1 tensors elementwise (exact for <code>i32</code>/<code>bool</code>, <code>assertclose</code> for <code>f32</code>).</td><td><code>bool</code></td><td><code>()</code></td><td>Never materializes an extra assert kernel.</td><td class="num">0</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Softmax kernel count (<code>softmax.uir</code>)</h3>
      <pre>%m = reduce %x op=max pop=1         # K1: ()
%e = exp2 (sub %x (expand %m 4))
%s = reduce %e op=add pop=1         # K2: ()
%y = div %e (expand %s 4)           # K3: (4,)
%t2 = assertclose (reduce %y) 1.0   # K4: ()</pre>
      <p class="small tight"><code>%m</code> and <code>%s</code> both feed <code>expand</code> &rarr; materialize. <code>%y</code> and <code>reduce %y</code> are distinct outputs &rarr; <strong>4 kernels</strong> total.</p>
    </div>
    <div>
      <h3>Two traps in Week 4</h3>
      <p class="small tight"><strong>1. Python negative slice on <code>pop=0</code>:</strong><br><code>shape[:-0]</code> evaluates to <code>()</code>, NOT <code>shape</code>! Always slice with <code>shape[:len(shape) - pop]</code>.</p>
      <p class="small tight" style="margin-top:4pt"><strong>2. Shared subexpressions:</strong><br>For <code>%sq = mul %x %x</code> feeding two kernels, recomputing gives 2 kernels (fewer DRAM bytes); materializing <code>%sq</code> gives 3 kernels.</p>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 5
def week05():
  g = DarkSVG(290, 92)
  g.box(4, 10, 62, 22, "buf [4]", stroke="#adc3e8")
  g.box(82, 10, 82, 22, "reshape [2 2]", stroke="#d8f9e4")
  g.box(180, 10, 86, 22, "permute [1 0]", stroke="#d8f9e4")
  g.arrow(66, 21, 82, 21, "#adc3e8")
  g.arrow(164, 21, 180, 21, "#d8f9e4")
  g.box(12, 54, 266, 28, "out[i, j]  →  buf[j*2 + i]   (0 copies, 0 extra kernels)", stroke="#c8a0e0", size=8.0)
  g.arrow(223, 32, 223, 54, "#c8a0e0")

  p1 = f"""
<h1>Movement ops are index math</h1>
<p class="subtitle">Rank &gt; 1 shapes unlock matmul, pooling, and convolution with zero data copies by composing index expressions.</p>
{_hero('''%matrix = reshape [1 2 3 4] [2 2]
%transposed = permute %matrix [1 0]
%test = assert (index %transposed 1 0) 2''', "INDEX COMPOSITION", g.render())}
<p>Instead of maintaining strided view stacks (<code>ShapeTracker</code>) that break on <code>reshape(permute(x))</code>, compose <strong>UOp index expressions</strong> by substitution. Every chain of movement ops costs <strong>0 bytes and 0 kernels</strong>; Week 1&rsquo;s Rule 5 cancels <code>/</code> and <code>%</code> automatically.</p>

<h2>Zero-copy index transformations</h2>
<table>
  <thead><tr><th style="width:105pt">Movement op</th><th style="width:150pt">Output idx <code>(i0..id)</code> &rarr; source idx</th><th>Validity / Notes</th></tr></thead>
  <tbody>
    <tr><td><code>reshape x S</code></td><td>Flatten <code>idx</code> in <code>S</code>, unflatten in <code>x.shape</code> via <code>/</code>, <code>%</code></td><td><code>prod(S) = prod(x.shape)</code>; all <code>s &gt; 0</code>.</td></tr>
    <tr><td><code>permute x p</code></td><td><code>src[p[d]] = idx[d]</code></td><td><code>p</code> must be a permutation of <code>0..rank-1</code>.</td></tr>
    <tr><td><code>expand x S</code></td><td>Axis of size 1 reads <code>0</code>; scalar reads <code>()</code></td><td>Same rank (or scalar); dim matches or is 1.</td></tr>
    <tr><td><code>pad x [[b a]..]</code></td><td><code>i - b</code> on each axis</td><td><strong>Wrap pad node in</strong> <code>where(valid, inner, 0)</code>!</td></tr>
    <tr><td><code>shrink x [[s e]..]</code></td><td><code>i + s</code> on each axis</td><td><code>0 &le; s &le; e &le; dim</code> (<code>s == e</code> &rarr; empty axis).</td></tr>
    <tr><td><code>flip x axes</code></td><td><code>dim - 1 - i</code> on listed axes</td><td>Composite (or direct index rewrite).</td></tr>
  </tbody>
</table>

<h2>Matmul &amp; pooling in 1 kernel (zero intermediate buffers)</h2>
<div class="cols2">
  <div>
    <pre style="margin:0;font-family:'JetBrainsMono NF',monospace;font-size:7.6pt;line-height:1.42;background:#f4f5f7;padding:5pt 7pt;"># Matmul: A(M,K) @ B(K,N) -> (M,N)
%a = expand (reshape %A [M 1 K]) [M N K]
%b = expand (reshape (permute %B [1 0]) [1 N K]) [M N K]
%C = reduce (mul %a %b) op=add pop=1</pre>
  </div>
  <div>
    <pre style="margin:0;font-family:'JetBrainsMono NF',monospace;font-size:7.6pt;line-height:1.42;background:#f4f5f7;padding:5pt 7pt;"># 2x2 maxpool on (H, W) -> (H/2, W/2)
%r = reshape %x [H/2 2 W/2 2]
%p = permute %r [0 2 1 3]
%y = reduce %p op=max pop=2</pre>
  </div>
</div>

<div class="panel">
  <h3>General Rule 5 for rank &ge; 3 index cancellation</h3>
  <p class="tight">Canonicalizing <code>((i*3 + j)*4 + k)</code> produces the flat sum <code>i*12 + j*4 + k</code>. Partition <em>all</em> terms by divisibility by <i>c</i>: <code>e = q&middot;c + b</code> with <code>vmin(e) &ge; 0</code>, <code>vmin(b) &ge; 0</code>, no overflow &rArr; <code>e / c &rarr; q + b / c</code>, <code>e % c &rarr; b % c</code>. Check <code>DEBUG=2</code>: zero stray <code>/</code> or <code>%</code> should survive in <code>index_math_simplifies.uir</code>.</p>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 5 lifts shapes to arbitrary rank &ge; 2, adds reshape/permute/pad, and generalizes stack and shrink.</p>
<div class="defs">
  <div class="dk">Nested literals</div><div><code>[[1 2] [3 4]]</code> builds shape <code>(2, 2)</code>. Ragged or empty lists are <code>REJECTED</code>.</div>
  <div class="dk">Conv2D (_pool)</div><div><code>pad &rarr; reshape/expand/shrink/permute</code> creates a strided window view <code>(N, Cout, OH, OW, Cin&middot;kh&middot;kw)</code>, then reduces—im2col with zero memory copy.</div>
  <div class="dk">Transcendentals</div><div>Implement <code>sin</code>/<code>log2</code>/<code>exp2</code>/<code>sqrt</code> via range reduction + Taylor/polynomial approximations (<code>add</code>/<code>mul</code>/<code>recip</code>/<code>bitcast</code>)—no <code>libm</code> needed. Unlocks full <strong>Qwen</strong> inference.</div>
  <div class="dk">Fuzzing</div><div>Fuzz random 2&ndash;4-op movement chains (including <code>pad(alu(x))</code> and prime shapes) against NumPy.</div>
</div>

<table>
  <thead>
    <tr><th style="width:58pt">Op</th><th>Meaning and arguments</th><th style="width:42pt">Dtype</th><th style="width:76pt">Output shape</th><th style="width:105pt">Rules / Notes</th><th class="num" style="width:30pt">Cost</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("reshape")}</td><td>Reinterpret row-major elements of <i>x</i> with new static shape <i>S</i>.</td><td>same</td><td><code>S</code></td><td><code>prod(S) == prod(S_x)</code>, all <i>s</i> &gt; 0.</td><td class="num">0</td></tr>
    <tr><td>{op("permute")}</td><td>Reorder axes of <i>x</i> by permutation <i>p</i>: output axis <i>d</i> is input axis <code>p[d]</code>.</td><td>same</td><td><code>(S_x[p[d]]..)</code></td><td><code>sorted(p) == 0..rank-1</code>.</td><td class="num">0</td></tr>
    <tr><td>{op("expand")}</td><td>Broadcast any size-1 axis of <i>x</i> (or scalar) to target shape <i>S</i>.</td><td>same</td><td><code>S</code></td><td>Same rank (or scalar); all <i>s</i> &gt; 0.</td><td class="num">0</td></tr>
    <tr><td>{op("pad")}</td><td>Zero-pad each axis by <code>[before, after]</code> (<code>b, a &ge; 0</code>).</td><td>same</td><td><code>(d + b + a..)</code></td><td>Must wrap padded value in <code>where(valid, inner, 0)</code>.</td><td class="num">0</td></tr>
    <tr><td>{op("shrink")}</td><td>Slice each axis to <code>[s, e)</code> (<code>0 &le; s &le; e &le; d</code>). Supports symbolic stacks.</td><td>same</td><td><code>(e - s..)</code></td><td><code>s == e</code> produces 0-sized axis.</td><td class="num">0</td></tr>
    <tr><td>{op("flip")}</td><td>Reverse listed unique axes (<code>i &rarr; dim - 1 - i</code>). Composite op.</td><td>same</td><td>same</td><td><code>0 &le; ax &lt; rank</code>, unique.</td><td class="num">0</td></tr>
    <tr class="sep"><td>{op("stack")}</td><td>Now accepts arbitrary tensor expressions of equal shape, prepending axis <i>n</i>.</td><td>same</td><td><code>(n,) + S</code></td><td>Builds higher-rank tensors from slices.</td><td class="num"><i>N</i></td></tr>
    <tr><td>{op("index")}</td><td>One static index per axis: <code>index x i0..i(r-1)</code> &rarr; scalar.</td><td>same</td><td><code>()</code></td><td>Each <code>0 &le; i_d &lt; S[d]</code>.</td><td class="num">1</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Why gated <code>load</code> alone fails <code>pad(x+1)</code></h3>
      <pre>%y = add [10 20 30] [1 1 1]
%p = pad %y [[1 2]]   # must be [0 11 21 31 0 0]</pre>
      <p class="small tight">Pushing <code>valid</code> down into a gated <code>LOAD</code> returning <code>0</code> evaluates <code>add(0, 1) = 1</code> at padded slots! Always wrap the <code>pad</code> node itself in <code>where(valid, inner, 0)</code> <em>and</em> gate/clamp inner loads.</p>
    </div>
    <div>
      <h3>Zero-sized <code>shrink</code> edge case</h3>
      <pre>%a = shrink [1 2 3 4] [[0 0]]   # shape (0,)
%b = shrink [5]       [[0 0]]   # shape (0,)</pre>
      <p class="small tight"><code>s == e</code> is legal (<code>shrink.uir</code>), but <code>range 0</code> is illegal and <code>clamp(..., 0, dim-1)</code> becomes <code>[0, -1]</code>. Short-circuit 0-element tensors (skip kernel launch; reject <code>reduce max/min</code> on size-0 axes).</p>
    </div>
  </div>
</div>
"""
  return p1, p2

# ===================================================================== WEEK 6
def week06():
  g = DarkSVG(290, 92)
  g.box(4, 10, 56, 20, "x (2,2)", stroke="#adc3e8")
  g.box(76, 10, 54, 20, "mul", stroke="#ffffc0")
  g.box(146, 10, 62, 20, "reduce +", stroke="#ff6666")
  g.box(224, 10, 62, 20, "loss ()", stroke="#b5cea8")
  g.arrow(60, 20, 76, 20, "#adc3e8")
  g.arrow(130, 20, 146, 20, "#ffffc0")
  g.arrow(208, 20, 224, 20, "#ff6666")
  g.box(224, 58, 62, 20, "dL = 1", stroke="#ffbd73")
  g.box(146, 58, 62, 20, "expand", stroke="#d8f9e4")
  g.box(4, 58, 126, 20, "dx = g*x + g*x = 2x", stroke="#ffbd73")
  g.arrow(255, 30, 255, 58, "#ffbd73", dash="3 2")
  g.arrow(224, 68, 208, 68, "#ffbd73")
  g.arrow(146, 68, 130, 68, "#d8f9e4")

  p1 = f"""
<h1>Autodiff &amp; bufferization</h1>
<p class="subtitle">Reverse-mode differentiation is a Stage-1 graph rewrite; bufferization &amp; compile caching make real models fast.</p>
{_hero('''# raw f32 data in data/x.bin: 1.0 2.0 3.0 4.0
%grad = {
  %buf = extern [2 2] slot=0 dtype=f32 url=data/x.bin
  %x = load %buf
  %loss = reduce (mul %x %x) op=add pop=2
  %dx = gradient %loss %x  # 2*x at each element
}
%test = assert (index %grad 1 0) 6.0''', "FORWARD → REVERSE GRAPH", g.render())}
<p><strong>Autodiff runs strictly on pure Stage-1 shape graphs</strong> (never on <code>store</code>, <code>after</code>, <code>range</code>, or <code>end</code>). Backward ops are ordinary UOps, so rangeify, fusion, and simplification optimize forward and backward identically.</p>

<h2>Lexical scopes, disk weights &amp; Stage-2 bufferization</h2>
<table>
  <thead><tr><th style="width:105pt">Feature</th><th>Semantics &amp; implementation contract</th></tr></thead>
  <tbody>
    <tr><td>Lexical scope <code>{{ ... }}</code></td><td>Groups bindings into a sub-expression whose value is its last binding; isolates local names.</td></tr>
    <tr><td>File buffers (<code>url=</code>)</td><td><code>extern</code> with <code>url=</code> / <code>sha256=</code> or <code>safetensors</code> <code>mmap</code>: zero-copy read. <code>bf16 &rarr; f32</code> via <code>bitcast((u32)u16 &lt;&lt; 16)</code>; CPU <code>f16</code> uses <code>_Float16</code>.</td></tr>
    <tr><td>Bufferization &amp; <code>assign</code></td><td>Map each kernel output to a <code>BufferAlloc(id, size, dtype, device, byte_offset)</code>. On <code>a.assign(b)</code>, copy-on-write if any unrealized tensor still reads <code>a</code>; else overwrite in place. Reuse dead slots with disjoint liveness <code>[birth, death]</code>.</td></tr>
    <tr><td>Compile cache</td><td>Alpha-normalize global buffer IDs &rarr; <code>PARAM(0..k-1)</code> and ranges &rarr; <code>r0..rM</code> before hashing AST so identical kernels compile once (<code>stats.compiles == 0</code>).</td></tr>
  </tbody>
</table>

<h2>Reverse-mode driver (10 lines)</h2>
<div class="cols2">
  <div>
    <pre style="margin:0;font-family:'JetBrainsMono NF',monospace;font-size:7.5pt;line-height:1.4;background:#f4f5f7;padding:5pt 7pt;">grads = {{loss: const_like(loss, 1.0)}}
for u in reversed(loss.toposort()):
  if u not in grads: continue
  for s, g in zip(u.src, vjp(u, grads[u])):
    if g is not None:
      grads[s] = grads[s] + g if s in grads else g</pre>
  </div>
  <div>
    <p class="tight"><strong>Instrumentation (<code>uc.stats</code>):</strong> count <code>kernels</code>, <code>compiles</code>, <code>flops</code>, and <code>bytes</code> moved on every launch.</p>
    <p class="tight"><strong>Models:</strong> train MNIST MLP/CNN; run GPT-2 124M &amp; ResNet-18 inference verified against PyTorch (<code>UC_TORCH_SHIM=1</code>).</p>
    <p class="tight"><strong>Python trap:</strong> define <code>__hash__ = object.__hash__</code> on <code>Tensor</code> after overriding <code>__eq__</code>.</p>
  </div>
</div>

<div class="panel">
  <h3>Verification</h3>
  <pre>UC_TORCH_SHIM=1 pytest tests/week06    # validate tests &amp; model definitions against PyTorch first
pytest tests/week{{01..06}} -m "not slow"  # then verify your compiler &amp; autograd end to end</pre>
</div>
"""

  p2 = f"""
<h1>The operation reference</h1>
<p class="subtitle">Week 6 adds gradient, detach, gather/scatter-add backward, assign, and the full reverse-mode VJP table.</p>
<div class="defs">
  <div class="dk">Pure graph</div><div>{op("gradient")} differentiates scalar <code>f32</code> loss w.r.t. leaf(s); cotangents accumulate (sum) on reused nodes.</div>
  <div class="dk">Movement VJP</div><div>Every movement op&rsquo;s gradient is another movement op (or <code>reduce add</code> for <code>expand</code>): stays zero-copy &amp; fuses.</div>
  <div class="dk">Gradcheck</div><div>Verify every new op against float64 central differences <code>(f(x+h) - f(x-h)) / (2h)</code> with <code>h = 1e-3</code>.</div>
  <div class="dk">Dtypes</div><div><code>dtype.py</code> provides <code>bool, i8, u8, u16, u32, i32, i64, f16, bf16, f32</code>.</div>
</div>

<table>
  <thead>
    <tr><th style="width:74pt">Op</th><th style="width:142pt">Forward semantics</th><th>Reverse-mode VJP (given output cotangent <i>g</i>)</th></tr>
  </thead>
  <tbody>
    <tr><td>{op("gradient")}</td><td><code>gradient loss x</code> &rarr; <code>&part;loss/&part;x</code></td><td>Runs reverse toposort on pure shape DAG; returns tensor of <code>x.shape</code>.</td></tr>
    <tr><td>{op("detach")}</td><td>Identity in forward; stops gradient</td><td>Returns <code>None</code> (blocks gradient flow without breaking hash-consing).</td></tr>
    <tr><td>{op("assign")}</td><td>In-place buffer update (versioned)</td><td>CoW if live unrealized readers exist; preserves old tensor values.</td></tr>
    <tr class="sep"><td>{op("add")} / {op("mul")}</td><td><code>a + b</code> / <code>a &middot; b</code></td><td><code>(g, g)</code> / <code>(g &middot; b, g &middot; a)</code></td></tr>
    <tr><td>{op("recip")} / {op("sqrt")}</td><td><code>1 / a</code> / <code>&radic;a</code></td><td><code>-g &middot; a<sup>&minus;2</sup></code> / <code>g / (2 &middot; out)</code></td></tr>
    <tr><td>{op("exp2")} / {op("log2")} / {op("sin")}</td><td><code>2<sup>a</sup></code> / <code>log<sub>2</sub>(a)</code> / <code>sin(a)</code></td><td><code>g &middot; out &middot; ln 2</code> / <code>g / (a &middot; ln 2)</code> / <code>g &middot; cos(a)</code></td></tr>
    <tr><td>{op("max")} / {op("where")}</td><td><code>max(a, b)</code> / <code>where(c, a, b)</code></td><td><code>max</code>: route to winner, <strong>split ties 0.5/0.5</strong>. <code>where</code>: <code>(None, where(c,g,0), where(c,0,g))</code>.</td></tr>
    <tr><td>{op("reduce")}</td><td><code>add</code> / <code>max</code> over last <i>K</i> axes</td><td><code>add</code>: <code>expand(g)</code> to <code>x.shape</code>. <code>max</code>: <code>expand(g) &middot; (x == expand(out)) / tie_count</code>.</td></tr>
    <tr><td>{op("reshape")} / {op("permute")}</td><td>View shape / axis order</td><td><code>reshape(g, x.shape)</code> / <code>permute(g, inv(p))</code>.</td></tr>
    <tr><td>{op("expand")} / {op("flip")}</td><td>Broadcast / reverse axes</td><td><code>reduce(g, op=add)</code> over expanded axes / <code>flip(g, axes)</code>.</td></tr>
    <tr><td>{op("pad")} / {op("shrink")}</td><td>Zero-pad / slice <code>[s, e)</code></td><td><code>shrink(g, orig_slice)</code> / <code>pad(g, missing_bounds)</code>.</td></tr>
    <tr><td>{op("gather")}</td><td><code>table[idx]</code> (clamped data-dep load)</td><td><strong>Scatter-add</strong> <code>g</code> into <code>zeros_like(table)</code> at <code>idx</code> (duplicate indices must <strong>sum</strong>!).</td></tr>
  </tbody>
</table>

<div class="panel">
  <div class="cols2-eq">
    <div>
      <h3>Two hash-consing traps in autograd</h3>
      <p class="small tight"><strong>1. <code>detach()</code> without a UOp:</strong> <code>(u.detach() * u).sum()</code> collapses into <code>MUL(u, u)</code> and gives <code>2u</code> instead of <code>u</code>. Always emit a <code>DETACH</code> UOp.<br>
      <strong>2. Trainable <code>Tensor.ones</code>:</strong> Back every <code>requires_grad=True</code> leaf with a unique <code>BUFFER</code>, never bare <code>EXPAND(CONST 1.0)</code>, or all LayerNorm weights merge gradients.</p>
    </div>
    <div>
      <h3><code>relu(0)</code> vs tie-splitting <code>max</code></h3>
      <pre>relu(x) = where(x &gt; 0, x, 0)  # d/dx at 0 = 0.0
max(x,0) with tie-split       # d/dx at 0 = 0.5 ✗</pre>
      <p class="small tight">PyTorch defines <code>d(relu)/dx = 0</code> at <code>x = 0</code>. Implement <code>relu</code> with <code>where</code>, not tie-splitting <code>maximum</code>.</p>
    </div>
  </div>
</div>
"""
  return p1, p2
