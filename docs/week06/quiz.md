# Week 6 quiz

**1.** Why reverse mode and not forward mode for training?

<details><summary>answer</summary>One scalar output and millions of inputs. Reverse mode gets every ∂L/∂param in one backward pass. Forward mode needs one pass per input.</details>

**2.** What is the gradient of `expand x [4 3]` (x has shape `(4, 1)`), as a movement or reduce op?

<details><summary>answer</summary>A sum over the expanded axis: `reduce add` over axis 1 (keepdim to (4, 1)).</details>

**3.** `y = x * x` is built as `MUL(x, x)` with both sources the same hash-consed node. What does a correct backward produce for `x`?

<details><summary>answer</summary>`g·x + g·x = 2·g·x`. Both source slots contribute, and the contributions must be summed, not overwritten.</details>

**4.** Why does torch split the gradient of `max` evenly among tied elements, and why must you match it?

<details><summary>answer</summary>max isn't differentiable at ties, so any subgradient is valid. torch chooses the even split. The tests compare with torch, and a different choice changes training trajectories.</details>

**5.** `b = a + 1` (lazy), then `a.assign(zeros)`, then `a.numpy()` runs *before* `b.numpy()`. Why isn't week 2's single-graph WAR analysis enough here, and how do you handle it?

<details><summary>answer</summary>When `a.numpy()` realizes first, `a`'s UOp DAG does not contain `b`, so single-graph WAR analysis cannot see that `b` still needs `a`'s old buffer. Track live unrealized readers (or copy-on-write on `assign` / allocate a fresh buffer version) so `b` still reads `old a` and returns `old a + 1`.</details>

**6.** Two identical kernels run on *different* buffers (`buf17` vs `buf42`) and *different* range IDs (`r3` vs `r9`). Why does naive AST hashing miss the compile cache, and how do you fix it?

<details><summary>answer</summary>Global buffer/range IDs make the two UOp graphs structurally distinct. Alpha-normalize every kernel before caching: rename input/output buffers to positional `PARAM(0)`, `PARAM(1)`, … and ranges to local `r0`, `r1`, … so identical kernels always produce the same cache key (`stats.compiles == 0`).</details>

**7.** How do you convert bf16 bits to f32 exactly?

<details><summary>answer</summary>Zero-extend the 16 bits to 32 and shift left by 16, then bitcast to f32. bf16 is the top half of an f32.</details>

**8.** HF GPT-2 stores `c_attn.weight` with shape `(768, 2304)`. What do you do with it for a Linear that computes `x @ W.T`?

<details><summary>answer</summary>Transpose it to `(2304, 768)`, because HF's Conv1D computes `x @ W`.</details>

**9.** Your MNIST CNN trains with the shim but gets 11% accuracy on uc. Name two likely culprits.

<details><summary>answer</summary>A wrong gradient for some op (conv, max_pool, or cross_entropy's log_softmax); grads that aren't zeroed or accumulate across steps; `assign` in the optimizer not updating the buffer the next step reads (versioning); dropout active at test time.</details>

**10. (Bug hunt)** A student implements `u.detach()` as `Tensor(u.uop, requires_grad=False)` (no `DETACH` UOp), and `Tensor.ones(C, requires_grad=True)` as `EXPAND(CONST(1.0), (C,))`. What goes wrong on `(u.detach() * u).sum().backward()` and on a two-layer `LayerNorm` model?

<details><summary>answer</summary>(1) `(u.detach() * u)` hash-conses to `MUL(u.uop, u.uop)`, so pure-UOp `gradient()` computes `2*u` instead of `u` — you need an explicit `DETACH` stop-grad UOp. (2) Both `LayerNorm` layers' weights hash-cons to the exact same `EXPAND(CONST(1.0), (C,))` UOp, merging their gradients! Every trainable leaf needs a unique `BUFFER`.</details>

**11. (Hand-trace VJP)** Write the exact backward rules for: (a) `y = pad(x, [[1, 2]])`, (b) `y = relu(x)` at `x = 0.0`, and (c) `y = table[idx]` where `idx = [1, 1, 4]`.

<details><summary>answer</summary>(a) `dx = shrink(dy, [[1, 1 + x.shape[0]]])` (drops the padded slots). (b) Implement `relu(x)` as `where(x > 0, x, 0)` so `dx = where(x > 0, dy, 0)` gives `0.0` at `x = 0` (matching PyTorch, unlike tie-splitting `maximum(x, 0)` which gives `0.5`). (c) Scatter-add `dy` into `zeros_like(table)`: `dtable[1] = dy[0] + dy[1]` (duplicate indices **sum**, never overwrite!), `dtable[4] = dy[2]`.</details>
