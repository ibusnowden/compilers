"""Week 3: linearized UOps -> C source.  Compile with `clang -O2 -fwrapv -shared -fPIC -lm`.

Notes:
  * Include `<stdbool.h>`, `<stdint.h>`, `<math.h>`.
  * Render `INT32_MIN` as `(-2147483647 - 1)` (not `-2147483648`).
  * Render f32 literals with `f` suffix (or hex float) so expressions stay in float32.
  * Propagate NaN on f32 `max`/`min` (raw `fmaxf`/`fminf` drops NaN!).
"""
