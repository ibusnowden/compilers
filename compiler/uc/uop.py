"""Week 1: UOps, patterns, rewriting.  Start here.

Required interface (tests/week01/test_uop.py):

  Ops                      an Enum of operations (at least CONST, VAR, ADD, MUL, ... -- you choose the rest)
  UOp(op, dtype, src, arg) hash-consed and immutable: equal arguments give the *same object*
    .op .dtype .src .arg
    ._cache                WeakValueDictionary used for hash-consing (inspected by leak test)
    UOp.const(dtype, value)
    .toposort() -> list[UOp]       sources before users, each node once, no recursion limit
  UPat(op=None, dtype=None, src=None, name=None, arg=None)
    UPat.var(name)                 matches anything and binds it; repeated names must match the *same* UOp (`is`)
  PatternMatcher([(UPat, fn), ...])   fn(**bindings) -> UOp | None
  graph_rewrite(sink, pm) -> UOp      bottom-up, to a fixed point, memoized

Design notes (docs/week01/lecture.md, docs/v1-design.md):
  * The hash-cons table must be a weak-value dictionary (`UOp._cache`), or every UOp ever made lives forever.
  * Key f32 floats by their canonical 32-bit IEEE bits (`struct.pack("<f", ...)` after canonicalizing NaN),
    while storing the numeric value in `.arg`: 0.0 and -0.0 are different constants; nan is one constant.
  * Keep `src` a tuple; keep `arg` hashable.
  * `test_uop.py` constructs `UOp(Ops.VAR, dtypes.i32, (), (0, 10, "x"))` (i.e. `(lo, hi, name)`).
  * Give stateful/distinct nodes (`VAR`, `RANGE`, `BUFFER`) unique IDs/names in `arg` so distinct statements never merge.
"""
from __future__ import annotations
from enum import Enum, auto

class Ops(Enum):
  CONST = auto()
  # ... add yours

class UOp:
  def __new__(cls, op, dtype, src=(), arg=None):
    raise NotImplementedError

class UPat:
  pass

class PatternMatcher:
  pass

def graph_rewrite(sink, pm):
  raise NotImplementedError
