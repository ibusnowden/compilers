"""Week 1 (lecture 1.3): the untyped lambda calculus, built on YOUR UOps.

Required interface (tests/week01/test_lambda.py):
  parse(src) -> UOp        "\\x y. x" or "λx y. x"; application is juxtaposition; parens group
  app(f, x) -> UOp
  normalize(t, max_steps=10_000) -> UOp   normal-order (leftmost-outermost) reduction
  church(n) -> UOp, unchurch(t) -> int    unchurch(t) must call normalize(t) internally
  class NonTerminating(Exception)

Notes:
  * Use de Bruijn indices: then alpha-equivalent terms are the same hash-consed node.
  * Normal-order reduction is top-down (leftmost-outermost), NOT bottom-up like `graph_rewrite`.
    Write a dedicated normal-order driver (reusing UOp, shift, and subst).
"""
class NonTerminating(Exception):
  pass
