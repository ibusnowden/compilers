"""Regression tests for reference/oracle.py and reference/torch_shim/."""
import pathlib, sys
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
import oracle  # noqa: E402


def test_oracle_rejects_ragged_lists():
  for bad in ("[1 [2]]", "[1 [2 3]]", "[[1 2] [3]]"):
    with pytest.raises(oracle.CompileError):
      oracle.run(f"%x = {bad}\n%t = assert true\n")


def test_oracle_rejects_bad_assertclose_kwargs():
  with pytest.raises(oracle.CompileError):
    oracle.run("%t = assertclose 1.0 1.0 atol=foo\n")
  with pytest.raises(oracle.CompileError):
    oracle.run("%x = add 0.01 0.01\n%t = assertclose 1.0 1.0 atol=%x\n")
  with pytest.raises(oracle.CompileError):
    oracle.run("%t = assertclose 1.0 1.0 atol=-1.0\n")


def test_oracle_rejects_list_for_scalar_static_int():
  for src in (
    "%v = var [0 99] [10 20]\n%t = prove true\n",
    "%r = range [4]\n%t = assert true\n",
    "%r = reduce [1 2 3] op=add pop=[1 2]\n%t = assert true\n",
    "%x = index [1 2 3] [0 1]\n%t = assert %x 1\n",
  ):
    with pytest.raises(oracle.CompileError):
      oracle.run(src)


def test_oracle_rejects_bad_movement_args_and_duplicate_end_range():
  for src in (
    "%x = expand 1 -3\n%t = assert true\n",
    "%x = expand 1\n%t = assert true\n",
    "%x = reshape [5]\n%t = assert true\n",
    "%x = pad [1 2] [1 1]\n%t = assert true\n",
    "%b = buffer i32 4\n%i = range 4\n%s = store %b %i 1\n%e = end %s %i %i\n%t = assert (load %e 0) 1\n",
    "%e = shrink [1 2] [[0 0]]\n%r = reduce %e op=max pop=1\n%t = assert true\n",
    "%x = add 1 2 op=3\n",
    "%x = reduce op=add [1 2]\n",
  ):
    with pytest.raises(oracle.CompileError):
      oracle.run(src)


def test_oracle_positive_exponent_and_leading_directives():
  d = oracle.run("# expect: pass\n%x = 1e+2\n# expect: compile-error\n%t = assert %x 100.0\n")
  assert d["expect"] == "pass"


def test_oracle_prove_with_var_buffer():
  oracle.run("%b = buffer i32 4\n%i = var 0 3\n%b1 = store %b %i 7\n%t = prove (cmpeq (load %b1 %i) 7)\n")


def test_torch_shim_fixes():
  pytest.importorskip("torch")
  # Load torch_shim cleanly via subprocess or isolated path check
  sys.path.insert(0, str(ROOT / "compiler"))
  sys.path.insert(0, str(ROOT / "reference" / "torch_shim"))
  from uc import Tensor, dtypes, optim, sync
  from uc.nn.state import get_state_dict

  # 0-d scalar shape
  s = Tensor(3.5)
  assert s.shape == () and s.ndim == 0 and s.tolist() == 3.5

  # C remainder %
  x = np.array([-7, -3, 0, 3, 7], dtype=np.int32)
  assert np.array_equal((Tensor(x) % 4).numpy(), np.fmod(x, 4))

  # int / int rejected on both sides
  with pytest.raises(TypeError):
    _ = Tensor([1, 2]) / 2
  with pytest.raises(TypeError):
    _ = 2 / Tensor([1, 2])

  # i32 sum preserves i32 dtype
  assert Tensor([1, 2, 3]).sum().dtype == dtypes.i32

  # tuple indexing containing a Tensor
  a = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
  idx = Tensor([3, 1], dtype=dtypes.i32)
  assert np.array_equal(a[:, idx].numpy(), np.arange(12, dtype=np.float32).reshape(3, 4)[:, [3, 1]])

  # negative pad rejected
  with pytest.raises(ValueError):
    Tensor([1.0, 2.0]).pad(((-1, 0),))

  # optimizer lr mutation and empty params
  p = Tensor([1.0, 2.0], requires_grad=True)
  opt = optim.AdamW([p], lr=1e-2)
  opt.lr = 1e-3
  assert opt.lr == 1e-3 and opt.o.param_groups[0]["lr"] == 1e-3
  optim.SGD([], lr=1e-2).step()

  # cyclic get_state_dict does not recurse infinitely
  class Cycle:
    def __init__(self):
      self.w = p
      self.self_ref = self
  assert "w" in get_state_dict(Cycle())
  sync("CPU")
