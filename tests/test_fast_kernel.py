"""Fast key primitives (doc/fast_transition_design.md): agreement with the
reference versions, and identical DP tables step by step."""
import os
import subprocess
import sys

import pytest

from hamiltonian.claude import ham_dp_c


def _lib():
    lib, ffi = ham_dp_c._get_lib()
    if not hasattr(lib, "sm_kernel_selftest"):
        pytest.skip("C variant without the fast kernel")
    return lib, ffi


@pytest.fixture(params=["key16", "key17"])
def variant(request):
    ham_dp_c.set_c_variant(request.param)
    try:
        yield request.param
    finally:
        ham_dp_c.set_c_variant_auto()


def test_primitives_exhaustive(variant):
    lib, ffi = _lib()
    checked = ffi.new("uint64_t *")
    # every key of <= 7 slots over nibbles {interior, bare, labels 1..5}, plus random keys
    assert lib.sm_kernel_selftest(7, 5, 12345, 2_000_000, checked) == 0
    assert checked[0] > 1_000_000
    # all 13 label values, short keys
    assert lib.sm_kernel_selftest(5, 13, 1, 0, checked) == 0


def _run(n, kernel, prune, variant=None):
    env = dict(os.environ, HAM_SM_CKSUM="1")
    cmd = [sys.executable, "-m", "hamiltonian.claude.ham_count", str(n), "--sort-merge",
           "--prune", prune, "--sm-kernel", kernel]
    if variant:
        cmd += ["--dp-variant", variant]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    text = out.stdout + out.stderr
    ck = [l for l in text.splitlines() if l.startswith("[cksum]")]
    res = [l for l in text.splitlines() if l.startswith("n=")]
    return ck, res


@pytest.mark.parametrize("n,prune", [(34, "none"), (40, "drop"), (45, "none"), (45, "drop")])
def test_tables_identical(n, prune):
    _lib()
    ck_f, res_f = _run(n, "fast", prune)
    ck_r, res_r = _run(n, "ref", prune)
    assert ck_f and ck_f == ck_r
    assert res_f[-1].split("ham_paths=")[1] == res_r[-1].split("ham_paths=")[1]


@pytest.mark.parametrize("n,prune", [(34, "none"), (45, "drop")])
def test_tables_identical_key17(n, prune):
    """The fast primitives in the 17-slot build (doc/Designs/key17_fast_kernel_design.md)."""
    ck_f, res_f = _run(n, "fast", prune, "key17")
    ck_r, res_r = _run(n, "ref", prune, "key17")
    assert ck_f and ck_f == ck_r
    assert res_f[-1].split("ham_paths=")[1] == res_r[-1].split("ham_paths=")[1]
