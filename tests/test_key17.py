"""The key17 variant (doc/key17_design.md) and the dangling-end check.

* skey_pack / skey_unpack: a bijection between canonical 17-slot working
  keys (nibbles 0..11) and 63-bit stored keys;
* Held-Karp on random graphs whose ordering needs exactly 17 slots;
* G_n: key17 agrees with key16 on orderings both can run (counts and
  per-step state counts);
* the dangling-end check: on and off give the same counts, and with
  pruning on the same per-step tables.
"""
import random
import re

import pytest

from hamiltonian.claude import ham_dp_c as m
from hamiltonian.claude.ham_ordering import best_bfs_order, build_graph

from .test_dp_correctness import RAM, hk  # noqa: F401  (fixture)


@pytest.fixture
def key17():
    m.set_c_variant("key17")
    try:
        yield m._get_lib()
    finally:
        m.set_c_variant_auto()


def _split(w):
    return w & ((1 << 64) - 1), w >> 64


def test_pack_triples_exhaustive(key17):
    lib, ffi = key17
    lo, hi = ffi.new("uint64_t*"), ffi.new("uint64_t*")
    codes = set()
    for t in range(5):
        for a in range(12):
            for b in range(12):
                for c in range(12):
                    w = (a | b << 4 | c << 8) << (12 * t)
                    s = lib.skey_pack_test(*_split(w))
                    assert s < 1 << 63
                    codes.add((t, s))
                    lib.skey_unpack_test(s, lo, hi)
                    assert (int(hi[0]) << 64 | int(lo[0])) == w
    assert len(codes) == 5 * 1728
    assert lib.skey_pack_test(0, 0) == 0


def test_pack_random_roundtrip(key17):
    lib, ffi = key17
    lo, hi = ffi.new("uint64_t*"), ffi.new("uint64_t*")
    rnd = random.Random(17)
    seen = {}
    for _ in range(200_000):
        nib = [rnd.randrange(12) for _ in range(17)]
        w = sum(v << (4 * i) for i, v in enumerate(nib))
        s = lib.skey_pack_test(*_split(w))
        assert s < 1 << 63
        assert seen.setdefault(s, w) == w            # injective
        lib.skey_unpack_test(s, lo, hi)
        assert (int(hi[0]) << 64 | int(lo[0])) == w


def test_width_17_random_graphs(hk):  # noqa: F811
    """Random graphs whose identity order needs exactly 17 slots: the
    automatic choice (key17) must agree with Held-Karp, prune on and off,
    dangling check on and off."""
    rnd = random.Random(17)
    done = 0
    while done < 3:
        n = rnd.randint(18, 19)
        adj = {v: set() for v in range(1, n + 1)}
        path = list(range(1, n + 1)); rnd.shuffle(path)
        for a, b in zip(path, path[1:]):
            adj[a].add(b); adj[b].add(a)
        for v in range(1, n + 1):
            for w in range(v + 1, n + 1):
                if rnd.random() < (0.25 if (v <= 17 < w) else 0.06):
                    adj[v].add(w); adj[w].add(v)
        adjl = {v: sorted(a) for v, a in adj.items()}
        order = list(range(1, n + 1))
        if m.in_step_width(order, adjl) != 17:
            continue
        if max(sum(1 for w in adjl[v] if w < v) for v in adjl) > 16:
            continue                                  # MAX_NBACK
        ref = hk(n, adjl)
        for prune in ("drop", "none"):
            for dc in (True, False):
                assert m.count_hamiltonian_paths_sm(n, order, adjl, ram_bytes=RAM,
                                                    prune=prune, dangling_check=dc) == ref
        assert m._C_VARIANT == "key17"
        done += 1


_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s", re.M)


def _states(capfd, *a, **kw):
    """Count and the per-step states_out column of the verbose log."""
    capfd.readouterr()
    r = m.count_hamiltonian_paths_sm(*a, verbose=True, **kw)
    err = capfd.readouterr().err
    return r, [int(g[6]) for g in _ROW.findall(err)]


@pytest.mark.parametrize("n", [40, 44])
def test_key17_matches_key16(capfd, n):
    adj = build_graph(n)
    order = best_bfs_order(adj, n)
    assert m.in_step_width(order, adj) <= 16
    m.set_c_variant("key16")
    try:
        r16, s16 = _states(capfd, n, order, adj, ram_bytes=RAM, count_cycles=True)
        m.set_c_variant("key17")
        r17, s17 = _states(capfd, n, order, adj, ram_bytes=RAM, count_cycles=True)
    finally:
        m.set_c_variant_auto()
    assert r16 == r17
    assert s16 == s17 and len(s16) == n


@pytest.mark.parametrize("n", [40, 46])
def test_dangling_check(capfd, n):
    adj = build_graph(n)
    order = best_bfs_order(adj, n)
    on, s_on = _states(capfd, n, order, adj, ram_bytes=RAM)
    off, s_off = _states(capfd, n, order, adj, ram_bytes=RAM, dangling_check=False)
    assert on == off
    assert s_on == s_off            # prune (D) drops the same states, later
    on_np, s_on_np = _states(capfd, n, order, adj, ram_bytes=RAM, prune="none")
    off_np, s_off_np = _states(capfd, n, order, adj, ram_bytes=RAM, prune="none",
                               dangling_check=False)
    assert on_np == off_np == on
    assert all(a <= b for a, b in zip(s_on_np, s_off_np))
    assert sum(s_on_np) < sum(s_off_np)            # the check does something


def test_key17_crt():
    """Wrapped counts (emulated small words) are recovered by the CRT replay
    from packed snapshots, as in key16."""
    n = 40
    adj = build_graph(n)
    order = best_bfs_order(adj, n)
    ref = m.count_hamiltonian_paths_sm(n, order, adj, ram_bytes=RAM, count_cycles=True)
    m.set_c_variant("key17")
    try:
        for bits in (12, 20):
            assert m.count_hamiltonian_paths_sm(n, order, adj, ram_bytes=RAM, count_cycles=True,
                                                _word_bits=bits) == ref
    finally:
        m.set_c_variant_auto()
