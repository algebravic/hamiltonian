"""Memory budget from available memory (doc/Designs/memory_budget_design.md)."""
import subprocess
import sys

import pytest

from hamiltonian.claude.ham_dp_c import _effective_ram

G = 1 << 30


def test_total_policy_unchanged():
    assert _effective_ram(16 * G, 7 * G, "total") == (16 * G, 12 * G)


def test_available_policy_m3_example():
    ram, B = _effective_ram(16 * G, int(7.4 * G), "available")
    assert B == int(7.4 * G) - int(7.4 * G) // 10     # 6.66 GB
    assert ram == B + 4 * G


def test_available_margin_clamped_capped_floored():
    # large machine: margin capped at 4 GiB
    assert _effective_ram(768 * G, 740 * G, "available")[1] == 736 * G
    # small: margin at least 0.5 GiB
    assert _effective_ram(16 * G, 2 * G, "available")[1] == int(1.5 * G)
    # never more than total - 1 GiB, never less than 1 GiB
    assert _effective_ram(16 * G, 40 * G, "available")[1] == 15 * G
    assert _effective_ram(16 * G, G // 4, "available") == (5 * G, 1 * G)
    # small machine where total - 4 GiB would be 0: capped at total - 1 GiB
    assert _effective_ram(int(3.8 * G), int(3.5 * G), "available")[1] == int(3.8 * G) - G


def test_unknown_available_falls_back():
    assert _effective_ram(16 * G, None, "available") == (16 * G, 12 * G)


def test_bad_policy():
    with pytest.raises(ValueError):
        _effective_ram(16 * G, 8 * G, "free")


@pytest.mark.parametrize("policy", ["available", "total"])
def test_count_and_report(policy):
    out = subprocess.run([sys.executable, "-m", "hamiltonian.claude.ham_count", "40",
                          "--memory-budget", policy], capture_output=True, text=True, check=True)
    text = out.stdout + out.stderr
    assert f"(--memory-budget {policy})" in text
    assert "ham_paths=39550" in text
