"""Parser and balance metrics of hamiltonian.claude.run_plots."""
from hamiltonian.claude.run_plots import balance, parse_log, random_shard_estimate, summarize

LOG = """\
# sort-merge: variant=key16 prune=drop worker_cap=auto dangling_check=on
  [inst] introduce: si=0M  0ms
  [inst]   shard_sim: P=2 S=1000 out_key=1.400 out_hash=1.010 gen_key=1.500 gen_hash=1.020
  [inst]   ram_merge: mode=a1 T=2 K=2 K_file=0 G=65536KB Bf=256KB C=0MB R=0.00GB R_small=0.00GB R_file=0.00GB budget=1.0GB pred_peak=0.00GB maxrss_lifetime=1.50GB merge=0ms copy=0ms
  [inst] step=0 nb=2 ext=0 n_runs=2
  [inst]   compute: max=300ms mean=200ms  flush: max=60ms mean=40ms
  [inst]   merge_runs(seq): total=0ms max=0ms  par_merge: 10ms
  [inst]   edges=900 states=500
  [inst]   runs: total=2 spilled=0 (0.00GB)  resident_runs=0.00GB  spill_limit=1.00GB  dir=-
  [inst]     w0      100ms /     20ms /      0ms /  0 / 0K
  [inst]     w1      300ms /     60ms /      0ms /  0 / 0K  out=600 pruned=50
  [prune] step=0 states=500 dropped_raw=100
  0       1   1       2      0       1000       500     400.0     400.0  {1}   [sm]
n= 3 pw= 1 dp=0.4s ham_paths=2
"""


def test_parse_and_balance(tmp_path):
    p = tmp_path / "log.txt"
    p.write_text(LOG)
    (r,) = parse_log(str(p))
    s = r.steps[0]
    assert s.w_compute == [100.0, 300.0] and s.w_flush == [20.0, 60.0]
    assert s.merge_mode == "a1" and s.merge_T == 2
    assert s.w_out == [600] and balance(s)["lam_out"] is None   # mixed formats: counts ignored
    assert s.sim == {"P": 2, "S": 1000, "out_key": 1.4, "out_hash": 1.01,
                     "gen_key": 1.5, "gen_hash": 1.02}
    b = balance(s)
    assert b["mean"] == 240 and b["max"] == 360 and b["loss_ms"] == 120
    assert abs(b["lam_c"] - 1.5) < 1e-12
    est = random_shard_estimate(s, 2)       # mu = 1 output/state, 2^nb = 4
    assert est is not None and 1 < est < 1.2
    sm = summarize(r)
    assert abs(sm["sim_out_key"] - 1.4) < 1e-12
    assert sm["workers"] == 2 and abs(sm["imbalance_loss_s"] - 0.12) < 1e-12


def test_worker_counts(tmp_path):
    p = tmp_path / "log.txt"
    p.write_text(LOG.replace("0 / 0K\n  [inst]     w1", "0 / 0K  out=300 pruned=50\n  [inst]     w1"))
    (r,) = parse_log(str(p))
    s = r.steps[0]
    assert s.w_out == [300, 600] and s.w_pruned == [50, 50]
    b = balance(s)
    assert abs(b["lam_out"] - 600 / 450) < 1e-12
    assert abs(b["lam_gen"] - 650 / 500) < 1e-12
