#!/usr/bin/env python3
"""
tune_params.py — Empirical parameter tuner for ham_dp_c.py

Applies the Aiken et al. PACT '08 pyramid search to the SM_ buffer-size
parameters that control memory-hierarchy utilisation.

Usage:
    uv run tune-params [--quick] [--output FILE]
    python -m hamiltonian.claude.tune_params [--quick] [--output FILE]

  --quick           shorter sweeps (~15 s instead of ~60 s)
  --output FILE     write the machine YAML to FILE (read by ham_count
                    --machine-yaml FILE); FILE must not be a directory
  --probe-only      only the cache-geometry probe, merged into FILE
                    (default ./machine.yaml)
  --bandwidth       only the bandwidth probe; writes bandwidth_<host>.yaml
                    beside FILE, or to --bandwidth-output

Key insight from the paper: optimal buffer sizes for software-managed
memory hierarchies lie NEAR THE CAPACITY BOUNDARY of the relevant cache
level, and the search space is SMOOTH (unlike hardware-cache tiling where
conflict misses create high-frequency oscillations).

Parameters tuned, grouped by the memory level they govern:
  A. SM_RBUF_SIZE      L2   write-combining buffers in the radix scatter pass
  B. SM_BB_BUF         L1   block read-ahead in the K-way merge
  C. SM_EXT_STREAM_BUF SLC  per-stream read buffer for ext (SSD-backed) merge
  D. SM_WORKER_CAP     DRAM per-worker flush-buffer size   (analytical)
  E. SM_NTHREADS       CPU  parallel worker count           (measured)
"""

import argparse, cffi, math, os, platform, re
import struct, subprocess, sys, tempfile, time


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tune-params", description=__doc__.split("\n\n")[0])
    ap.add_argument('--quick',  action='store_true', help='shorter sweeps')
    ap.add_argument('--output', default=None, metavar='FILE',
                    help='write the machine YAML to FILE (for ham_count --machine-yaml).  '
                         'FILE must not be a directory and its directory must exist.  '
                         'Without --output only the report is printed.')
    ap.add_argument('--no-probe',   action='store_true',
                    help='skip src/C/cacheprobe (cache geometry measurement)')
    ap.add_argument('--probe-only', action='store_true',
                    help='only run cacheprobe and merge its keys into the YAML file given by '
                         '--output (default ./machine.yaml), keeping its other keys')
    ap.add_argument('--bandwidth', action='store_true',
                    help='only run "cacheprobe --bandwidth" (transfer rates per cache level, '
                         'doc/bandwidth_probe_method.md) and write bandwidth_<host>.yaml in the '
                         'directory of --output (or the current directory), or to '
                         '--bandwidth-output; the machine YAML is not changed')
    ap.add_argument('--bandwidth-output', default=None, metavar='FILE',
                    help='with --bandwidth: write the bandwidth YAML to FILE')
    return ap


def _check_output(path, what="--output"):
    """Return path as a Path, or exit if it is a directory or its directory is missing."""
    import pathlib
    p = pathlib.Path(path).expanduser()
    if p.is_dir():
        sys.exit(f"tune-params: {what} {p} is a directory; give the file to write "
                 f"(for example {p / 'machine.yaml'})")
    if not p.parent.is_dir():
        sys.exit(f"tune-params: {what} {p}: directory {p.parent} does not exist")
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Cache geometry probe (src/C/cacheprobe.c)
# ─────────────────────────────────────────────────────────────────────────────
def _no_alias_dumper():
    """yaml Dumper that writes repeated objects out in full (no &id/*id)."""
    import yaml as _y
    class _D(_y.SafeDumper):
        def ignore_aliases(self, data):
            return True
    return _D


def run_cacheprobe(quick=False):
    """Compile and run src/C/cacheprobe.c; return machine.yaml keys.

    OS-reported values are used where present; measured ways/sets fill gaps.
    Every level records where its numbers came from ('os', 'measured',
    'os+measured').  The raw probe output is kept under _cacheprobe.
    """
    import pathlib, yaml as _y
    src = pathlib.Path(__file__).resolve().parents[2] / "src" / "C" / "cacheprobe.c"
    if not src.exists():
        print(f"  cacheprobe: {src} not found; skipped")
        return {}
    exe = pathlib.Path(tempfile.mkdtemp()) / "cacheprobe"
    cc = "gcc-15" if subprocess.run(["which", "gcc-15"], capture_output=True).returncode == 0 else "cc"
    r = subprocess.run([cc, "-O2", "-pthread", "-o", str(exe), str(src), "-lm"],
                       capture_output=True, text=True)
    if r.returncode:
        print("  cacheprobe: compile failed:\n" + r.stderr); return {}
    print("  Running cacheprobe" + (" (quick)" if quick else "") + " ...", flush=True)
    r = subprocess.run([str(exe)] + (["--quick"] if quick else []),
                       capture_output=True, text=True)
    if r.returncode:
        print("  cacheprobe failed:\n" + r.stderr); return {}
    raw = _y.safe_load(r.stdout)["cacheprobe"]
    osd, ms = raw.get("os", {}), raw.get("measured", {})
    cache = {}
    for lvl in ("L1d", "L2", "L3"):
        o = dict(osd.get(lvl) or {})
        ent = {k: v for k, v in o.items() if isinstance(v, int) and v > 0}
        src_ = "os" if ent else "none"
        m = ms.get(lvl) or {}
        mw = m.get("ways", -1)
        if "ways" not in ent and isinstance(mw, int) and mw > 0:
            ent["ways"] = mw; src_ = "os+measured" if src_ == "os" else "measured"
            ent["ways_confidence"] = m.get("confidence")
            if lvl == "L1d" and m.get("sets", -1) > 0 and "sets" not in ent:
                ent["sets"] = m["sets"]
        elif isinstance(mw, int) and mw > 0:
            ent["measured_ways"] = mw            # kept beside the OS value;
            ent["measured_confidence"] = m.get("confidence")   # OS value is used
        ent["source"] = src_
        cache[lvl] = ent
    out = {
        "_cache": cache,
        "_page_bytes": raw.get("page_bytes"),
        "_coherence_bytes": ms.get("coherence_bytes"),
        "_dczva_bytes": ms.get("dczva_bytes"),
        "_dtlb_knees_pages": ms.get("dtlb_knees_pages"),
        "_latency_knees_bytes": ms.get("latency_knees_bytes"),
        "_cacheprobe": raw,
    }
    for lvl, ent in cache.items():
        print(f"    {lvl}: {ent}")
    print(f"    coherence granularity: {out['_coherence_bytes']} B; "
          f"page {out['_page_bytes']} B; DC ZVA {out['_dczva_bytes']}")
    return out

def run_bandwidth(quick=False, out=None, out_dir=None):
    """Compile src/C/cacheprobe.c and run its --bandwidth mode; write the YAML
    to bandwidth_<host>.yaml and return its path."""
    import pathlib, socket
    src = pathlib.Path(__file__).resolve().parents[2] / "src" / "C" / "cacheprobe.c"
    exe = pathlib.Path(tempfile.mkdtemp()) / "cacheprobe"
    cc = "gcc-15" if subprocess.run(["which", "gcc-15"], capture_output=True).returncode == 0 else "cc"
    # -fno-builtin: the copy/write loops must not become memcpy/memset calls.
    # -march=native on x86 enables AVX2 (32-byte vectors); AArch64 uses NEON.
    flags = ["-O2", "-fno-builtin", "-pthread"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-march=native")
    r = subprocess.run([cc] + flags + ["-o", str(exe), str(src), "-lm"],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit("cacheprobe: compile failed:\n" + r.stderr)
    print("Running cacheprobe --bandwidth" + (" --quick" if quick else "") +
          " (a few minutes; progress on stderr) ...", flush=True)
    r = subprocess.run([str(exe), "--bandwidth"] + (["--quick"] if quick else []),
                       stdout=subprocess.PIPE, text=True)
    if r.returncode:
        sys.exit("cacheprobe --bandwidth failed")
    host = socket.gethostname().split(".")[0]
    if out is None:
        out = pathlib.Path(out_dir or pathlib.Path.cwd()) / f"bandwidth_{host}.yaml"
    out.write_text(f"# cacheprobe --bandwidth on {host}, {time.strftime('%Y-%m-%d %H:%M')}, "
                   f"cc={cc} {' '.join(flags)}\n" + r.stdout)
    print(f"Wrote {out}")
    return out

ENTRY = 16   # sizeof(SMEntry) = {u64 key; u64 val} in ham_dp_c.c

# ─────────────────────────────────────────────────────────────────────────────
# Compile benchmark library
# ─────────────────────────────────────────────────────────────────────────────
BENCH_C = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

typedef uint64_t u64;
/* Same layout as ham_dp_c.c's SMEntry */
typedef struct { u64 key, val; } SME;      /* 16 bytes */

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Sequential read bandwidth of n bytes; best of reps runs.                 */
double bw_read(const char *buf, size_t n, int reps) {
    volatile u64 sink = 0; double best = 0;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        const u64 *p = (const u64*)buf; u64 acc = 0;
        for (size_t i = 0; i < n/8; i++) acc ^= p[i];
        sink ^= acc;
        double bw = (double)n / (now_s()-t0);
        if (bw > best) best = bw;
    }
    (void)sink; return best;
}

/* RadixBuf scatter: 256-bucket scatter with rbuf_size-entry write buffers.
   Measures the flush phase of sm_radix_sort.  Returns entries/second.     */
double bench_rbuf(const char *src_raw, size_t n, char *dst_raw,
                  int rbuf_size, int n_buckets) {
    const SME *src = (const SME*)src_raw;
    SME       *dst = (SME*)dst_raw;
    SME    *slots  = (SME*)   malloc((size_t)n_buckets*rbuf_size*sizeof(SME));
    size_t *cnt    = (size_t*)calloc(n_buckets, sizeof(size_t));
    size_t *prefix = (size_t*)calloc(n_buckets, sizeof(size_t));
    if (!slots||!cnt||!prefix){free(slots);free(cnt);free(prefix);return 0;}
    for (size_t i=0; i<n; i++) cnt[(int)(src[i].key&(n_buckets-1))]++;
    size_t p=0;
    for (int b=0; b<n_buckets; b++){prefix[b]=p;p+=cnt[b];cnt[b]=0;}
    double t0 = now_s();
    for (size_t i=0; i<n; i++) {
        int b=(int)(src[i].key&(n_buckets-1)), ci=(int)cnt[b];
        slots[(size_t)b*rbuf_size+ci]=src[i]; ci++;
        if (ci==rbuf_size) {
            memcpy(dst+prefix[b], slots+(size_t)b*rbuf_size,
                   (size_t)rbuf_size*sizeof(SME));
            prefix[b]+=rbuf_size; ci=0;
        }
        cnt[b]=(size_t)ci;
    }
    for (int b=0;b<n_buckets;b++)
        if (cnt[b]) memcpy(dst+prefix[b],slots+(size_t)b*rbuf_size,
                           cnt[b]*sizeof(SME));
    double elapsed=now_s()-t0;
    free(slots);free(cnt);free(prefix);
    return (double)n/elapsed;
}

/* Simple heap */
typedef struct {u64 key; int s;} HE;
static void hsift(HE*h,int n,int i){
    for(;;){int m=i,l=2*i+1,r=2*i+2;
        if(l<n&&h[l].key<h[m].key)m=l;
        if(r<n&&h[r].key<h[m].key)m=r;
        if(m==i)break; HE t=h[i];h[i]=h[m];h[m]=t;i=m;}
}

/* Block-buffered K-way merge: K DRAM-resident sorted streams.
   Returns entries/second.                                                   */
typedef struct {
    const SME *base; size_t pos,len;
    SME *blk; int bpos,blen,bb;
} BS;

static void bfill(BS*s){
    size_t rem=s->len-s->pos;
    int n=(int)(rem<(size_t)s->bb?rem:(size_t)s->bb);
    memcpy(s->blk,s->base+s->pos,(size_t)n*sizeof(SME));
    s->pos+=n;s->bpos=0;s->blen=n;
}
static int bempty(BS*s){
    if(s->bpos<s->blen)return 0;
    if(s->pos>=s->len)return 1;
    bfill(s);return s->blen==0;
}

double bench_merge_bb(const char *data_raw, size_t stream_len, int K,
                      char *out_raw, int bb_buf) {
    const SME *data=(const SME*)data_raw;
    SME       *out =(SME*)out_raw;
    BS  *S=(BS*)  malloc((size_t)K*sizeof(BS));
    HE  *h=(HE*)  malloc((size_t)K*sizeof(HE));
    SME**bufs=(SME**)malloc((size_t)K*sizeof(SME*));
    for (int i=0;i<K;i++){
        bufs[i]=(SME*)malloc((size_t)bb_buf*sizeof(SME));
        S[i]=(BS){data+(size_t)i*stream_len,0,stream_len,bufs[i],0,0,bb_buf};
        bfill(&S[i]);
    }
    int hs=0;
    for(int i=0;i<K;i++) if(!bempty(&S[i])){h[hs].key=S[i].blk[S[i].bpos].key;h[hs].s=i;hs++;}
    for(int i=hs/2-1;i>=0;i--) hsift(h,hs,i);
    double t0=now_s();
    size_t op=0;
    while(hs>0){
        int s=h[0].s; out[op++]=S[s].blk[S[s].bpos++];
        if(!bempty(&S[s])){h[0].key=S[s].blk[S[s].bpos].key;hsift(h,hs,0);}
        else{h[0]=h[--hs];if(hs>0)hsift(h,hs,0);}
    }
    double elapsed=now_s()-t0;
    for(int i=0;i<K;i++) free(bufs[i]);
    free(S);free(h);free(bufs);
    return (double)(K*stream_len)/elapsed;
}

/* Parallel compute throughput: nt threads, each doing work_pp operations.  */
typedef struct {size_t n;int id;volatile u64*sink;double res;} TA;
static void*tw(void*arg){
    TA*a=(TA*)arg; u64 acc=(u64)a->id;
    for(size_t i=0;i<a->n;i++){acc^=acc>>17;acc*=0xbf58476d1ce4e5b9ULL;acc^=acc>>31;}
    a->sink[a->id]=acc; a->res=(double)a->n; return NULL;
}
void bench_threads(int max_threads, size_t work_pp, double *out) {
    volatile u64 *sink=(volatile u64*)calloc((size_t)max_threads,sizeof(u64));
    TA  *args=(TA*) malloc((size_t)max_threads*sizeof(TA));
    pthread_t*thr=(pthread_t*)malloc((size_t)max_threads*sizeof(pthread_t));
    for(int nt=1;nt<=max_threads;nt++){
        for(int i=0;i<nt;i++) args[i]=(TA){work_pp,i,sink,0};
        double t0=now_s();
        for(int i=0;i<nt;i++) pthread_create(&thr[i],NULL,tw,&args[i]);
        for(int i=0;i<nt;i++) pthread_join(thr[i],NULL);
        out[nt-1]=(double)(nt*work_pp)/(now_s()-t0);
    }
    free((void*)sink);free(args);free(thr);
}
"""


def main(argv=None) -> int:
    ARGS = _parser().parse_args(argv)
    QUICK = ARGS.quick
    import pathlib
    OUT = _check_output(ARGS.output) if ARGS.output else None
    if ARGS.bandwidth:
        bw_out = (_check_output(ARGS.bandwidth_output, "--bandwidth-output")
                  if ARGS.bandwidth_output else None)
        run_bandwidth(QUICK, bw_out, OUT.parent if OUT else pathlib.Path.cwd())
        return 0
    if ARGS.probe_only:
        import yaml as _yaml
        _yp = OUT or _check_output("machine.yaml")
        _old = {}
        if _yp.exists():
            with open(_yp) as _f: _old = _yaml.safe_load(_f) or {}
        _old.update(run_cacheprobe(QUICK))
        with open(_yp, "w") as _f:
            _yaml.dump(_old, _f, default_flow_style=False, sort_keys=True,
                       Dumper=_no_alias_dumper())
        print(f"Updated {_yp}")
        return 0

    print("Compiling benchmarks...", end=' ', flush=True)
    ffi = cffi.FFI()
    ffi.cdef("""
double bw_read    (const char*,size_t,int);
double bench_rbuf (const char*,size_t,char*,int,int);
double bench_merge_bb(const char*,size_t,int,char*,int);
void   bench_threads (int,size_t,double*);
""")
    _td = tempfile.mkdtemp()
    _cf = _td+'/bench.c'; _lf = _td+'/bench.so'
    with open(_cf,'w') as f: f.write(BENCH_C)
    _r = subprocess.run(['gcc','-O3','-march=native','-shared','-fPIC',
                         '-pthread','-o',_lf,_cf],capture_output=True,text=True)
    if _r.returncode:
        print("FAIL\n",_r.stderr); sys.exit(1)
    lib = ffi.dlopen(_lf)
    print("OK")

    # ─────────────────────────────────────────────────────────────────────────────
    # Hardware detection
    # ─────────────────────────────────────────────────────────────────────────────
    def _sysctl(key):
        try:
            r=subprocess.run(['sysctl','-n',key],capture_output=True,text=True)
            return int(r.stdout.strip())
        except: return None

    def _linux_cache(level, typ='Data'):
        base='/sys/devices/system/cpu/cpu0/cache'
        try:
            for idx in range(10):
                d=f'{base}/index{idx}'
                if not os.path.isdir(d): break
                t=open(f'{d}/type').read().strip()
                lv=int(open(f'{d}/level').read())
                if lv==level and(typ in t or t=='Unified'):
                    s=open(f'{d}/size').read().strip()
                    m={'K':1024,'M':1<<20,'G':1<<30}.get(s[-1],1)
                    return int(s[:-1])*m if s[-1].isalpha() else int(s)
        except: pass
        return None

    SYS = platform.system()
    if SYS=='Darwin':
        P_CORES = _sysctl('hw.perflevel0.physicalcpu') or os.cpu_count()//2
        E_CORES = _sysctl('hw.perflevel1.physicalcpu') or 0
        L1      = _sysctl('hw.perflevel0.l1dcachesize') or (192<<10)
        L2      = _sysctl('hw.perflevel0.l2cachesize')  or (4<<20)
        SLC     = _sysctl('hw.l3cachesize')              or (12<<20)
        RAM     = _sysctl('hw.memsize')                  or (16<<30)
        CPU     = subprocess.run(['sysctl','-n','machdep.cpu.brand_string'],
                                 capture_output=True,text=True).stdout.strip()
    else:
        P_CORES = os.cpu_count() or 4; E_CORES = 0
        L1  = _linux_cache(1) or (32<<10)
        L2  = _linux_cache(2) or (256<<10)
        SLC = _linux_cache(3) or _linux_cache(2) or (8<<20)
        try:
            with open('/proc/meminfo') as f:
                RAM=next(int(l.split()[1])*1024 for l in f if l.startswith('MemTotal'))
        except: RAM=8<<30
        try:
            with open('/proc/cpuinfo') as f:
                CPU=next(l.split(':')[1].strip() for l in f if 'model name' in l)
        except: CPU='unknown'

    print(f"\n{'='*62}")
    print("Stage 1: Hardware")
    print(f"{'='*62}")
    print(f"  CPU:    {CPU[:55]}")
    print(f"  Cores:  {P_CORES} P-cores  {E_CORES} E-cores")
    print(f"  Cache:  L1={L1>>10}KB  L2={L2>>10}KB  SLC={SLC>>20}MB")
    print(f"  RAM:    {RAM>>30}GB")

    # Cache sharing → per-thread shares (B2 in doc/cache_geometry_plan.md).
    # SMT siblings share L1/L2 on x86; a cluster shares L2 on Apple Silicon.
    def _cpu_list_len(text):
        n = 0
        for part in text.strip().split(","):
            if not part: continue
            a_, _, b_ = part.partition("-")
            n += (int(b_) - int(a_) + 1) if b_ else 1
        return n

    SHARE = {"l1": 1, "l2": 1, "l3": 1}
    LOGICAL = os.cpu_count() or 1
    if SYS == "Darwin":
        LOGICAL = P_CORES
        SHARE["l2"] = _sysctl('hw.perflevel0.cpusperl2') or P_CORES
        SHARE["l3"] = (_sysctl('hw.logicalcpu') or P_CORES)
    else:
        _cb = '/sys/devices/system/cpu/cpu0/cache'
        for _i in range(10):
            _d = f'{_cb}/index{_i}'
            if not os.path.isdir(_d): break
            try:
                _lv = int(open(f'{_d}/level').read())
                if _lv == 1 and 'Instruction' in open(f'{_d}/type').read(): continue
                SHARE[f'l{_lv}'] = _cpu_list_len(open(f'{_d}/shared_cpu_list').read())
            except Exception:
                pass

    def _share(size, sharers, nthreads=None):
        nt = nthreads or P_CORES
        if sharers <= 1: return size
        k = max(1, min(sharers, -(-nt * sharers // LOGICAL)))
        return size // k

    L1_T = _share(L1, SHARE["l1"])
    L2_T = _share(L2, SHARE["l2"])
    print(f"  Sharing: L1 by {SHARE['l1']}, L2 by {SHARE['l2']}, L3 by {SHARE['l3']} logical CPUs")
    print(f"  Per-thread shares with {P_CORES} threads: L1={L1_T>>10}KB  L2={L2_T>>10}KB")

    # Empirical bandwidth sweep to locate cache boundaries
    def bw_sweep():
        sizes, sz = [], 4096
        cap = min(64<<20, RAM//8)
        while sz <= cap: sizes.append(sz); sz=int(sz*1.5)
        if QUICK: sizes=[s for s in sizes if s<=(32<<20)]
        reps = 2 if QUICK else 4
        ba   = bytearray(max(sizes))
        buf  = ffi.from_buffer(ba)
        return [(sz, lib.bw_read(buf, sz, reps)/1e9) for sz in sizes]

    print("\n  Bandwidth sweep...", end=' ', flush=True)
    bw = bw_sweep(); print("done")

    def _bw_at(lo, hi):
        v=[b for s,b in bw if lo<=s<=hi]; return max(v) if v else 0

    BW_L1   = _bw_at(0,       L1*2)
    BW_L2   = _bw_at(L1*2,    L2*2)
    BW_SLC  = _bw_at(L2*2,    SLC*2)
    BW_DRAM = _bw_at(SLC*2,   RAM//2) or bw[-1][1]
    print(f"  Bandwidth: L1={BW_L1:.0f}  L2={BW_L2:.0f}  "
          f"SLC={BW_SLC:.0f}  DRAM={BW_DRAM:.0f}  GB/s")

    # Helper: allocate aligned benchmark buffers
    def _buf(n_entries):
        return ffi.new(f'char[{n_entries*ENTRY}]')

    def _fill_keys(buf, n):
        """Fill buf with SME entries with pseudo-random keys."""
        view = ffi.buffer(buf, n*ENTRY)
        ba = memoryview(view).cast('B')
        for i in range(n):
            k = ((i*1234567891011)^(i>>7)) & 0xFFFFFFFFFFFFFFFF
            struct.pack_into('<QQ', ba, i*ENTRY, k, i)

    def _fill_sorted_streams(buf, stream_len, K):
        """Fill K sorted streams with interleaved keys."""
        view = ffi.buffer(buf, K*stream_len*ENTRY)
        ba = memoryview(view).cast('B')
        for k in range(K):
            for i in range(stream_len):
                struct.pack_into('<QQ', ba, (k*stream_len+i)*ENTRY, K*i+k, 0)

    def _measure(fn, reps):
        """Return best throughput over reps runs."""
        best = 0
        for _ in range(reps):
            v = fn()
            if v > best: best = v
        return best

    REPS = 2 if QUICK else 3

    # ─────────────────────────────────────────────────────────────────────────────
    # Group A: SM_RBUF_SIZE
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("Stage 2a: SM_RBUF_SIZE  (radix scatter write-combining)")
    print(f"{'='*62}")
    print("  Constraint: 256 × SM_RBUF_SIZE × 16B ≤ per-thread L2 share")
    print("  Paper: best value near capacity boundary → fill L2")

    N_A = max(2_000_000, min(10_000_000, L2*8//ENTRY))
    if QUICK: N_A = min(N_A, 2_000_000)
    src_A = _buf(N_A); dst_A = _buf(N_A)
    _fill_keys(src_A, N_A)
    # warm up
    lib.bench_rbuf(src_A, N_A, dst_A, 32, 256)

    cands_A = []
    v=8
    while v*256*ENTRY <= L2*2: cands_A.append(v); v*=2

    print(f"\n  N={N_A//1_000_000}M entries, 256 buckets, L2={L2>>10}KB")
    print(f"  {'RBUF':>6}  {'pool KB':>8}  {'in L2':>6}  {'Mentry/s':>10}  {'GB/s':>6}")

    res_A = []
    for val in cands_A:
        pool_kb = val*256*ENTRY/1024
        fits    = pool_kb <= L2_T/1024
        t = _measure(lambda v=val: lib.bench_rbuf(src_A,N_A,dst_A,v,256), REPS)
        res_A.append((val, t))
        mk = ' ←' if len(res_A)>1 and t>max(r[1] for r in res_A[:-1]) else ''
        print(f"  {val:>6}  {pool_kb:>8.0f}  {'yes' if fits else 'no':>6}  "
              f"{t/1e6:>10.1f}  {t*ENTRY/1e9:>6.2f}{mk}")

    in_l2_A = [(v,t) for v,t in res_A if v*256*ENTRY<=L2_T]
    rec_A = max(in_l2_A, key=lambda r:r[1])[0] if in_l2_A else res_A[0][0]
    print(f"\n  → Recommended SM_RBUF_SIZE = {rec_A}")

    # ─────────────────────────────────────────────────────────────────────────────
    # Group B: SM_BB_BUF
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("Stage 2b: SM_BB_BUF  (block read-ahead in K-way merge)")
    print(f"{'='*62}")
    print("  Constraint: P × SM_BB_BUF × 16B ≤ per-thread L1 share")
    print("  Optimal: fill L1 (Aiken capacity-boundary principle).")
    print()
    print("  SM_BB_BUF is computed analytically, not measured.")
    print("  The benchmark for this parameter is unreliable: it runs after the")
    print("  radix benchmark which warms the cache, making small buffers appear")
    print("  equivalent to large ones when the streams are still SLC-resident.")
    print("  Empirically, 40% performance differences have been observed between")
    print("  values that the benchmark rated identically.")
    print()

    # Analytical formula: largest power-of-2 such that K × buf × ENTRY ≤ L1
    # K = rec_D (P-cores, already determined)
    _bb_raw = L1_T // (P_CORES * ENTRY)       # max entries in this thread's L1 share; K = P_CORES streams
    rec_B = 1
    while rec_B * 2 <= _bb_raw: rec_B *= 2   # round down to power-of-2
    rec_B = max(16, min(rec_B, 4096))         # clamp: floor 16, ceil 4096

    print(f"  L1 share={L1_T>>10}KB  K={P_CORES} streams  ENTRY={ENTRY}B")
    print(f"  Max pool: L1share / (K × {ENTRY}) = {L1_T>>10}KB / ({P_CORES}×{ENTRY}) "
          f"= {_bb_raw} entries → rounded to {rec_B}")
    print(f"  Pool size: {P_CORES} × {rec_B} × {ENTRY} = {P_CORES*rec_B*ENTRY//1024}KB "
          f"({'< L1 share ✓' if P_CORES*rec_B*ENTRY <= L1_T else '> L1 share ✗'})")

    # Verification benchmark (informational only — does not change rec_B)
    print()
    print("  Verification benchmark (informational; does not override formula):")
    K_B = P_CORES
    stream_B = max(200_000, min(1_000_000, SLC*2//(K_B*ENTRY)))
    if QUICK: stream_B = min(stream_B, 200_000)
    src_B = _buf(K_B*stream_B); out_B = _buf(K_B*stream_B)
    _fill_sorted_streams(src_B, stream_B, K_B)
    # Flush caches by touching a large unrelated array before measuring
    _flush_arr = _buf(min(SLC*4, 64<<20))
    _flush_view = ffi.buffer(_flush_arr, min(SLC*4, 64<<20))
    _dummy = bytes(_flush_view[:64])  # force allocation
    del _flush_arr

    base_B = _measure(lambda: lib.bench_merge_bb(src_B,stream_B,K_B,out_B,1), 2)
    print(f"  {'BB_BUF':>6}  {'pool KB':>7}  {'in L1':>6}  {'Mentry/s':>10}  {'speedup':>8}")
    for val in [16, 32, 64, 128, 256, rec_B]:
        val = min(val, 4096)
        pool_kb = val*K_B*ENTRY/1024
        fits    = val*K_B*ENTRY <= L1
        t = _measure(lambda v=val: lib.bench_merge_bb(src_B,stream_B,K_B,out_B,v), 2)
        mk = ' ← formula' if val == rec_B else ''
        print(f"  {val:>6}  {pool_kb:>7.1f}  {'yes' if fits else 'no':>6}  "
              f"{t/1e6:>10.1f}  {t/base_B:>7.1f}x{mk}")

    print(f"\n  → Recommended SM_BB_BUF = {rec_B}  (analytical: L1share / (P × {ENTRY}), pow2)"      f"  SM_BB_KSTACK = {max(rec_B, 32)}")

    # ─────────────────────────────────────────────────────────────────────────────
    # Group C: SM_EXT_STREAM_BUF
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("Stage 2c: SM_EXT_STREAM_BUF  (ext K-way merge stream buffer)")
    print(f"{'='*62}")
    print("  Constraint: K_total × buf_bytes ≤ SLC")
    print("  Paper: best value near SLC capacity boundary.")
    print("  NOTE: the optimal value depends on K_total (= P × n_runs_per_worker),")
    print("  which varies per step.  We derive a formula and a fixed fallback.")

    K_cases  = [6,12,24,48] if not QUICK else [6,24]
    buf_vals = []
    v=256
    while v*max(K_cases)*ENTRY <= SLC*3: buf_vals.append(v); v*=2

    print(f"\n  SLC={SLC>>20}MB. Testing K={K_cases} × buf_size:")
    print(f"  {'K':>4}  {'buf':>6}  {'total MB':>9}  {'SLC%':>6}  {'Mentry/s':>10}")

    ratios = []
    for K in K_cases:
        stream_C = max(100_000, SLC//(K*ENTRY)*3)
        if QUICK: stream_C=max(100_000, stream_C//2)
        src_C = _buf(K*stream_C); out_C = _buf(K*stream_C)
        _fill_sorted_streams(src_C, stream_C, K)
        best_buf, best_t = 1, 0
        for buf in buf_vals:
            total_mb = K*buf*ENTRY/(1<<20)
            slc_pct  = K*buf*ENTRY/SLC*100
            t = _measure(lambda b=buf: lib.bench_merge_bb(src_C,stream_C,K,out_C,b), REPS)
            mk=''
            if t > best_t: best_t=t; best_buf=buf; mk=' ←'
            print(f"  {K:>4}  {buf:>6}  {total_mb:>9.1f}  "
                  f"{slc_pct:>5.0f}%  {t/1e6:>10.1f}{mk}")
        formula = SLC//(K*ENTRY)
        ratio   = best_buf/formula
        ratios.append(ratio)
        print(f"       best={best_buf}, formula(SLC/K/24)={formula}, ratio={ratio:.2f}")

    mean_ratio = sum(ratios)/len(ratios)
    print(f"\n  Mean ratio empirical/formula = {mean_ratio:.2f}")
    adj = f" × {mean_ratio:.1f}" if abs(mean_ratio-1)>0.2 else ""
    print(f"  Dynamic formula: SM_EXT_STREAM_BUF = SLC_bytes{adj} / (K_total × {ENTRY})")

    # Fixed fallback for small K (early steps with few runs)
    rec_C = max(256, int(SLC * mean_ratio / (6 * ENTRY)))
    rec_C = 2**round(math.log2(rec_C))
    print(f"  Fixed fallback (K≤6): {rec_C} entries  "
          f"= {rec_C*ENTRY//1024}KB each, {6*rec_C*ENTRY//1024}KB total")
    print(f"\n  → Recommended SM_EXT_STREAM_BUF (fixed) = {rec_C}")
    print(f"  → Dynamic formula: SLC_bytes / (P × n_runs × {ENTRY})")

    # ─────────────────────────────────────────────────────────────────────────────
    # Group D: SM_NTHREADS
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("Stage 2d: SM_NTHREADS  (parallel worker count)")
    print(f"{'='*62}")
    print("  NTHREADS is not a buffer-size tunable — it has a hardware-defined")
    print("  right answer: the P-core count.  We use OS-reported P_CORES as the")
    print("  primary value and run the benchmark only to verify and report scaling.")
    print("  The efficiency threshold is intentionally NOT used to override P_CORES")
    print("  because short benchmark runs are too noisy (scheduling jitter, thermal")
    print("  state, E-core interference) to reliably distinguish 2 from 4 threads.")

    # Cap benchmark at 32 threads: enough to see scaling behaviour on any machine,
    # avoids multi-minute runs on 192-core servers, and prevents index overflow.
    # P_CORES may exceed this on large Linux boxes (e.g. 96 or 192 cores).
    bench_cap = 32
    max_t = min(P_CORES + E_CORES, bench_cap)
    wpp   = 5_000_000 if not QUICK else 1_000_000
    # Run benchmark 3 times and take the best to reduce jitter
    tputs = ffi.new(f'double[{max_t}]')
    best_tputs = [0.0] * max_t
    for _run in range(3 if not QUICK else 2):
        lib.bench_threads(max_t, wpp, tputs)
        for i in range(max_t):
            if tputs[i] > best_tputs[i]: best_tputs[i] = tputs[i]

    print(f"\n  {'threads':>8}  {'Mops/s':>8}  {'speedup':>8}  {'efficiency':>10}")
    base_t = best_tputs[0]
    for nt in range(1, max_t+1):
        t   = best_tputs[nt-1]
        sp  = t/base_t
        eff = sp/nt*100
        is_p = (nt <= P_CORES)
        mk  = ' (P-core)' if is_p else ' (E-core)'
        print(f"  {nt:>8}  {t/1e6:>8.1f}  {sp:>8.2f}x  {eff:>9.0f}%{mk}")
    if P_CORES > max_t:
        print(f"  (benchmark capped at {max_t} threads; {P_CORES} P-cores detected)")

    # Primary recommendation: all P-cores.
    # Only reduce if the benchmark (within bench_cap) shows the throughput
    # curve has already peaked — i.e. NUMA effects or hyperthreading overhead
    # dominate before we reach bench_cap.
    best_bench = max(range(max_t), key=lambda i: best_tputs[i]) + 1  # 1-indexed
    # Extrapolate: if scaling is still positive at bench_cap, assume all P-cores
    # are useful (common on large workstations and servers with good NUMA locality).
    still_scaling = (best_bench == max_t)
    rec_D = P_CORES
    if not still_scaling and best_bench < min(P_CORES, max_t):
        # Throughput peaked before the benchmark ceiling — real saturation
        print(f"\n  ⚠  Throughput peaked at {best_bench} threads (before cap of {max_t}).")
        print(f"     This may indicate NUMA effects or SMT overhead.")
        print(f"     Using P_CORES={P_CORES}; override SM_NTHREADS in machine.yaml if needed.")
    print(f"\n  OS-reported P-cores: {P_CORES}  E-cores: {E_CORES}")
    print(f"  Benchmark peak (within {max_t}): {best_bench} threads"
          + ("  (still scaling at cap)" if still_scaling else ""))
    print(f"  → Recommended SM_NTHREADS = {rec_D}  (= P_CORES, hardware-defined)")

    # ─────────────────────────────────────────────────────────────────────────────
    # Group E: SM_WORKER_CAP  (analytical)
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("Stage 2e: SM_WORKER_CAP  (per-worker flush buffer, analytical)")
    print(f"{'='*62}")

    OS_MARGIN = 4<<30
    # Leave RAM for curr + nxt (≈ 40% of RAM for typical large step)
    # Worker bufs = P × 2 × CAP × 16B
    avail = RAM - OS_MARGIN - int(0.4*RAM)
    cap_max = avail // (rec_D * 2 * ENTRY)
    cap_p2  = 1
    while cap_p2*2 <= cap_max: cap_p2 *= 2
    cap_p2  = max(4<<20, min(256<<20, cap_p2))  # clamp [4M, 256M] entries

    print(f"\n  RAM={RAM>>30}GB, P={rec_D}, OS+margin={OS_MARGIN>>30}GB")
    print(f"  Budget for worker bufs ≈ {avail>>30}GB")
    print(f"\n  {'CAP (M)':>8}  {'bufs GB':>8}  {'runs/w@1B':>10}  {'fits RAM':>9}")
    for cm in [4,8,16,32,64]:
        cap  = cm<<20
        bg   = rec_D*2*cap*ENTRY/(1<<30)
        runs = math.ceil(1_000_000_000/(rec_D*cap))
        fits = bg + OS_MARGIN/(1<<30) + RAM*0.4/(1<<30) <= RAM/(1<<30)
        mk   = ' ←' if cap==cap_p2 else ''
        print(f"  {cm:>8}  {bg:>8.1f}  {runs:>10}  {'yes' if fits else 'no':>9}{mk}")

    print(f"\n  → Recommended SM_WORKER_CAP = {cap_p2>>20}M entries "
          f"({cap_p2*ENTRY>>20}MB per buffer)")

    # ─────────────────────────────────────────────────────────────────────────────
    # Summary
    # ─────────────────────────────────────────────────────────────────────────────
    rec = {
        'SM_NTHREADS':       rec_D,
        'SM_WORKER_CAP_M':   cap_p2>>20,
        'SM_RBUF_SIZE':      rec_A,
        'SM_BB_BUF':         rec_B,
        'SM_BB_KSTACK':      max(rec_B, 32),
        'SM_EXT_STREAM_BUF': rec_C,
        'SM_SLC_BYTES_MB':   SLC>>20,
    }

    print(f"\n{'='*62}")
    print("Stage 3: Recommendations")
    print(f"{'='*62}")
    print(f"""
  /* Tuned for: {CPU[:50]} */
  /* RAM: {RAM>>30}GB  L1:{L1>>10}KB  L2:{L2>>10}KB  SLC:{SLC>>20}MB */

  #define SM_NTHREADS        {rec['SM_NTHREADS']}
  #define SM_WORKER_CAP      ({rec['SM_WORKER_CAP_M']} * 1024 * 1024)
  #define SM_RBUF_SIZE       {rec['SM_RBUF_SIZE']}
  #define SM_BB_BUF          {rec['SM_BB_BUF']}
  #define SM_BB_KSTACK       {rec['SM_BB_KSTACK']}
  /* Fixed fallback; dynamic formula: SLC_bytes / (P*n_runs*16) */
  #define SM_EXT_STREAM_BUF  {rec['SM_EXT_STREAM_BUF']}
  #define SM_SLC_BYTES       ({SLC})   /* {SLC>>20}MB */
""")

    DEFS = [
        ('SM_NTHREADS',     6),
        ('SM_WORKER_CAP_M', 32),
        ('SM_RBUF_SIZE',    32),
        ('SM_BB_BUF',       32),
        ('SM_EXT_STREAM_BUF', 16384),
        ('SM_SLC_BYTES_MB', 12),
    ]
    print("  Changes from ham_dp_c.py defaults:")
    changed = False
    for name, default in DEFS:
        key   = name.replace('_CAP_M','_CAP').replace('_BYTES_MB','_BYTES')
        new   = rec.get(name) or rec.get(name+'_M')
        if new != default:
            changed = True
            print(f"    {name:<22}: {default} → {new}")
    if not changed:
        print("    (defaults are already optimal for this machine)")

    # ─────────────────────────────────────────────────────────────────────────────
    # Patch file
    # ─────────────────────────────────────────────────────────────────────────────
    PROBE = {}
    if ARGS.output and not ARGS.no_probe:
        print(f"\n{'='*62}")
        print("Stage 4: cache geometry probe (src/C/cacheprobe.c)")
        print(f"{'='*62}")
        PROBE = run_cacheprobe(QUICK)

    if ARGS.output:
        # Write the machine YAML to the file given by --output.
        import pathlib, yaml as _yaml
        yaml_path = OUT
        yaml_data = {
            # Tuning constants: written by tune_params.py, read by _derive_build_constants.
            # All SM_ values are passed to gcc via -D flags; none are hardcoded in C.
            "SM_NTHREADS":         rec_D,
            "SM_WORKER_CAP":       cap_p2,            # entries (not MB)
            "SM_RBUF_SIZE":        rec_A,
            "SM_BB_BUF":           rec_B,
            "SM_BB_KSTACK":        max(rec_B, 32),
            "SM_EXT_STREAM_BUF":   rec_C,
            "SM_SLC_BYTES":        SLC,               # bytes
            "SM_PAR_MERGE_THRESH": 50_000_000,
            "SM_STEAL_FACTOR":     32,
            # Hardware info (informational; not used by build)
            "_cpu":    CPU[:60],
            "_ram_gb": RAM >> 30,
            "_l1_kb":  L1  >> 10,
            "_l2_kb":  L2  >> 10,
            "_slc_mb": SLC >> 20,
            "_share":  {"l1": SHARE["l1"], "l2": SHARE["l2"], "l3": SHARE["l3"],
                        "logical": LOGICAL},
        }
        if PROBE:
            yaml_data.update(PROBE)
        with open(yaml_path, "w") as _f:
            _yaml.dump(yaml_data, _f, default_flow_style=False, sort_keys=True,
                       Dumper=_no_alias_dumper())
        print(f"\n" + "="*62)
        print(f"Wrote {yaml_path}")
        print("="*62)
        for k, v in yaml_data.items():
            if not k.startswith("_"):
                print(f"  {k:<24} = {v}")
        print()
        print(f"  Use it with: ham_count ... --machine-yaml {yaml_path}")
        print("  (a file named machine.yaml in the current directory is also found")
        print("  without the flag).  No C source is patched.")

    print("\nDone.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
