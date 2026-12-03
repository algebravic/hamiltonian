/* cacheprobe.c — report and measure cache geometry for ham_dp_c tuning.
 *
 * Prints YAML on stdout.  Two parts:
 *   os:        what the OS reports (Linux sysfs, macOS sysctl)
 *   measured:  what timing experiments show
 *
 * Measurements (all user-space, no root):
 *   coherence  Two threads on different cores increment counters d bytes
 *              apart.  Throughput collapses while both counters share a
 *              coherence unit; the granularity is the smallest d at which
 *              throughput recovers.  Catches 128 B adjacent-line pairing.
 *   l1         Pointer chase over k lines spaced S = 2^j bytes apart, in
 *              random cyclic order.  If S is a multiple of the L1 way size
 *              W all k lines fall in one set, and latency jumps when
 *              k > ways.  L1 is virtually indexed within the page, so
 *              virtual strides are exact.  Gives ways, W, sets = W / line.
 *   l2         Minimal "thrashing set" by group testing (after Vila, Koepf,
 *              Morales, IEEE S&P 2019).  Candidates are lines with equal
 *              page offset; a set thrashes if chasing it repeatedly runs
 *              at below-L2 speed.  For LRU-like replacement the minimal
 *              thrashing set has ways + 1 lines.  Repeated for several
 *              targets; reports the mode and the fraction agreeing.  With
 *              non-LRU replacement the answer can be fuzzy: low confidence
 *              is reported as such, never rounded to a guess.
 *   latency    Random chase over working sets 16 KiB .. 1 GiB (bounded by
 *              RAM/8); knees where latency rises by > 1.5x.
 *   dtlb       Chase one line per page over k pages; knees give TLB reach.
 *   dczva      AArch64 only: DC ZVA block size from DCZID_EL0.
 *
 * --bandwidth (instead of the measurements above): transfer rates.  For
 *   each kernel (read, write, write_nt, copy, memcpy, rmw, scatter256,
 *   kmerge), thread count T and per-thread working set W, T threads run the
 *   kernel over private buffers; reports aggregate GB/s curves and one
 *   plateau per cache level (doc/bandwidth_probe_method.md).
 *
 * Usage: cacheprobe [--quick] [--skip-l2] | cacheprobe --bandwidth [--quick]
 * Build: cc -O2 -fno-builtin -pthread -o cacheprobe cacheprobe.c -lm
 * Caveat: in a VM the coherence and L2 experiments can fail; they then
 *         print null rather than a guess.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/mman.h>
#ifdef __APPLE__
#  include <sys/sysctl.h>
#  include <pthread/qos.h>
#endif
#ifdef __linux__
#  include <sched.h>
#endif

#ifndef MAP_ANONYMOUS
#  define MAP_ANONYMOUS MAP_ANON
#endif

static int QUICK = 0;

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rnd(void) {
    uint64_t x = rng_state; x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

static void *big_alloc(size_t bytes) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    memset(p, 1, bytes);                       /* fault in */
    return p;
}

static void pin_to(int cpu) {
#ifdef __linux__
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof s, &s);
#elif defined(__APPLE__)
    (void)cpu;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  /* prefer P-cores */
#else
    (void)cpu;
#endif
}

/* ── pointer chase: link addrs[0..k) into one random cycle, return ns/load ─ */
static void link_cycle(char **addrs, int k) {
    for (int i = k - 1; i > 0; i--) {          /* Fisher–Yates */
        int j = (int)(rnd() % (uint64_t)(i + 1));
        char *t = addrs[i]; addrs[i] = addrs[j]; addrs[j] = t;
    }
    for (int i = 0; i < k; i++) *(char **)addrs[i] = addrs[(i + 1) % k];
}

static volatile uintptr_t sink;
static double chase(char *start, long loads) {
    char *p = start;
    for (long i = 0; i < 1000; i++) p = *(char **)p;   /* warm */
    double t0 = now_ns();
    for (long i = 0; i < loads; i++) p = *(char **)p;
    double t1 = now_ns();
    sink = (uintptr_t)p;
    return (t1 - t0) / loads;
}

static double chase_best(char *start, long loads, int reps) {
    double best = 1e30;
    for (int r = 0; r < reps; r++) { double v = chase(start, loads); if (v < best) best = v; }
    return best;
}

/* ── OS-reported geometry ─────────────────────────────────────────────── */
typedef struct { long size, line, ways, sets, shared_by; } CacheLvl;
static CacheLvl os_l[4];                       /* 1 = L1d, 2 = L2, 3 = L3 */
static long page_bytes, line_os = 64, ncpu_logical = 1;

#ifdef __linux__
static long read_long(const char *path) {
    FILE *f = fopen(path, "r"); if (!f) return -1;
    char buf[128]; long v = -1;
    if (fgets(buf, sizeof buf, f)) {
        char *e; v = strtol(buf, &e, 10);
        if (*e == 'K') v <<= 10; else if (*e == 'M') v <<= 20; else if (*e == 'G') v <<= 30;
        if (e == buf) v = -1;
    }
    fclose(f); return v;
}
static long count_cpu_list(const char *path) {
    FILE *f = fopen(path, "r"); if (!f) return -1;
    char buf[4096]; long n = 0;
    if (fgets(buf, sizeof buf, f)) {
        char *s = buf;
        while (*s && *s != '\n') {
            long a = strtol(s, &s, 10), b = a;
            if (*s == '-') b = strtol(s + 1, &s, 10);
            n += b - a + 1;
            if (*s == ',') s++;
        }
    }
    fclose(f); return n;
}
static int first_non_sibling_cpu(void) {
    /* first CPU not sharing cpu0's L2 (i.e. a different physical core) */
    char path[256];
    for (int idx = 0; idx < 10; idx++) {
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu0/cache/index%d/level", idx);
        if (read_long(path) == 2) {
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu0/cache/index%d/shared_cpu_list", idx);
            FILE *f = fopen(path, "r"); if (!f) break;
            char buf[4096]; int used[4096] = {0};
            if (fgets(buf, sizeof buf, f)) {
                char *s = buf;
                while (*s && *s != '\n') {
                    long a = strtol(s, &s, 10), b = a;
                    if (*s == '-') b = strtol(s + 1, &s, 10);
                    for (long c = a; c <= b && c < 4096; c++) used[c] = 1;
                    if (*s == ',') s++;
                }
            }
            fclose(f);
            for (int c = 1; c < ncpu_logical && c < 4096; c++) if (!used[c]) return c;
            break;
        }
    }
    return ncpu_logical > 1 ? 1 : 0;
}
static void os_geometry(void) {
    char path[256];
    for (int idx = 0; idx < 10; idx++) {
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu0/cache/index%d/level", idx);
        long lv = read_long(path); if (lv < 0) break;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu0/cache/index%d/type", idx);
        FILE *f = fopen(path, "r"); char t[32] = "";
        if (f) { if (!fgets(t, sizeof t, f)) t[0] = 0; fclose(f); }
        if (lv == 1 && strncmp(t, "Data", 4)) continue;
        if (lv < 1 || lv > 3) continue;
        CacheLvl *c = &os_l[lv];
#define RD(field, name) snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu0/cache/index%d/" name, idx); c->field = read_long(path)
        RD(size, "size"); RD(line, "coherency_line_size");
        RD(ways, "ways_of_associativity"); RD(sets, "number_of_sets");
#undef RD
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu0/cache/index%d/shared_cpu_list", idx);
        c->shared_by = count_cpu_list(path);
        if (c->line > 0) line_os = c->line;
    }
}
#elif defined(__APPLE__)
static long sysctl_long(const char *name) {
    int64_t v = 0; size_t len = sizeof v;
    if (sysctlbyname(name, &v, &len, NULL, 0) != 0) return -1;
    if (len == 4) return (long)*(int32_t *)&v;
    return (long)v;
}
static int first_non_sibling_cpu(void) { return 1; }
static void os_geometry(void) {
    long l1 = sysctl_long("hw.perflevel0.l1dcachesize");
    if (l1 < 0) l1 = sysctl_long("hw.l1dcachesize");
    long l2 = sysctl_long("hw.perflevel0.l2cachesize");
    if (l2 < 0) l2 = sysctl_long("hw.l2cachesize");
    long cl = sysctl_long("hw.cachelinesize");
    long per = sysctl_long("hw.perflevel0.cpusperl2");
    if (cl > 0) line_os = cl;
    os_l[1] = (CacheLvl){ l1, cl, -1, -1, 1 };
    os_l[2] = (CacheLvl){ l2, cl, -1, -1, per };
    os_l[3] = (CacheLvl){ sysctl_long("hw.l3cachesize"), cl, -1, -1, sysctl_long("hw.logicalcpu") };
}
#else
static int first_non_sibling_cpu(void) { return 1; }
static void os_geometry(void) {}
#endif

/* ── 1. coherence granularity ─────────────────────────────────────────── */
typedef struct { volatile uint64_t *ctr; long iters; int cpu; volatile int *go; double ns; } CohArg;
static void *coh_thread(void *a_) {
    CohArg *a = (CohArg *)a_;
    pin_to(a->cpu);
    while (!*a->go) ;
    double t0 = now_ns();
    for (long i = 0; i < a->iters; i++) (*a->ctr)++;
    a->ns = now_ns() - t0;
    return NULL;
}
static void measure_coherence(int other_cpu, int *gran, double curve[10], int dvals[10], int *nd) {
    char *buf = big_alloc(1 << 16);
    char *base = (char *)(((uintptr_t)buf + 4095) & ~(uintptr_t)4095);
    long iters = QUICK ? 5000000 : 20000000;
    int ds[] = { 8, 16, 32, 64, 128, 256, 512, 1024 };
    int n = 8;
    for (int i = 0; i < n; i++) {
        double best = 0;
        for (int r = 0; r < 3; r++) {
            volatile int go = 0;
            CohArg A = { (volatile uint64_t *)base, iters, 0, &go, 0 };
            CohArg B = { (volatile uint64_t *)(base + ds[i]), iters, other_cpu, &go, 0 };
            *A.ctr = 0; *B.ctr = 0;
            pthread_t ta, tb;
            pthread_create(&ta, NULL, coh_thread, &A);
            pthread_create(&tb, NULL, coh_thread, &B);
            go = 1;
            pthread_join(ta, NULL); pthread_join(tb, NULL);
            double ns = A.ns > B.ns ? A.ns : B.ns;
            double mops = 2.0 * iters / ns * 1e3;
            if (mops > best) best = mops;
        }
        curve[i] = best; dvals[i] = ds[i];
    }
    *nd = n;
    /* granularity = smallest d such that every d' >= d runs at >= 70 % of
       the widest separation (a lone fast point below a slow one, e.g. two
       counters in one 8-byte word handled by store forwarding, is ignored) */
    double ref = curve[n - 1];
    *gran = ds[n - 1];
    for (int i = n - 1; i >= 0 && curve[i] >= 0.7 * ref; i--) *gran = ds[i];
    /* No slowdown even with both counters in one line: the two threads did
       not run concurrently on distinct cores (VM, SMT siblings, scheduler);
       the experiment says nothing.                                         */
    if (*gran == ds[0]) *gran = -1;
    munmap(buf, 1 << 16);
}

/* ── 2. L1 ways / way size ───────────────────────────────────────────── */
static void measure_l1(long *ways_out, long *way_bytes_out, double *conf,
                       int kstar_out[], int *ns_out) {
    const int KMAX = 40;
    size_t region = (size_t)KMAX << 18;               /* up to stride 256 KiB */
    char *buf = big_alloc(region + 4096);
    char *base = (char *)(((uintptr_t)buf + 4095) & ~(uintptr_t)4095);
    long loads = QUICK ? 2000000 : 8000000;
    int kstar[10]; int ns = 0;
    char *addrs[64];
    for (int j = 10; j <= 18 && ns < 10; j++, ns++) {     /* S = 1 KiB .. 256 KiB */
        size_t S = (size_t)1 << j;
        double lat1 = 0; kstar[ns] = KMAX + 1;
        for (int k = 1; k <= KMAX; k++) {
            if ((size_t)k * S > region) break;
            for (int i = 0; i < k; i++) addrs[i] = base + (size_t)i * S;
            link_cycle(addrs, k);
            double lat = chase_best(addrs[0], loads, 3);
            if (k == 1) lat1 = lat;
            else if (lat > 1.5 * lat1) { kstar[ns] = k; break; }
        }
    }
    /* The first stride S at which k* stops falling (k*(S) == k*(2S)) is the
       L1 way size W, and ways = k*(S) - 1.  At still larger strides other
       set-associative structures (the dTLB, indexed by page number) can
       start to conflict and lower k* again, so the *first* plateau is used. */
    long ways = -1, W = -1; int plen = 0;
    for (int i = 0; i + 1 < ns; i++)
        if (kstar[i] <= KMAX && kstar[i] == kstar[i + 1]) {
            ways = kstar[i] - 1; W = 1L << (10 + i);
            plen = 1;
            while (i + plen < ns && kstar[i + plen] == kstar[i]) plen++;
            break;
        }
    /* Sanity: before the plateau k* must not rise again with the stride
       (it does when the L1 index is not a function of the virtual address,
       e.g. with 4 KiB guest pages over a 16 KiB-indexed L1 in a VM), and a
       direct-mapped L1 is implausible.  Either way: report nothing.      */
    if (ways >= 0) {
        int ip = 0; while ((1L << (10 + ip)) != W) ip++;
        for (int i = 0; i < ip; i++) if (kstar[i + 1] > kstar[i]) ways = -1;
        if (ways < 2) ways = -1;
        if (ways < 0) W = -1;
    }
    *ways_out = ways; *way_bytes_out = W;
    *conf = ways < 0 ? 0.0 : (plen >= 3 ? 1.0 : 0.7);
    for (int i = 0; i < ns; i++) kstar_out[i] = kstar[i];
    *ns_out = ns;
    munmap(buf, region + 4096);
}

/* ── 3. L2 ways by minimal thrashing set ─────────────────────────────── */
static char *l2_pool[16384];
static double lat_l2_hit, lat_l2_miss;

static double set_latency(char **set, int k, long loads) {
    char *tmp[16384];
    memcpy(tmp, set, (size_t)k * sizeof *tmp);
    link_cycle(tmp, k);
    return chase_best(tmp[0], loads, 2);
}
/* A set "thrashes" (in L2) if chasing it is slower than chasing the same
   pages at *spread* line offsets by more than
       (L2 hit - L1 hit) + (below-L2 - L2 hit) / 2.
   Same pages means the same dTLB behaviour, so the comparison isolates
   the cache.  The first term allows for the L1 conflicts every
   same-offset set has (all candidates share an L1 set); the second is
   half the cost of an L2 miss.                                          */
static double lat_l1_hit, thrash_margin;
static int thrashes(char **set, int k) {
    if (k < 2) return 0;
    long loads = (long)k * (QUICK ? 20 : 50);
    if (loads < 100000) loads = 100000;
    double lat = set_latency(set, k, loads);
    static char *spread[16384];
    long pg = page_bytes, lines = pg / 64;
    for (int i = 0; i < k; i++) {
        uintptr_t a = (uintptr_t)set[i], base = a & ~(uintptr_t)(pg - 1);
        long off = (long)((a - base) / 64);
        long o2 = (off + 1 + (long)((uint64_t)i * 67 % (uint64_t)(lines - 1))) % lines;
        spread[i] = (char *)(base + (uintptr_t)o2 * 64);
    }
    double ref = set_latency(spread, k, loads);
    return lat - ref > thrash_margin;
}

static int reduce_set(char **S, int n) {
    /* group testing with up to 34 groups, then a linear pass */
    /* Adaptive group testing: try to drop one of g groups; start with
       halves and refine (g doubles, up to 64 > ways + 1 for any cache we
       expect) whenever no group can be dropped.                         */
    int g = 2;
    for (;;) {
        if (n <= g || n <= 2) break;
        int removed = 0;
        for (int gi = 0; gi < g && !removed; gi++) {
            int lo = (int)((long)n * gi / g), hi = (int)((long)n * (gi + 1) / g);
            char *tmp[16384]; int m = 0;
            for (int i = 0; i < n; i++) if (i < lo || i >= hi) tmp[m++] = S[i];
            if (thrashes(tmp, m)) { memcpy(S, tmp, (size_t)m * sizeof *S); n = m; removed = 1; }
        }
        if (!removed) { if (g >= 64) break; g *= 2; }
    }
    for (int i = 0; i < n; ) {
        char *tmp[16384]; int m = 0;
        for (int j = 0; j < n; j++) if (j != i) tmp[m++] = S[j];
        if (thrashes(tmp, m)) { memcpy(S, tmp, (size_t)m * sizeof *S); n = m; }
        else i++;
    }
    return n;
}

static void measure_l2(long l1_bytes, long l2_bytes, long *ways_out, double *conf,
                       int *ntargets, int sizes[], double *hit, double *miss) {
    long pg = page_bytes;
    /* Calibrate: L2-hit latency = random chase over 4 x L1 (fits L2);
       below-L2 latency = chase over 8 x L2.                              */
    {
        size_t a = (size_t)(4 * l1_bytes), b = (size_t)(2 * l2_bytes);
        if (b > ((size_t)1 << 30)) b = (size_t)1 << 30;
        char *buf = big_alloc(b);
        int k = (int)(a / 64); char **ad = malloc((size_t)(b / 64) * sizeof *ad);
        for (int i = 0; i < k; i++) ad[i] = buf + (size_t)i * 64;
        link_cycle(ad, k); lat_l2_hit = chase_best(ad[0], 2000000, 3);
        k = (int)(b / 64);
        for (int i = 0; i < k; i++) ad[i] = buf + (size_t)i * 64;
        link_cycle(ad, k); lat_l2_miss = chase_best(ad[0], 2000000, 3);
        ad[0] = buf; *(char **)buf = buf; lat_l1_hit = chase_best(buf, 2000000, 3);
        free(ad); munmap(buf, b);
    }
    *hit = lat_l2_hit; *miss = lat_l2_miss;
    thrash_margin = (lat_l2_hit - lat_l1_hit) + 0.5 * (lat_l2_miss - lat_l2_hit);
    if (!(lat_l2_miss > 2.0 * lat_l2_hit)) { *ways_out = -1; *conf = 0; *ntargets = 0; return; }

    int N = QUICK ? 4096 : 8192;
    size_t bytes = (size_t)N * pg;
    if (bytes > ((size_t)1 << 30)) { N = (int)(((size_t)1 << 30) / pg); bytes = (size_t)N * pg; }
    char *buf = big_alloc(bytes + pg);
    int T = QUICK ? 5 : 11, got = 0;
    for (int t = 0; t < T; t++) {
        long off = (long)((rnd() % (uint64_t)(pg / 64)) * 64);  /* page offset */
        int n = 0;
        for (int i = 0; i < N; i++) l2_pool[n++] = buf + (size_t)i * pg + off;
        if (!thrashes(l2_pool, n)) continue;
        int m = reduce_set(l2_pool, n);
        sizes[got++] = m;
    }
    *ntargets = got;
    munmap(buf, bytes + pg);
    if (!got) { *ways_out = -1; *conf = 0; return; }
    int best = -1, bestc = 0;
    for (int i = 0; i < got; i++) {
        int c = 0; for (int j = 0; j < got; j++) c += sizes[j] == sizes[i];
        if (c > bestc) { bestc = c; best = sizes[i]; }
    }
    *ways_out = best - 1; *conf = (double)bestc / got;
    /* A minimal thrashing set much larger than any plausible associativity
       means the experiment did not isolate one L2 set (hashed or adaptive
       indexing, non-random physical pages, or a VM): report nothing.      */
    if (best > 65) { *ways_out = -1; *conf = 0; }
}

/* ── 4. latency curve ────────────────────────────────────────────────── */
static int measure_latency(size_t max_bytes, size_t sz[], double lat[]) {
    int n = 0;
    char *buf = big_alloc(max_bytes);
    size_t nl = max_bytes / 64;
    char **ad = malloc(nl * sizeof *ad);
    for (size_t s = (size_t)16 << 10; s <= max_bytes; s *= 2) {
        int k = (int)(s / 64);
        /* one line per 64 B, random order over the whole working set */
        for (int i = 0; i < k; i++) ad[i] = buf + (size_t)i * 64;
        link_cycle(ad, k);
        long loads = QUICK ? 1000000 : 4000000;
        sz[n] = s; lat[n] = chase_best(ad[0], loads, 2); n++;
    }
    free(ad); munmap(buf, max_bytes);
    return n;
}

/* ── 5. dTLB reach ───────────────────────────────────────────────────── */
static int measure_dtlb(int maxpages, int pages[], double lat[]) {
    long pg = page_bytes; int n = 0;
    char *buf = big_alloc((size_t)maxpages * pg);
    char **ad = malloc((size_t)maxpages * sizeof *ad);
    for (int k = 8; k <= maxpages; k *= 2) {
        /* vary the line inside each page so the lines spread over cache sets */
        for (int i = 0; i < k; i++)
            ad[i] = buf + (size_t)i * pg + (size_t)((i * 67) % (pg / 64)) * 64;
        link_cycle(ad, k);
        pages[n] = k; lat[n] = chase_best(ad[0], QUICK ? 1000000 : 3000000, 2); n++;
    }
    free(ad); munmap(buf, (size_t)maxpages * pg);
    return n;
}

static long dczva_bytes(void) {
#if defined(__aarch64__)
    uint64_t v; __asm__ volatile("mrs %0, dczid_el0" : "=r"(v));
    if (v & 16) return 0;                       /* DZP: prohibited */
    return 4L << (v & 15);
#else
    return -1;
#endif
}

static long ram_bytes(void) {
#ifdef __APPLE__
    return sysctl_long("hw.memsize");
#else
    long p = sysconf(_SC_PHYS_PAGES), s = sysconf(_SC_PAGESIZE);
    return p > 0 && s > 0 ? p * s : (8L << 30);
#endif
}

static void print_lvl(const char *name, CacheLvl *c) {
    printf("    %s: {size: %ld, line: %ld, ways: %s%ld, sets: %s%ld, shared_by: %ld}\n",
           name, c->size, c->line, "", c->ways, "", c->sets, c->shared_by);
}
static void print_knees(const char *name, int n, const long xs[], const double ys[]) {
    printf("    %s: [", name); int first = 1;
    for (int i = 1; i < n; i++)
        if (ys[i] > 1.5 * ys[i - 1]) { printf("%s%ld", first ? "" : ", ", xs[i - 1]); first = 0; }
    printf("]\n");
}


/* ══════════════════════════════════════════════════════════════════════
   Bandwidth mode (--bandwidth; doc/bandwidth_probe_design.md,
   doc/bandwidth_probe_method.md)

   For each kernel, thread count T and per-thread working set W, every
   thread runs the kernel over its own private buffer(s) of W bytes.  The
   threads start together at a spin barrier; the time is from the release
   to the last thread finishing.  Reported: aggregate GB/s = bytes the
   kernel asks for (reads + writes, all threads) / time.  Hidden traffic
   (write-allocate reads, prefetch overshoot) is not counted.
   ══════════════════════════════════════════════════════════════════════ */
#include <stdatomic.h>

/* Native SIMD width: 32 B with AVX2 (build with -march=native on x86),
   16 B otherwise (NEON, SSE2).  A generic vector wider than the hardware is
   lowered through the stack by GCC on AArch64 and runs 3x slower. */
#if defined(__AVX2__)
#  define BW_VB 32
#else
#  define BW_VB 16
#endif
typedef uint64_t bwv __attribute__((vector_size(BW_VB)));

enum { K_READ, K_WRITE, K_WRITE_NT, K_COPY, K_MEMCPY, K_RMW, K_SCATTER, K_KMERGE, NKERN };
static const char *KNAME[NKERN] = {"read", "write", "write_nt", "copy", "memcpy", "rmw",
                                   "scatter256", "kmerge"};
/* bytes the kernel asks for, per byte of working set per pass */
static const double KBYTES[NKERN] = {1, 1, 1, 2, 2, 2, 2, 1};
static int KMERGE_K = 256;              /* streams for kmerge (set per run) */
static const int SC_BUF = 32;            /* entries per scatter write buffer (cf. SM_RBUF_SIZE) */

#if defined(__has_builtin)
#  if __has_builtin(__builtin_nontemporal_store)
#    define HAVE_NT 1
#  endif
#endif
#ifndef HAVE_NT
#  define HAVE_NT 0
#endif

static volatile uint64_t bw_sink;

/* All kernels touch W bytes of src (and/or dst); W is a multiple of 4096. */
static uint64_t k_read(const bwv *p, size_t nv) {
    bwv a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
    for (size_t i = 0; i < nv; i += 8) {
        a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
        a4 += p[i + 4]; a5 += p[i + 5]; a6 += p[i + 6]; a7 += p[i + 7];
    }
    bwv s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    uint64_t r = 0;
    for (int k = 0; k < BW_VB / 8; k++) r ^= s[k];
    return r;
}
static void k_write(bwv *p, size_t nv, uint64_t c) {
    bwv v = {0}; for (int k = 0; k < BW_VB / 8; k++) v[k] = c + (uint64_t)k;
    for (size_t i = 0; i < nv; i += 4) { p[i] = v; p[i + 1] = v; p[i + 2] = v; p[i + 3] = v; }
}
static void k_write_nt(bwv *p, size_t nv, uint64_t c) {
#if HAVE_NT
    bwv v = {0}; for (int k = 0; k < BW_VB / 8; k++) v[k] = c + (uint64_t)k;
    for (size_t i = 0; i < nv; i++) __builtin_nontemporal_store(v, &p[i]);
#else
    (void)p; (void)nv; (void)c;
#endif
}
static void k_copy(bwv *d, const bwv *s, size_t nv) {
    for (size_t i = 0; i < nv; i += 4) { d[i] = s[i]; d[i + 1] = s[i + 1]; d[i + 2] = s[i + 2]; d[i + 3] = s[i + 3]; }
}
static void k_rmw(bwv *p, size_t nv, uint64_t c) {
    bwv v = {0}; for (int k = 0; k < BW_VB / 8; k++) v[k] = c;
    for (size_t i = 0; i < nv; i += 4) { p[i] ^= v; p[i + 1] ^= v; p[i + 2] ^= v; p[i + 3] ^= v; }
}
typedef struct { uint64_t k, v; } BwEnt;                 /* 16 B, as SMEntry */
/* Radix scatter of n entries by their top 8 key bits through 256 write
   buffers of SC_BUF entries into 256 output regions (as rbuf_pass). */
static void k_scatter(const BwEnt *in, size_t n, BwEnt *out, size_t region,
                      BwEnt *bufs, size_t *cnt, size_t *pos) {
    for (int b = 0; b < 256; b++) { cnt[b] = 0; pos[b] = (size_t)b * region; }
    for (size_t i = 0; i < n; i++) {
        int b = (int)(in[i].k >> 56);
        bufs[(size_t)b * SC_BUF + cnt[b]] = in[i];
        if (++cnt[b] == (size_t)SC_BUF) {
            memcpy(out + pos[b], bufs + (size_t)b * SC_BUF, SC_BUF * sizeof(BwEnt));
            pos[b] += SC_BUF; cnt[b] = 0;
            if (pos[b] + SC_BUF > (size_t)(b + 1) * region) pos[b] = (size_t)b * region;
        }
    }
    for (int b = 0; b < 256; b++)
        if (cnt[b]) memcpy(out + pos[b], bufs + (size_t)b * SC_BUF, cnt[b] * sizeof(BwEnt));
}
/* K sequential streams of n/K entries each, read round-robin one entry at a time. */
static uint64_t k_kmerge(const BwEnt *in, size_t n, int K) {
    size_t len = n / (size_t)K; uint64_t s = 0;
    for (size_t r = 0; r < len; r++)
        for (int j = 0; j < K; j++) { const BwEnt *e = &in[(size_t)j * len + r]; s += e->k ^ e->v; }
    return s;
}

/* ── thread harness ─────────────────────────────────────────────────
   For each thread count T, exactly T threads exist: the main thread is
   thread 0, T-1 workers are created.  No idle thread spins while others
   are being measured.                                                    */
typedef struct {
    int id, cpu;
    char *a, *b;                    /* private buffers: a = max_w, b = 2 max_w bytes */
    BwEnt *bufs; size_t cnt[256], pos[256];
    uint64_t acc;
} BwThr;

static struct {
    int kern; size_t w; long passes;
    atomic_int ready, done, quit, go;
} bw_ctl;
static size_t bw_max_w;

static void bw_run_kernel(BwThr *t, int kern, size_t w, long passes) {
    size_t nv = w / sizeof(bwv), ne = w / sizeof(BwEnt);
    for (long p = 0; p < passes; p++) {
        switch (kern) {
        case K_READ:     t->acc += k_read((const bwv *)t->a, nv); break;
        case K_WRITE:    k_write((bwv *)t->a, nv, (uint64_t)p); break;
        case K_WRITE_NT: k_write_nt((bwv *)t->a, nv, (uint64_t)p); break;
        case K_COPY:     k_copy((bwv *)t->b, (const bwv *)t->a, nv); break;
        case K_MEMCPY:   memcpy(t->b, t->a, w); break;
        case K_RMW:      k_rmw((bwv *)t->a, nv, (uint64_t)p | 1); break;
        case K_SCATTER:  k_scatter((const BwEnt *)t->a, ne, (BwEnt *)t->b,
                                   2 * ne / 256, t->bufs, t->cnt, t->pos); break;
        case K_KMERGE:   t->acc += k_kmerge((const BwEnt *)t->a, ne, KMERGE_K); break;
        }
    }
}

static void bw_init_thr(BwThr *t) {
    t->a = mmap(NULL, bw_max_w, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    t->b = mmap(NULL, 2 * bw_max_w, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (t->a == MAP_FAILED || t->b == MAP_FAILED) { perror("mmap"); exit(1); }
    t->bufs = aligned_alloc(64, 256 * (size_t)SC_BUF * sizeof(BwEnt));
    memset(t->b, 2, 2 * bw_max_w);         /* first touch by the owner (NUMA-local) */
    uint64_t x = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(t->id + 1) * 0xbf58476d1ce4e5b9ULL;
    BwEnt *e = (BwEnt *)t->a;               /* random keys for scatter / kmerge */
    for (size_t i = 0; i < bw_max_w / sizeof(BwEnt); i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17; e[i].k = x; e[i].v = i;
    }
}
static void bw_free_thr(BwThr *t) {
    munmap(t->a, bw_max_w); munmap(t->b, 2 * bw_max_w); free(t->bufs);
}

static void *bw_worker(void *arg) {
    BwThr *t = (BwThr *)arg;
    pin_to(t->cpu);
    bw_init_thr(t);
    int seen = 0;
    for (;;) {
        atomic_fetch_add(&bw_ctl.ready, 1);
        while (atomic_load(&bw_ctl.go) == seen && !atomic_load(&bw_ctl.quit)) ;
        if (atomic_load(&bw_ctl.quit)) break;
        seen = atomic_load(&bw_ctl.go);
        bw_run_kernel(t, bw_ctl.kern, bw_ctl.w, bw_ctl.passes);
        atomic_fetch_add(&bw_ctl.done, 1);
    }
    bw_sink ^= t->acc;
    bw_free_thr(t);
    return NULL;
}

/* One timed run of all T threads (thr[0] is the calling thread): the time
   from the release of the barrier to the last thread finishing.          */
static double bw_once(BwThr *thr, int T, int kern, size_t w, long passes) {
    while (atomic_load(&bw_ctl.ready) < T - 1) ;
    bw_ctl.kern = kern; bw_ctl.w = w; bw_ctl.passes = passes;
    atomic_store(&bw_ctl.ready, 0);
    atomic_store(&bw_ctl.done, 0);
    double t0 = now_ns();
    atomic_fetch_add(&bw_ctl.go, 1);
    bw_run_kernel(&thr[0], kern, w, passes);
    while (atomic_load(&bw_ctl.done) < T - 1) ;
    return now_ns() - t0;
}

/* CPU order: Linux, one logical CPU per physical core first, then siblings. */
static int bw_cpus[4096], bw_ncpus;
static long bw_physical = 0;
static void bw_cpu_order(void) {
    bw_ncpus = 0;
#ifdef __linux__
    int used[4096] = {0}; long nl = ncpu_logical < 4096 ? ncpu_logical : 4096;
    for (int pass = 0; pass < 2; pass++)
        for (int c = 0; c < nl; c++) {
            if (used[c]) continue;
            char path[256];
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            FILE *f = fopen(path, "r");
            int first = c;
            if (f) { char buf[256]; if (fgets(buf, sizeof buf, f)) first = atoi(buf); fclose(f); }
            if (pass == 0 && first != c) continue;
            used[c] = 1; bw_cpus[bw_ncpus++] = c;
            if (pass == 0) bw_physical++;
        }
#else
    for (int c = 0; c < ncpu_logical && c < 4096; c++) bw_cpus[bw_ncpus++] = c;
#endif
}

typedef struct { size_t w; double best, med; } BwPt;

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y);
}

/* Measure one (kernel, T) curve over sizes ws[0..nw); returns points kept. */
static int bw_curve(BwThr *thr, int T, int kern, const size_t *ws, int nw, BwPt *out) {
    int reps = QUICK ? 3 : 5, np = 0;
    double target = QUICK ? 10e6 : 20e6;           /* ns per measurement */
    for (int i = 0; i < nw; i++) {
        size_t w = ws[i];
        if (kern == K_KMERGE && w / sizeof(BwEnt) < (size_t)KMERGE_K * 4) continue;
        if (kern == K_SCATTER && w < (size_t)256 * SC_BUF * sizeof(BwEnt)) continue;
        bw_once(thr, T, kern, w, 1);                        /* warm-up */
        double t1 = bw_once(thr, T, kern, w, 1);
        long passes = t1 > 0 ? (long)(target / t1) + 1 : 1;
        if (passes < 1) passes = 1;
        double r[9];
        for (int k = 0; k < reps; k++) {
            double t = bw_once(thr, T, kern, w, passes);
            r[k] = KBYTES[kern] * (double)w * passes * T / t;   /* bytes/ns = GB/s */
        }
        qsort(r, reps, sizeof r[0], dcmp);
        out[np++] = (BwPt){ w, r[reps - 1], r[reps / 2] };
    }
    return np;
}

static void bandwidth_mode(void) {
    bw_cpu_order();
    long nP = -1, nE = -1;
#ifdef __APPLE__
    nP = sysctl_long("hw.perflevel0.physicalcpu");
    nE = sysctl_long("hw.perflevel1.physicalcpu");
#endif
    long ram = ram_bytes();
    long l1 = os_l[1].size > 0 ? os_l[1].size : 32768;
    long l2 = os_l[2].size > 0 ? os_l[2].size : (1L << 20);
    long l3 = os_l[3].size > 0 ? os_l[3].size : 0;
    long l2sh = os_l[2].shared_by > 0 ? os_l[2].shared_by : 1;
    long l3sh = os_l[3].shared_by > 0 ? os_l[3].shared_by : ncpu_logical;
    /* DRAM: the total footprint is >= 4x all last-level cache in the machine
       (and >= 256 MiB, for machines whose LLC the OS does not report). */
    long l3inst = l3 > 0 ? (ncpu_logical + l3sh - 1) / l3sh : 0;
    size_t dram_tot = (size_t)(4 * l3 * l3inst);
    if (dram_tot < ((size_t)256 << 20)) dram_tot = (size_t)256 << 20;

    /* thread counts */
    int Ts[32], nT = 0, maxT = (int)ncpu_logical;
    int key = (int)(nP > 0 ? nP : (bw_physical > 0 ? bw_physical : ncpu_logical));
    if (QUICK) { Ts[nT++] = 1; if (key > 1) Ts[nT++] = key; if (maxT > key) Ts[nT++] = maxT; }
    else {
        for (int t = 1; t < maxT; t *= 2) Ts[nT++] = t;
        Ts[nT++] = maxT;
        int have = 0; for (int i = 0; i < nT; i++) if (Ts[i] == key) have = 1;
        if (!have) Ts[nT++] = key;
        for (int i = 1; i < nT; i++)
            for (int j = i; j > 0 && Ts[j] < Ts[j - 1]; j--) { int x = Ts[j]; Ts[j] = Ts[j - 1]; Ts[j - 1] = x; }
    }

    /* per-thread size cap: all buffers of all threads within ram/4 (a, 2x b) */
    size_t cap = (size_t)1 << 30;
    size_t lim = (size_t)ram / 4 / 3;              /* T = 1: a + 2x b within ram/4 */
    if (lim < cap) cap = lim;
    size_t lo = 4096;
    cap &= ~(size_t)4095;
    size_t ws_all[96]; int nwa = 0;
    int per_oct = QUICK ? 1 : 2;
    for (int e = 12; ; e++) {
        int stop = 0;
        for (int j = 0; j < per_oct; j++) {
            double s = ldexp(1.0, e) * pow(2.0, (double)j / per_oct);
            size_t w = ((size_t)s + 4095) & ~(size_t)4095;
            if (w > cap) { stop = 1; break; }
            if (w >= lo && (nwa == 0 || w > ws_all[nwa - 1])) ws_all[nwa++] = w;
        }
        if (stop) break;
    }

    printf("  bandwidth:\n");
    printf("    units: GB/s, aggregate over threads, bytes requested (reads + writes)\n");
    printf("    cores: {logical: %ld, physical: %ld, p_cores: %ld, e_cores: %ld}\n",
           ncpu_logical, bw_physical > 0 ? bw_physical : -1L, nP, nE);
    printf("    levels_bytes: {L1d: %ld, L2: %ld, L2_shared_by: %ld, L3: %ld, L3_shared_by: %ld, "
           "dram_total_from: %zu}\n", l1, l2, l2sh, l3, l3 > 0 ? l3sh : -1L, dram_tot);
    printf("    per_thread_max_bytes: %zu\n", ws_all[nwa - 1]);
    printf("    nontemporal_store: %s\n    vector_bytes: %d\n", HAVE_NT ? "true" : "false", BW_VB);
    printf("    kmerge_streams: %d\n    scatter_buffer_entries: %d\n", KMERGE_K, SC_BUF);
    printf("    notes: [\"write, copy, memcpy, scatter: a store to a line not in cache usually "
           "reads it first; that read is not counted\", \"threads beyond the P-core count may "
           "run on E-cores (macOS has no pinning)\"]\n");
    printf("    thread_counts: [");
    for (int i = 0; i < nT; i++) printf("%s%d", i ? ", " : "", Ts[i]);
    printf("]\n");
    fflush(stdout);

    int kerns[NKERN], nk = 0;
    if (QUICK) { kerns[nk++] = K_READ; kerns[nk++] = K_WRITE; kerns[nk++] = K_COPY; kerns[nk++] = K_SCATTER; }
    else for (int k = 0; k < NKERN; k++) if (k != K_WRITE_NT || HAVE_NT) kerns[nk++] = k;

    static BwPt pts[NKERN][32][96]; static int npts[NKERN][32];
    for (int ti = 0; ti < nT; ti++) {
        int T = Ts[ti];
        BwThr *thr = calloc((size_t)T, sizeof *thr);
        pthread_t *th = calloc((size_t)T, sizeof *th);
        atomic_store(&bw_ctl.go, 0); atomic_store(&bw_ctl.ready, 0);
        atomic_store(&bw_ctl.done, 0); atomic_store(&bw_ctl.quit, 0);
        size_t ws[96]; int nw = 0;            /* all T threads' buffers within ram/4 */
        for (int i = 0; i < nwa; i++)
            if (3 * ws_all[i] * (size_t)T <= (size_t)ram / 4 || i == 0) ws[nw++] = ws_all[i];
        bw_max_w = ws[nw - 1];
        for (int i = 0; i < T; i++) { thr[i].id = i; thr[i].cpu = bw_cpus[i % (bw_ncpus > 0 ? bw_ncpus : 1)]; }
        pin_to(thr[0].cpu);
        bw_init_thr(&thr[0]);
        for (int i = 1; i < T; i++) pthread_create(&th[i], NULL, bw_worker, &thr[i]);
        for (int ki = 0; ki < nk; ki++)
            npts[kerns[ki]][ti] = bw_curve(thr, T, kerns[ki], ws, nw, pts[kerns[ki]][ti]);
        atomic_store(&bw_ctl.quit, 1);
        for (int i = 1; i < T; i++) pthread_join(th[i], NULL);
        bw_sink ^= thr[0].acc;
        bw_free_thr(&thr[0]);
        free(thr); free(th);
        fprintf(stderr, "  bandwidth: T=%d done\n", T);
    }
    pin_to(bw_cpus[0]);

    printf("    curves:\n");
    for (int ki = 0; ki < nk; ki++) {
        int k = kerns[ki];
        printf("      %s:\n", KNAME[k]);
        for (int ti = 0; ti < nT; ti++) {
            printf("        %d: [", Ts[ti]);
            for (int i = 0; i < npts[k][ti]; i++)
                printf("%s[%zu, %.2f, %.2f]", i ? ", " : "", pts[k][ti][i].w,
                       pts[k][ti][i].best, pts[k][ti][i].med);
            printf("]\n");
        }
    }

    /* plateaus: median of best GB/s over the sizes that sit in one level */
    printf("    plateaus:\n");
    for (int ki = 0; ki < nk; ki++) {
        int k = kerns[ki];
        printf("      %s:\n", KNAME[k]);
        for (int lvl = 1; lvl <= 4; lvl++) {
            if (lvl == 3 && l3 <= 0) continue;
            const char *nm = lvl == 1 ? "L1d" : lvl == 2 ? "L2" : lvl == 3 ? "L3" : "DRAM";
            printf("        %s: {", nm);
            int first = 1;
            for (int ti = 0; ti < nT; ti++) {
                int T = Ts[ti];
                /* Capacity per thread of a shared level when T threads run on
                   consecutive cores: S * ceil(T / shared_by) / T. */
                double c2 = (double)l2 * (double)((T + l2sh - 1) / l2sh) / T;
                double c3 = l3 > 0 ? (double)l3 * (double)((T + l3sh - 1) / l3sh) / T : 0;
                double v[96]; int nv = 0;
                for (int i = 0; i < npts[k][ti]; i++) {
                    size_t w = pts[k][ti][i].w, tot = w * (size_t)T;
                    int in = 0;
                    if (lvl == 1) in = (long)w <= l1 / 2;
                    else if (lvl == 2) in = (long)w >= 2 * l1 && (double)w <= c2 / 2;
                    else if (lvl == 3) in = (double)w >= 2 * c2 && (double)w <= c3 / 2;
                    else in = tot >= dram_tot;
                    if (in) v[nv++] = pts[k][ti][i].best;
                }
                if (!nv) continue;
                qsort(v, nv, sizeof v[0], dcmp);
                printf("%s%d: %.2f", first ? "" : ", ", T, v[nv / 2]);
                first = 0;
            }
            printf("}\n");
        }
    }
    fflush(stdout);
}

int main(int argc, char **argv) {
    int skip_l2 = 0, bandwidth = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--quick")) QUICK = 1;
        else if (!strcmp(argv[i], "--skip-l2")) skip_l2 = 1;
        else if (!strcmp(argv[i], "--bandwidth")) bandwidth = 1;
        else { fprintf(stderr, "usage: %s [--quick] [--skip-l2] | --bandwidth [--quick]\n", argv[0]); return 2; }
    }
    page_bytes = sysconf(_SC_PAGESIZE);
    ncpu_logical = sysconf(_SC_NPROCESSORS_ONLN);
    os_geometry();
    pin_to(0);

    printf("cacheprobe:\n  version: 1\n");
#ifdef __APPLE__
    printf("  platform: darwin\n");
#elif defined(__linux__)
    printf("  platform: linux\n");
#else
    printf("  platform: other\n");
#endif
    printf("  page_bytes: %ld\n  logical_cpus: %ld\n", page_bytes, ncpu_logical);
    printf("  os:\n");
    print_lvl("L1d", &os_l[1]); print_lvl("L2", &os_l[2]); print_lvl("L3", &os_l[3]);
    fflush(stdout);
    if (bandwidth) { bandwidth_mode(); return 0; }

    printf("  measured:\n");
    int other = first_non_sibling_cpu();
    int gran, ds[10], nd; double curve[10];
    measure_coherence(other, &gran, curve, ds, &nd);
    if (gran > 0) printf("    coherence_bytes: %d\n", gran); else printf("    coherence_bytes: null\n");
    printf("    coherence_cpus: [0, %d]\n    coherence_mops: {", other);
    for (int i = 0; i < nd; i++) printf("%s%d: %.1f", i ? ", " : "", ds[i], curve[i]);
    printf("}\n"); fflush(stdout);

    long l1w, l1W; double l1c; int ks[10], nks = 0;
    measure_l1(&l1w, &l1W, &l1c, ks, &nks);
    long line = line_os > 0 ? line_os : 64;
    if (l1w > 0)
        printf("    L1d: {ways: %ld, way_bytes: %ld, sets: %ld, confidence: %.2f, kstar_by_stride: {",
               l1w, l1W, (l1W > 0 && line > 0) ? l1W / line : -1L, l1c);
    else
        printf("    L1d: {ways: null, confidence: 0.00, kstar_by_stride: {");
    for (int i = 0; i < nks; i++) printf("%s%ld: %d", i ? ", " : "", 1L << (10 + i), ks[i]);
    printf("}}\n");
    fflush(stdout);

    long l1b = os_l[1].size > 0 ? os_l[1].size : (l1w > 0 && l1W > 0 ? l1w * l1W : 32768);
    long l2b = os_l[2].size > 0 ? os_l[2].size : (1L << 20);
    if (!skip_l2) {
        long l2w; double l2c, hit, miss; int nt, sizes[16];
        measure_l2(l1b, l2b, &l2w, &l2c, &nt, sizes, &hit, &miss);
        if (l2w > 0) printf("    L2: {ways: %ld, ", l2w); else printf("    L2: {ways: null, ");
        printf("confidence: %.2f, targets: %d, hit_ns: %.2f, below_ns: %.2f, set_sizes: [",
               l2c, nt, hit, miss);
        for (int i = 0; i < nt; i++) printf("%s%d", i ? ", " : "", sizes[i]);
        printf("]}\n"); fflush(stdout);
    }

    size_t maxb = (size_t)1 << 30;
    long ram = ram_bytes();
    if (ram > 0 && (size_t)ram / 8 < maxb) maxb = (size_t)ram / 8;
    if (QUICK && maxb > ((size_t)256 << 20)) maxb = (size_t)256 << 20;
    size_t sz[40]; double lat[40]; long szl[40];
    int n = measure_latency(maxb, sz, lat);
    printf("    latency_ns: {");
    for (int i = 0; i < n; i++) { printf("%s%zu: %.2f", i ? ", " : "", sz[i], lat[i]); szl[i] = (long)sz[i]; }
    printf("}\n");
    print_knees("latency_knees_bytes", n, szl, lat);
    fflush(stdout);

    int pages[40]; double tl[40]; long pl[40];
    int np = measure_dtlb(QUICK ? 4096 : 16384, pages, tl);
    printf("    dtlb_ns: {");
    for (int i = 0; i < np; i++) { printf("%s%d: %.2f", i ? ", " : "", pages[i], tl[i]); pl[i] = pages[i]; }
    printf("}\n");
    print_knees("dtlb_knees_pages", np, pl, tl);
    long z = dczva_bytes();
    if (z >= 0) printf("    dczva_bytes: %ld\n", z); else printf("    dczva_bytes: null\n");
    return 0;
}
