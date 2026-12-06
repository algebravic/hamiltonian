/* bench_transition.c -- microbenchmark of the key primitives of the
   sort-merge DP, reference vs fast (doc/fast_transition_design.md).

   Build and run from the repo root:
     cc -O3 -march=native -std=c11 -D_POSIX_C_SOURCE=200809L -DEH_BKT_CAP=32 \
        -DRSORT_BITS=12 -Ihamiltonian/claude src/C/bench_transition.c \
        -o /tmp/bench_transition -lpthread -lm && /tmp/bench_transition [fs] [N]

   Keys are valid frontier keys with fs slots: each slot interior, bare, or
   on one of up to 4 chains (a label on one or two slots), with the labels
   permuted so that most keys are not canonical.  Fixed seed.          */
#include "ham_dp_c.c"
#include <time.h>

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static uint64_t rng = 88172645463325252ULL;
static uint64_t xs(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

#define BENCH(label, expr) do {                                         \
        u64 acc = 0; double t0 = now_s();                               \
        for (size_t i = 0; i < N; i++) { u64 k = keys[i]; acc += (u64)(expr); } \
        double t = now_s() - t0;                                        \
        printf("  %-22s %7.1f ns/call   (checksum %016llx)\n", label,   \
               t * 1e9 / (double)N, (unsigned long long)acc);           \
    } while (0)

int main(int argc, char **argv) {
    int fs = argc > 1 ? atoi(argv[1]) : 10;
    size_t N = argc > 2 ? (size_t)atoll(argv[2]) : 4000000;
    if (fs < 2 || fs > 16) { fprintf(stderr, "fs must be in 2..16\n"); return 1; }
    u64 *keys = malloc(N * sizeof *keys);
    static const int perm[8] = {5, 2, 7, 1, 4, 8, 3, 6};
    for (size_t i = 0; i < N; i++) {
        int8_t v[16];
        for (int j = 0; j < fs; j++) { int r = (int)(xs() % 3); v[j] = r == 1 ? -1 : 0; }
        int lab = 1;
        for (int c = 0; c < 4; c++) {
            u64 r = xs(); int a = (int)(r % fs), b = (int)((r >> 8) % fs);
            if (v[a] > 0) continue;
            v[a] = (int8_t)lab;
            if (!((r >> 16) & 1) && b != a && v[b] <= 0) v[b] = (int8_t)lab;
            lab++;
        }
        wkey_t k = 0;
        for (int j = 0; j < fs; j++) k = slot_set(k, j, v[j] > 0 ? (int8_t)perm[v[j] - 1] : v[j]);
        keys[i] = k;
    }
    printf("fs=%d, %zu keys\n", fs, N);
    BENCH("canon_ref",          canon_ref(k, fs));
    BENCH("canon_fast",         canon_fast(k, fs));
    BENCH("dangling_ends_ref",  dangling_ends_ref(k, fs));
    BENCH("dangling_ends_fast", dangling_ends_fast(k, fs));
    BENCH("label_count_ref",    label_count_ref(k, fs, 5));
    BENCH("label_count_fast",   label_count_fast(k, fs, 5));
    BENCH("label_rename_ref",   label_rename_ref(k, fs, 5, 2));
    BENCH("label_rename_fast",  label_rename_fast(k, fs, 5, 2));
    free(keys);
    return 0;
}
