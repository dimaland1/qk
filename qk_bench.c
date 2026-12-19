/*
 * Banc de mesure : débit de chaque noyau, par implémentation.
 * Mono-thread, meilleur temps sur plusieurs passes.
 *
 * "autovec" = la référence scalaire recompilée en -O3 -march=native :
 * ce que le compilateur obtient sans intrinsèques.
 */
#include "qkernels.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>
static double now_s(void)
{
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif

extern const qk_ops qk_ops_autovec;

static volatile int32_t sink_i;
static volatile float   sink_f;

enum { K_S8S8, K_S8S8_SYM, K_U8S8, K_S4S8, K_Q4Q8, K_COUNT };
static const char *kernel_names[K_COUNT] = {
    "dot_s8s8", "dot_s8s8_sym", "dot_u8s8", "dot_s4s8", "dot_q4q8",
};

typedef struct {
    size_t n;                 /* éléments */
    int8_t *a, *b;            /* b sans -128 (valide pour _sym) */
    uint8_t *w4;
    qk_block_q4 *q4;
    qk_block_q8 *q8;
} data;

static void run(const qk_ops *o, int k, const data *d, size_t reps)
{
    for (size_t r = 0; r < reps; r++) {
        switch (k) {
        case K_S8S8:     sink_i = o->dot_s8s8(d->a, d->b, d->n); break;
        case K_S8S8_SYM: sink_i = o->dot_s8s8_sym(d->a, d->b, d->n); break;
        case K_U8S8:     sink_i = o->dot_u8s8((const uint8_t *)d->a, d->b, d->n); break;
        case K_S4S8:     sink_i = o->dot_s4s8(d->w4, d->b, d->n); break;
        default:         sink_f = o->dot_q4q8(d->q4, d->q8, d->n / QK_BLOCK); break;
        }
    }
}

/* Nanosecondes par appel (meilleure de 9 passes d'au moins ~20 ms). */
static double bench(const qk_ops *o, int k, const data *d)
{
    size_t reps = 1;
    for (;;) {
        double t0 = now_s();
        run(o, k, d, reps);
        if (now_s() - t0 > 0.02) break;
        reps *= 2;
    }
    double best = 1e30;
    for (int pass = 0; pass < 9; pass++) {
        double t0 = now_s();
        run(o, k, d, reps);
        double dt = (now_s() - t0) / (double)reps;
        if (dt < best) best = dt;
    }
    return best * 1e9;
}

static uint64_t rng = 88172645463325252ULL;
static uint8_t rnd8(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint8_t)(rng >> 32);
}

/* Tampon aligné sur 64 octets puis décalé de `misalign` octets.
 * (malloc n'aligne que sur 16 : chaque chargement de 64 octets chevaucherait
 * alors deux lignes de cache, ce qui fausse la comparaison.) Jamais libéré. */
static size_t misalign;
static void *alloc64(size_t n)
{
    uint8_t *p = malloc(n + 192);
    if (!p) { puts("memoire"); exit(2); }
    return (uint8_t *)(((uintptr_t)p + 63) & ~(uintptr_t)63) + misalign;
}

static data make_data(size_t n)
{
    data d;
    size_t nb = n / QK_BLOCK;
    d.n  = n;
    d.a  = alloc64(n);
    d.b  = alloc64(n);
    d.w4 = alloc64(n / 2);
    d.q4 = malloc(nb * sizeof *d.q4);
    d.q8 = malloc(nb * sizeof *d.q8);
    if (!d.a || !d.b || !d.w4 || !d.q4 || !d.q8) { puts("memoire"); exit(2); }
    for (size_t i = 0; i < n; i++) {
        d.a[i] = (int8_t)rnd8();
        int8_t v = (int8_t)rnd8();
        d.b[i] = v == -128 ? -127 : v;
    }
    for (size_t i = 0; i < n / 2; i++) d.w4[i] = rnd8();
    for (size_t b = 0; b < nb; b++) {
        d.q4[b].d = 0x3C00;                         /* 1.0 */
        d.q8[b].d = 0x2C00;                         /* 2^-4 */
        for (int j = 0; j < 16; j++) d.q4[b].qs[j] = rnd8();
        for (int j = 0; j < 32; j++) d.q8[b].qs[j] = (int8_t)rnd8();
    }
    return d;
}

int main(int argc, char **argv)
{
    /* Argument optionnel : décalage (0..63) par rapport à l'alignement 64. */
    if (argc > 1) misalign = (size_t)atoi(argv[1]) & 63;
    printf("tampons INT8/INT4 : alignement 64 + %zu octet(s)\n", misalign);

    const qk_ops *impls[8];
    size_t ni = 0;
    const qk_ops *avail[8];
    size_t na = qk_available(avail, 8);

    impls[ni++] = &qk_ops_scalar;
    impls[ni++] = &qk_ops_autovec;
    for (size_t i = 1; i < na; i++) impls[ni++] = avail[i];

    static const size_t sizes[] = { 4096, 4194304 };
    static const char *labels[] = { "tient en L1", "hors L2" };

    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        data d = make_data(sizes[s]);
        printf("\nn = %zu elements (%s) - milliards d'elements/s, (x) = gain sur scalar\n",
               sizes[s], labels[s]);
        printf("%-14s", "noyau");
        for (size_t i = 0; i < ni; i++) printf(" %17s", impls[i]->name);
        printf("\n");
        for (int k = 0; k < K_COUNT; k++) {
            double base = 0;
            printf("%-14s", kernel_names[k]);
            for (size_t i = 0; i < ni; i++) {
                double ns  = bench(impls[i], k, &d);
                double gps = (double)sizes[s] / ns;          /* éléments par ns */
                if (i == 0) base = gps;
                printf(" %8.2f (%5.1fx)", gps, gps / base);
            }
            printf("\n");
        }
        free(d.q4); free(d.q8);
    }
    return 0;
}
