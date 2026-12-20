/*
 * Banc de mesure de qk_gemm : matrice Q4 x lot de 256 mots, comme la lecture
 * d'un prompt. Le temps mesuré inclut la quantification des activations
 * (comme le fait l'opération équivalente de llama.cpp) ; le ré-entrelacement
 * des poids est fait une fois avant, comme au chargement d'un modèle.
 *
 * Compiler avec -fopenmp. Argument optionnel : nombre de mots (défaut 256).
 */
#include "qk_gemm.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

/* omp_get_wtime n'a qu'une résolution d'une milliseconde ici : horloge fine. */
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
static double now_s(void) { return omp_get_wtime(); }
#endif

static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint32_t rnd32(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static void *alloc64(size_t n)
{
    uint8_t *p = malloc(n + 128);
    if (!p) { puts("memoire"); exit(2); }
    return (uint8_t *)(((uintptr_t)p + 63) & ~(uintptr_t)63);
}

static const int thread_counts[] = { 1, 2, 4, 6, 12 };
#define NT (sizeof thread_counts / sizeof thread_counts[0])

static void bench_shape(size_t rows, size_t cols, size_t ntok)
{
    size_t nb = cols / QK_BLOCK;
    size_t nrg = rows / QK_GR;
    size_t ngroups = (ntok + QK_GT - 1) / QK_GT;

    qk_block_q4 *src = alloc64(rows * nb * sizeof *src);
    qk_q4x16 *w = alloc64(qk_q4x16_count(rows, cols) * sizeof *w);
    qk_act16 *a = alloc64(qk_act16_count(ntok, cols) * sizeof *a);
    float *x   = alloc64(ntok * cols * sizeof *x);
    float *out = alloc64(ntok * rows * sizeof *out);

    for (size_t i = 0; i < rows * nb; i++) {
        src[i].d = 0x2C00;
        for (int j = 0; j < 16; j++) src[i].qs[j] = (uint8_t)rnd32();
    }
    for (size_t i = 0; i < ntok * cols; i++) x[i] = (float)(int32_t)rnd32() * 0x1p-31f;
    qk_repack_q4x16(src, rows, cols, w);

    printf("\n%zu lignes x %zu colonnes x %zu mots (poids : %.1f Mo)\n", rows, cols, ntok,
           (double)(qk_q4x16_count(rows, cols) * sizeof *w) / 1e6);
    printf("%8s %14s %22s\n", "threads", "Md op/s", "par thread (Md op/s)");

    const ptrdiff_t slice = 8;                     /* groupes de lignes par tâche */
    ptrdiff_t nslices = ((ptrdiff_t)nrg + slice - 1) / slice;
    double sink = 0;

    for (size_t ti = 0; ti < NT; ti++) {
        int T = thread_counts[ti];
        double best = 1e30;
        /* chaque passe répète l'opération pour durer au moins ~150 ms */
        double one = (double)rows * (double)cols * (double)ntok / (200e9 * T);
        int reps = (int)(0.15 / one) + 1;
        for (int pass = 0; pass < 5; pass++) {
            double t0 = now_s();
            for (int rep = 0; rep < reps; rep++)
            #pragma omp parallel num_threads(T)
            {
                #pragma omp for schedule(static)
                for (ptrdiff_t g = 0; g < (ptrdiff_t)ngroups; g++) {
                    size_t t0g = (size_t)g * QK_GT;
                    size_t n = ntok - t0g < QK_GT ? ntok - t0g : QK_GT;
                    qk_pack_act16(x + t0g * cols, n, cols, a + (size_t)g * nb);
                }
                #pragma omp for schedule(dynamic, 1)
                for (ptrdiff_t s = 0; s < nslices; s++) {
                    size_t b = (size_t)(s * slice);
                    size_t e = b + (size_t)slice < nrg ? b + (size_t)slice : nrg;
                    qk_gemm_q4x16(w, cols, a, ntok, out, rows, b, e);
                }
            }
            double dt = (now_s() - t0) / reps;
            if (dt < best) best = dt;
            sink += out[(size_t)pass % (ntok * rows)];
        }
        double g = (double)rows * (double)cols * (double)ntok / best / 1e9;
        printf("%8d %14.1f %22.1f\n", T, g, g / T);
    }
    if (sink != sink) puts("(NaN inattendu)");
}

int main(int argc, char **argv)
{
    size_t ntok = argc > 1 ? (size_t)atoi(argv[1]) : 256;
    bench_shape(4096, 4096, ntok);      /* projections d'attention */
    bench_shape(14336, 4096, ntok);     /* couche dense, montée    */
    bench_shape(4096, 14336, ntok);     /* couche dense, descente  */
    return 0;
}
