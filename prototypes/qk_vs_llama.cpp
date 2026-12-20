/*
 * Face-à-face : le noyau de lecture de prompt de llama.cpp contre qk_gemm,
 * sur les mêmes poids, les mêmes activations, la même machine.
 *
 * Le noyau de llama.cpp est LEUR code, non modifié : le fichier
 * ggml/src/ggml-cpu/arch/x86/repack.cpp de la version b13435, compilé avec
 * g++ -O3 -march=znver4 (dl_llamacpp/kernel_src_b13435/x86_repack.cpp).
 * Ce fichier-ci reproduit seulement ce qui l'entoure dans llama.cpp :
 *   - l'entrelacement des poids par 8 lignes (make_block_q4_0x8),
 *   - la quantification des activations par 4 mots (leur fonction),
 *   - le découpage des lignes en 4 x nthreads morceaux (forward_mul_mat).
 * Les deux mesures incluent la quantification des activations.
 */
#include "qk_gemm.h"

#include <omp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <windows.h>

extern "C" {
void ggml_quantize_mat_q8_0_4x8(const float *x, void *vy, int64_t k);
void ggml_gemm_q4_0_8x8_q8_0(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);
/* tables attendues par leur fichier objet */
float ggml_table_f32_f16[1 << 16];
float ggml_table_f32_e8m0_half[1 << 8];
}

struct ll_q4x8 { uint16_t d[8]; int8_t qs[128]; };      /* block_q4_0x8 */
struct ll_q8x4 { uint16_t d[4]; int8_t qs[128]; };      /* block_q8_0x4 */
static_assert(sizeof(ll_q4x8) == 144 && sizeof(ll_q8x4) == 136, "tailles");

static double now_s()
{
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint32_t rnd32()
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

template <typename T> static T *alloc64(size_t count)
{
    uint8_t *p = (uint8_t *)malloc(count * sizeof(T) + 128);
    if (!p) { puts("memoire"); exit(2); }
    return (T *)(((uintptr_t)p + 63) & ~(uintptr_t)63);
}

/* Copie de make_block_q4_0x8 + repack_q4_0_to_q4_0_8_bl (repack.cpp, b13435). */
static void ll_repack(const qk_block_q4 *src, size_t rows, size_t cols, ll_q4x8 *dst)
{
    size_t nb = cols / 32;
    for (size_t r0 = 0; r0 < rows; r0 += 8) {
        for (size_t b = 0; b < nb; b++) {
            ll_q4x8 out;
            for (int i = 0; i < 8; i++) out.d[i] = src[(r0 + i) * nb + b].d;
            for (int i = 0; i < 16; i++) {
                int src_id = i % 8, src_offset = (i / 8) * 8, dst_offset = i * 8;
                uint64_t e;
                memcpy(&e, &src[(r0 + src_id) * nb + b].qs[src_offset], 8);
                e ^= 0x8888888888888888ULL;
                memcpy(&out.qs[dst_offset], &e, 8);
            }
            *dst++ = out;
        }
    }
}

/* Comme forward_mul_mat (repack.cpp) : quantification par 4 mots, puis
 * 4 x nth morceaux de lignes alignés sur 8, distribués dynamiquement. */
static void ll_mul_mat(const ll_q4x8 *w, size_t rows, size_t cols, const float *x, size_t ntok,
                       ll_q8x4 *wdata, float *out, int nth)
{
    const size_t nb = cols / 32;
    const size_t row_bytes = nb * 18;                 /* nb01 */
    const size_t tok_bytes = nb * 34;                 /* nbw1 */
    int64_t nr0 = (int64_t)rows;
    int64_t nchunk0 = (int64_t)nth * 4;
    int64_t chunk_size0 = (nr0 + nchunk0 - 1) / nchunk0;
    nchunk0 = (nr0 + chunk_size0 - 1) / chunk_size0;
    int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    if (nth == 1) { nchunk0 = 1; dr0 = nr0; }

    #pragma omp parallel num_threads(nth)
    {
        #pragma omp for schedule(static)
        for (int64_t t = 0; t < (int64_t)ntok; t += 4)
            ggml_quantize_mat_q8_0_4x8(x + (size_t)t * cols, (char *)wdata + (size_t)t * tok_bytes, (int64_t)cols);

        #pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < nchunk0; c++) {
            int64_t s0 = dr0 * c, s1 = s0 + dr0 < nr0 ? s0 + dr0 : nr0;
            if (s0 % 8) s0 += 8 - s0 % 8;
            if (s1 % 8) s1 += 8 - s1 % 8;
            if (s1 > nr0) s1 = nr0;
            if (s0 < s1)
                ggml_gemm_q4_0_8x8_q8_0((int)cols, out + s0, rows, (const char *)w + (size_t)s0 * row_bytes,
                                        wdata, (int)ntok, (int)(s1 - s0));
        }
    }
}

static void qk_mul_mat(const qk_q4x16 *w, size_t rows, size_t cols, const float *x, size_t ntok,
                       qk_act16 *a, float *out, int nth)
{
    const size_t nb = cols / QK_BLOCK;
    const ptrdiff_t ngroups = (ptrdiff_t)((ntok + QK_GT - 1) / QK_GT);
    const ptrdiff_t slice = 8, nrg = (ptrdiff_t)(rows / QK_GR), nslices = (nrg + slice - 1) / slice;

    #pragma omp parallel num_threads(nth)
    {
        #pragma omp for schedule(static)
        for (ptrdiff_t g = 0; g < ngroups; g++) {
            size_t t0 = (size_t)g * QK_GT, n = ntok - t0 < QK_GT ? ntok - t0 : QK_GT;
            qk_pack_act16(x + t0 * cols, n, cols, a + (size_t)g * nb);
        }
        #pragma omp for schedule(dynamic, 1)
        for (ptrdiff_t s = 0; s < nslices; s++) {
            ptrdiff_t b = s * slice, e = b + slice < nrg ? b + slice : nrg;
            qk_gemm_q4x16(w, cols, a, ntok, out, rows, (size_t)b, (size_t)e);
        }
    }
}

template <typename F> static double best_gops(F run, double ops, int nth)
{
    int reps = (int)(0.15 / (ops / (100e9 * nth))) + 1;
    double best = 1e30;
    for (int pass = 0; pass < 5; pass++) {
        double t0 = now_s();
        for (int r = 0; r < reps; r++) run();
        double dt = (now_s() - t0) / reps;
        if (dt < best) best = dt;
    }
    return ops / best / 1e9;
}

static void face_off(size_t rows, size_t cols, size_t ntok)
{
    const size_t nb = cols / 32;
    qk_block_q4 *src = alloc64<qk_block_q4>(rows * nb);
    ll_q4x8  *wl = alloc64<ll_q4x8>(rows / 8 * nb);
    qk_q4x16 *wq = alloc64<qk_q4x16>(qk_q4x16_count(rows, cols));
    ll_q8x4  *al = alloc64<ll_q8x4>(ntok / 4 * nb);
    qk_act16 *aq = alloc64<qk_act16>(qk_act16_count(ntok, cols));
    float *x  = alloc64<float>(ntok * cols);
    float *ol = alloc64<float>(ntok * rows);
    float *oq = alloc64<float>(ntok * rows);

    for (size_t i = 0; i < rows * nb; i++) {
        src[i].d = (uint16_t)(0x2800 + (rnd32() & 0x7FF));          /* échelles variées */
        for (int j = 0; j < 16; j++) src[i].qs[j] = (uint8_t)rnd32();
    }
    for (size_t i = 0; i < ntok * cols; i++) x[i] = (float)(int32_t)rnd32() * 0x1p-31f;
    ll_repack(src, rows, cols, wl);
    qk_repack_q4x16(src, rows, cols, wq);

    /* les deux noyaux doivent calculer la même chose */
    ll_mul_mat(wl, rows, cols, x, ntok, al, ol, 6);
    qk_mul_mat(wq, rows, cols, x, ntok, aq, oq, 6);
    double maxrel = 0, norm = 0;
    for (size_t i = 0; i < ntok * rows; i++) norm += (double)ol[i] * ol[i];
    double rms = sqrt(norm / (double)(ntok * rows));
    for (size_t i = 0; i < ntok * rows; i++) {
        double e = fabs((double)ol[i] - (double)oq[i]) / rms;
        if (!(e <= maxrel)) maxrel = e;
    }

    /* Contrôle plus strict : on donne à qk_gemm exactement les activations
     * quantifiées par llama.cpp (block_q8_0x4 : 4 mots entrelacés par 8 octets).
     * Il ne reste alors que l'ordre des additions flottantes comme différence. */
    size_t nflip = 0;
    for (size_t t = 0; t < ntok; t++) {
        for (size_t b = 0; b < nb; b++) {
            const ll_q8x4 *in = &al[(t / 4) * nb + b];
            qk_act16 *o = &aq[(t / QK_GT) * nb + b];
            size_t ti = t % QK_GT;
            int sum = 0;
            for (int j = 0; j < 32; j++) {
                int8_t q = in->qs[(j / 8) * 32 + (t % 4) * 8 + j % 8];
                if (q != o->x[ti][j]) nflip++;
                o->x[ti][j] = q;
                sum += q;
            }
            o->dx[ti] = qk_f16_to_f32(in->d[t % 4]);
            o->nb[ti] = -8 * sum;
        }
    }
    qk_gemm_q4x16(wq, cols, aq, ntok, oq, rows, 0, rows / QK_GR);
    double maxrel_same = 0;
    for (size_t i = 0; i < ntok * rows; i++) {
        double e = fabs((double)ol[i] - (double)oq[i]) / rms;
        if (!(e <= maxrel_same)) maxrel_same = e;
    }

    printf("\n%zu lignes x %zu colonnes x %zu mots\n", rows, cols, ntok);
    printf("  ecart max entre les deux resultats : %.1e ; avec activations identiques : %.1e\n", maxrel, maxrel_same);
    printf("  activations quantifiees differemment : %zu sur %zu\n", nflip, ntok * cols);
    printf("%8s %18s %14s %8s\n", "threads", "llama.cpp Md op/s", "qk Md op/s", "gain");
    const double ops = (double)rows * (double)cols * (double)ntok;
    static const int ths[] = { 1, 2, 4, 6, 12 };
    for (int nth : ths) {
        double gl = best_gops([&] { ll_mul_mat(wl, rows, cols, x, ntok, al, ol, nth); }, ops, nth);
        double gq = best_gops([&] { qk_mul_mat(wq, rows, cols, x, ntok, aq, oq, nth); }, ops, nth);
        printf("%8d %18.1f %14.1f %7.2fx\n", nth, gl, gq, gq / gl);
    }
}

int main(int argc, char **argv)
{
    for (uint32_t h = 0; h < 65536; h++) ggml_table_f32_f16[h] = qk_f16_to_f32((uint16_t)h);
    size_t ntok = argc > 1 ? (size_t)atoi(argv[1]) : 256;
    face_off(4096, 4096, ntok);
    face_off(14336, 4096, ntok);
    face_off(4096, 14336, ntok);
    return 0;
}
