/*
 * Test d'exactitude de qk_gemm contre une référence naïve en double,
 * calculée à partir des blocs Q4 d'origine (avant ré-entrelacement).
 * Les tampons de poids et d'activations se terminent sur une page interdite.
 */
#include "qk_gemm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

static uint8_t *guard_end(size_t cap)
{
    const size_t page = 4096;
    size_t body = (cap + page - 1) / page * page;
    if (body == 0) body = page;
#ifdef _WIN32
    uint8_t *p = VirtualAlloc(NULL, body + page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    DWORD old;
    if (!p || !VirtualProtect(p + body, page, PAGE_NOACCESS, &old)) { puts("alloc"); exit(2); }
#else
    uint8_t *p = mmap(NULL, body + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || mprotect(p + body, page, PROT_NONE)) { puts("alloc"); exit(2); }
#endif
    return p + body;
}

static uint64_t rng_state = 0x243F6A8885A308D3ULL;
static uint64_t rnd(void)
{
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}
static float rndf(void) { return (float)((double)(rnd() >> 11) / 9007199254740992.0 * 2.0 - 1.0); }

static uint16_t rnd_f16(void)
{
    uint64_t r = rnd();
    return (uint16_t)(((r & 1) << 15) | ((8 + (r >> 8) % 11) << 10) | ((r >> 20) & 0x3FF));
}

static long checks, failures;

static void run_case(size_t rows, size_t cols, size_t ntok, int pattern)
{
    size_t nb = cols / QK_BLOCK;
    qk_block_q4 *src = malloc(rows * nb * sizeof *src);
    float *x   = malloc(ntok * cols * sizeof *x);
    float *out = malloc(ntok * rows * sizeof *out);

    size_t wbytes = qk_q4x16_count(rows, cols) * sizeof(qk_q4x16);
    size_t abytes = qk_act16_count(ntok, cols) * sizeof(qk_act16);
    qk_q4x16 *w = (qk_q4x16 *)(guard_end(wbytes) - wbytes);
    qk_act16 *a = (qk_act16 *)(guard_end(abytes) - abytes);

    for (size_t i = 0; i < rows * nb; i++) {
        src[i].d = rnd_f16();
        for (int j = 0; j < 16; j++)
            src[i].qs[j] = pattern == 1 ? 0x00 : pattern == 2 ? 0xFF : (uint8_t)(rnd() >> 24);
    }
    for (size_t i = 0; i < ntok * cols; i++) {
        float v = rndf();
        if (pattern == 1) v = (i % 7 == 0) ? -3.0f : 3.0f;       /* activations saturées à +/-127 */
        if (pattern == 3 && (i / QK_BLOCK) % 5 == 0) v = 0.0f;   /* blocs entièrement nuls */
        x[i] = v * (1.0f + (float)((i / cols) % 4));
    }
    for (size_t i = 0; i < ntok * rows; i++) out[i] = NAN;

    qk_repack_q4x16(src, rows, cols, w);
    qk_pack_act16(x, ntok, cols, a);
    qk_gemm_q4x16(w, cols, a, ntok, out, rows, 0, rows / QK_GR);

    for (size_t t = 0; t < ntok; t++) {
        const qk_act16 *ag = a + (t / QK_GT) * nb;
        size_t ti = t % QK_GT;

        /* la quantification des activations doit reconstruire x à un demi-pas près */
        for (size_t b = 0; b < nb; b++) {
            float d = ag[b].dx[ti];
            int sum = 0;
            for (int j = 0; j < QK_BLOCK; j++) {
                int q = ag[b].x[ti][j];
                sum += q;
                float err = fabsf((float)q * d - x[t * cols + b * QK_BLOCK + j]);
                checks++;
                /* demi-pas d'arrondi + écart dû au passage de l'échelle par fp16
                 * (11 bits de mantisse : au plus 127 * 2^-11 pas) */
                if (!(err <= (0.5f + 127.0f / 2048.0f + 0.005f) * fabsf(d) + 1e-12f) || q == -128) {
                    if (failures++ < 10) printf("ECHEC quantification t=%zu b=%zu j=%d\n", t, b, j);
                }
            }
            checks++;
            if (ag[b].nb[ti] != -8 * sum) { if (failures++ < 10) printf("ECHEC biais t=%zu b=%zu\n", t, b); }
        }

        for (size_t r = 0; r < rows; r++) {
            double want = 0, as = 0;
            for (size_t b = 0; b < nb; b++) {
                const qk_block_q4 *q4 = &src[r * nb + b];
                double d = (double)qk_f16_to_f32(q4->d) * (double)ag[b].dx[ti];
                for (int j = 0; j < QK_BLOCK; j++) {
                    int q = (j < 16) ? (q4->qs[j] & 0xF) : (q4->qs[j - 16] >> 4);
                    double term = (double)((q - 8) * ag[b].x[ti][j]) * d;
                    want += term;
                    as += fabs(term);
                }
            }
            double got = (double)out[t * rows + r];
            double tol = (double)(nb + 8) * 0x1p-22 * as;
            checks++;
            if (!(fabs(got - want) <= tol)) {
                if (failures++ < 10)
                    printf("ECHEC gemm %zux%zu ntok=%zu motif=%d t=%zu r=%zu : obtenu %.9g, attendu %.9g\n",
                           rows, cols, ntok, pattern, t, r, got, want);
            }
        }
    }
    free(src); free(x); free(out);
}

int main(void)
{
    static const size_t rows_l[] = { 16, 32, 80 };
    static const size_t cols_l[] = { 32, 64, 320, 4096 };
    static const size_t ntok_l[] = { 1, 5, 16, 17, 33 };

    for (size_t i = 0; i < 3; i++)
        for (size_t j = 0; j < 4; j++)
            for (size_t k = 0; k < 5; k++)
                for (int p = 0; p < 4; p++)
                    run_case(rows_l[i], cols_l[j], ntok_l[k], p);

    printf("qk_gemm : %ld verifications, %ld echec(s)\n", checks, failures);
    return failures ? 1 : 0;
}
