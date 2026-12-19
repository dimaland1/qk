/*
 * Tests d'exactitude.
 *
 * - Chaque implémentation est comparée à une référence indépendante écrite
 *   ici (en int64 / double), pas seulement au scalaire de la bibliothèque.
 * - Tous les tampons se terminent juste avant une page inaccessible : la
 *   moindre lecture au-delà de la fin fait planter le test.
 * - Les motifs incluent les pires cas de saturation (-128 x -128, 255 x 127...).
 */
#include "qkernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#endif

/* ---- tampons gardés -------------------------------------------------- */

/* Renvoie la FIN d'une zone de `cap` octets accessibles, immédiatement
 * suivie d'une page interdite. Un tampon de s octets s'obtient par fin - s. */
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

/* ---- aléa ------------------------------------------------------------ */

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void)
{
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

#define NPAT 5

static void fill_s8(int8_t *p, size_t n, int pat)
{
    static const int8_t ext[6] = { -128, -127, -1, 0, 1, 127 };
    for (size_t i = 0; i < n; i++) {
        switch (pat) {
        case 0:  p[i] = (int8_t)(rnd() >> 24); break;
        case 1:  p[i] = -128; break;
        case 2:  p[i] = 127; break;
        case 3:  p[i] = ext[(rnd() >> 24) % 6]; break;
        default: p[i] = (i & 1) ? 127 : -128; break;
        }
    }
}

static void fill_u8(uint8_t *p, size_t n, int pat)
{
    static const uint8_t ext[5] = { 0, 1, 127, 128, 255 };
    for (size_t i = 0; i < n; i++) {
        switch (pat) {
        case 0:  p[i] = (uint8_t)(rnd() >> 24); break;
        case 1:  p[i] = 255; break;
        case 2:  p[i] = 128; break;
        case 3:  p[i] = ext[(rnd() >> 24) % 5]; break;
        default: p[i] = (i & 1) ? 255 : 0; break;
        }
    }
}

static void fill_nib(uint8_t *p, size_t nbytes, int pat)
{
    for (size_t i = 0; i < nbytes; i++) {
        switch (pat) {
        case 0:  p[i] = (uint8_t)(rnd() >> 24); break;
        case 1:  p[i] = 0x88; break;   /* complément à deux : -8, -8 */
        case 2:  p[i] = 0x77; break;   /*  7,  7 */
        case 3:  p[i] = 0x00; break;
        default: p[i] = (i & 1) ? 0x87 : 0xF0; break;
        }
    }
}

/* fp16 normal aléatoire, signe quelconque, magnitude 2^-7 .. 2^4 */
static uint16_t rnd_f16(void)
{
    uint64_t r = rnd();
    uint16_t sign = (uint16_t)((r & 1) << 15);
    uint16_t exp  = (uint16_t)(8 + (r >> 8) % 11);
    uint16_t man  = (uint16_t)((r >> 20) & 0x3FF);
    return (uint16_t)(sign | (exp << 10) | man);
}

/* ---- références indépendantes ---------------------------------------- */

static int32_t wrap32(int64_t s) { return (int32_t)(uint32_t)(uint64_t)s; }

static int32_t ref_s8s8(const int8_t *a, const int8_t *b, size_t n)
{
    int64_t s = 0;
    for (size_t i = 0; i < n; i++) s += (int64_t)a[i] * b[i];
    return wrap32(s);
}

static int32_t ref_u8s8(const uint8_t *a, const int8_t *b, size_t n)
{
    int64_t s = 0;
    for (size_t i = 0; i < n; i++) s += (int64_t)a[i] * b[i];
    return wrap32(s);
}

static int nib_s4(const uint8_t *w4, size_t i)
{
    int nib = (w4[i / 2] >> ((i % 2) * 4)) & 0xF;
    return nib >= 8 ? nib - 16 : nib;
}

static int32_t ref_s4s8(const uint8_t *w4, const int8_t *x, size_t n)
{
    int64_t s = 0;
    for (size_t i = 0; i < n; i++) s += (int64_t)nib_s4(w4, i) * x[i];
    return wrap32(s);
}

/* Renvoie la valeur de référence ; *abssum reçoit la somme des |termes|,
 * qui borne l'erreur d'arrondi admissible. */
static double ref_q4q8(const qk_block_q4 *w, const qk_block_q8 *x, size_t nb, double *abssum)
{
    double s = 0, as = 0;
    for (size_t b = 0; b < nb; b++) {
        double d = (double)qk_f16_to_f32(w[b].d) * (double)qk_f16_to_f32(x[b].d);
        for (int j = 0; j < QK_BLOCK; j++) {
            int q = (j < 16) ? (w[b].qs[j] & 0xF) : (w[b].qs[j - 16] >> 4);
            double t = (double)((q - 8) * x[b].qs[j]) * d;
            s += t;
            as += fabs(t);
        }
    }
    *abssum = as;
    return s;
}

/* ---- infrastructure --------------------------------------------------- */

static long checks, failures;

static void expect_i32(const char *impl, const char *kernel, size_t n, int pa, int pb,
                       int32_t got, int32_t want)
{
    checks++;
    if (got != want) {
        if (failures++ < 20)
            printf("ECHEC %-10s %-12s n=%zu motifs=%d/%d : obtenu %d, attendu %d\n",
                   impl, kernel, n, pa, pb, (int)got, (int)want);
    }
}

static const size_t big_sizes[] = { 511, 512, 513, 1000, 4096, 4097, 65537, 300001 };
#define NBIG (sizeof big_sizes / sizeof big_sizes[0])
#define NSMALL 261
#define MAXN 300001

static size_t size_at(size_t k) { return k < NSMALL ? k : big_sizes[k - NSMALL]; }

/* ---- tests ------------------------------------------------------------ */

static void test_int_kernels(const qk_ops *ops)
{
    uint8_t *end_a = guard_end(MAXN);
    uint8_t *end_b = guard_end(MAXN);

    for (size_t k = 0; k < NSMALL + NBIG; k++) {
        size_t n = size_at(k);
        int8_t  *a  = (int8_t *)(end_a - n);
        uint8_t *au = end_a - n;
        int8_t  *b  = (int8_t *)(end_b - n);
        uint8_t *w4 = end_a - (n + 1) / 2;

        for (int pa = 0; pa < NPAT; pa++) {
            for (int pb = 0; pb < NPAT; pb++) {
                fill_s8(b, n, pb);

                fill_s8(a, n, pa);
                expect_i32(ops->name, "dot_s8s8", n, pa, pb, ops->dot_s8s8(a, b, n), ref_s8s8(a, b, n));

                fill_u8(au, n, pa);
                expect_i32(ops->name, "dot_u8s8", n, pa, pb, ops->dot_u8s8(au, b, n), ref_u8s8(au, b, n));

                fill_nib(w4, (n + 1) / 2, pa);
                expect_i32(ops->name, "dot_s4s8", n, pa, pb, ops->dot_s4s8(w4, b, n), ref_s4s8(w4, b, n));

                /* variante symétrique : b sans -128, a quelconque */
                fill_s8(a, n, pa);
                for (size_t i = 0; i < n; i++) if (b[i] == -128) b[i] = -127;
                expect_i32(ops->name, "dot_s8s8_sym", n, pa, pb, ops->dot_s8s8_sym(a, b, n), ref_s8s8(a, b, n));
            }
        }
    }
}

static void test_q4q8(const qk_ops *ops)
{
    static const size_t nbs[] = { 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 33, 64, 127, 1000, 4097 };
    const size_t maxnb = 4097;
    uint8_t *end_w = guard_end(maxnb * sizeof(qk_block_q4));
    uint8_t *end_x = guard_end(maxnb * sizeof(qk_block_q8));

    for (size_t k = 0; k < sizeof nbs / sizeof nbs[0]; k++) {
        size_t nb = nbs[k];
        qk_block_q4 *w = (qk_block_q4 *)(end_w - nb * sizeof(qk_block_q4));
        qk_block_q8 *x = (qk_block_q8 *)(end_x - nb * sizeof(qk_block_q8));

        for (int pw = 0; pw < NPAT; pw++) {
            for (int px = 0; px < NPAT; px++) {
                for (size_t b = 0; b < nb; b++) {
                    w[b].d = rnd_f16();
                    x[b].d = rnd_f16();
                    fill_nib(w[b].qs, sizeof w[b].qs, pw);
                    fill_s8(x[b].qs, sizeof x[b].qs, px);
                }
                double as;
                double want = ref_q4q8(w, x, nb, &as);
                double got  = (double)ops->dot_q4q8(w, x, nb);
                double tol  = (double)(nb + 8) * 0x1p-22 * as;
                checks++;
                if (!(fabs(got - want) <= tol)) {
                    if (failures++ < 20)
                        printf("ECHEC %-10s dot_q4q8     nb=%zu motifs=%d/%d : obtenu %.9g, attendu %.9g (tol %.3g)\n",
                               ops->name, nb, pw, px, got, want, tol);
                }
            }
        }
    }
}

/* Valeurs calculées à la main : fixent la sémantique des formats
 * indépendamment de tout le code ci-dessus. */
static void test_known_answers(const qk_ops *ops)
{
    /* INT4 : 0x21 -> (1, 2) ; 0xF8 -> (-8, -1). 1*10 + 2*20 - 8*30 - 1*40 = -230 */
    const uint8_t w4[2] = { 0x21, 0xF8 };
    const int8_t  x4[4] = { 10, 20, 30, 40 };
    expect_i32(ops->name, "connu s4s8", 4, 0, 0, ops->dot_s4s8(w4, x4, 4), -230);
    /* n impair : le quartet haut du dernier octet (-1) est ignoré -> -190 */
    expect_i32(ops->name, "connu s4s8", 3, 0, 0, ops->dot_s4s8(w4, x4, 3), -190);

    /* INT8 : -128 * -128 + 127 * -128 = 128 */
    const int8_t a[2] = { -128, 127 }, b[2] = { -128, -128 };
    expect_i32(ops->name, "connu s8s8", 2, 0, 0, ops->dot_s8s8(a, b, 2), 128);
    const uint8_t au[2] = { 255, 255 };
    const int8_t  bu[2] = { 127, 127 };
    expect_i32(ops->name, "connu u8s8", 2, 0, 0, ops->dot_u8s8(au, bu, 2), 64770);

    /* Q4 : octets 0x9A -> quartet bas 10 (=+2) pour les éléments 0..15,
     * quartet haut 9 (=+1) pour 16..31. x = 3 puis 5.
     * (16*2*3 + 16*1*5) * 1.0 * 0.5 = 88 */
    qk_block_q4 w; qk_block_q8 x;
    w.d = 0x3C00;                       /* 1.0 */
    x.d = 0x3800;                       /* 0.5 */
    for (int j = 0; j < 16; j++) { w.qs[j] = 0x9A; x.qs[j] = 3; x.qs[j + 16] = 5; }
    checks++;
    float got = ops->dot_q4q8(&w, &x, 1);
    if (got != 88.0f) { failures++; printf("ECHEC %-10s connu q4q8 : obtenu %g, attendu 88\n", ops->name, got); }
}

#if defined(__x86_64__)
__attribute__((target("f16c")))
static void test_f16_exhaustive(void)
{
    for (uint32_t h = 0; h < 65536; h++) {
        float mine = qk_f16_to_f32((uint16_t)h);
        float hw   = _cvtsh_ss((unsigned short)h);
        checks++;
        if (isnan(hw) ? !isnan(mine) : memcmp(&mine, &hw, 4) != 0) {
            if (failures++ < 20) printf("ECHEC f16->f32 0x%04X : %a contre %a\n", (unsigned)h, mine, hw);
        }
    }
}
#endif

int main(void)
{
    const qk_ops *impls[8];
    size_t n = qk_available(impls, 8);

    printf("implementation retenue par qk_best() : %s\n", qk_best()->name);
#if defined(__x86_64__)
    if (__builtin_cpu_supports("f16c")) {
        long before = checks;
        test_f16_exhaustive();
        printf("  %-10s %7ld verifications (fp16 -> fp32, exhaustif contre F16C)\n", "f16", checks - before);
    }
#endif
    for (size_t i = 0; i < n; i++) {
        long before = checks;
        test_known_answers(impls[i]);
        test_int_kernels(impls[i]);
        test_q4q8(impls[i]);
        printf("  %-10s %7ld verifications\n", impls[i]->name, checks - before);
    }
    printf("%ld verifications, %ld echec(s)\n", checks, failures);
    return failures ? 1 : 0;
}
