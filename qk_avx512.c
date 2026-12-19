/*
 * Noyaux AVX-512 VNNI. À compiler avec
 *   -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mfma -mf16c
 *
 * vpdpbusd : acc32 += somme de 4 produits (u8 x s8), SANS saturation
 * intermédiaire. Il lui faut un opérande non signé ; quand les deux côtés
 * sont signés on biaise l'un d'eux puis on retire le biais :
 *     (a + 128) . b  -  128 * somme(b)  =  a . b
 * Toute l'arithmétique est modulo 2^32, donc exacte dès que le résultat
 * tient en int32, quelles que soient les entrées.
 *
 * Les fins de vecteur utilisent des chargements masqués (pas de lecture
 * hors tampon : les octets masqués ne provoquent pas de faute).
 */
#include "qkernels.h"

#if defined(__x86_64__)
#include <immintrin.h>

/* Masque des `rem` premiers octets, 1 <= rem <= 63. */
static inline __mmask64 tail_mask(size_t rem)
{
    return (__mmask64)((1ULL << rem) - 1ULL);
}

/* uint8 x int8 : le cas natif de vpdpbusd. 4 accumulateurs pour ne pas être
 * limité par la latence de l'instruction. */
static int32_t dot_u8s8(const uint8_t *a, const int8_t *b, size_t n)
{
    __m512i acc0 = _mm512_setzero_si512(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    size_t i = 0;

    for (; i + 256 <= n; i += 256) {
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(a + i),       _mm512_loadu_si512(b + i));
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(a + i + 64),  _mm512_loadu_si512(b + i + 64));
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(a + i + 128), _mm512_loadu_si512(b + i + 128));
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(a + i + 192), _mm512_loadu_si512(b + i + 192));
    }
    for (; i + 64 <= n; i += 64)
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
    if (i < n) {
        __mmask64 k = tail_mask(n - i);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_maskz_loadu_epi8(k, a + i),
                                         _mm512_maskz_loadu_epi8(k, b + i));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(acc0, acc1),
                                                    _mm512_add_epi32(acc2, acc3)));
}

/* int8 x int8, exact : a ^ 0x80 = a + 128 en non signé, biais 128*somme(b)
 * accumulé par un second vpdpbusd contre la constante 128.
 * En fin de vecteur, b masqué vaut 0 : ni produit ni biais parasites. */
static int32_t dot_s8s8(const int8_t *a, const int8_t *b, size_t n)
{
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    __m512i acc0 = _mm512_setzero_si512(), acc1 = acc0;
    __m512i bias0 = acc0, bias1 = acc0;
    size_t i = 0;

    for (; i + 128 <= n; i += 128) {
        __m512i a0 = _mm512_xor_si512(_mm512_loadu_si512(a + i), c80);
        __m512i a1 = _mm512_xor_si512(_mm512_loadu_si512(a + i + 64), c80);
        __m512i b0 = _mm512_loadu_si512(b + i);
        __m512i b1 = _mm512_loadu_si512(b + i + 64);
        acc0  = _mm512_dpbusd_epi32(acc0, a0, b0);
        acc1  = _mm512_dpbusd_epi32(acc1, a1, b1);
        bias0 = _mm512_dpbusd_epi32(bias0, c80, b0);
        bias1 = _mm512_dpbusd_epi32(bias1, c80, b1);
    }
    for (; i + 64 <= n; i += 64) {
        __m512i a0 = _mm512_xor_si512(_mm512_loadu_si512(a + i), c80);
        __m512i b0 = _mm512_loadu_si512(b + i);
        acc0  = _mm512_dpbusd_epi32(acc0, a0, b0);
        bias0 = _mm512_dpbusd_epi32(bias0, c80, b0);
    }
    if (i < n) {
        __mmask64 k = tail_mask(n - i);
        __m512i a0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(k, a + i), c80);
        __m512i b0 = _mm512_maskz_loadu_epi8(k, b + i);
        acc1  = _mm512_dpbusd_epi32(acc1, a0, b0);
        bias1 = _mm512_dpbusd_epi32(bias1, c80, b0);
    }
    __m512i acc  = _mm512_add_epi32(acc0, acc1);
    __m512i bias = _mm512_add_epi32(bias0, bias1);
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, bias));
}

/* INT4 empaqueté x int8, exact. 64 éléments (32 octets empaquetés) par tour.
 * u = quartet ^ 8 = w + 8 dans [0, 15] sert d'opérande non signé ;
 * on retire ensuite 8 * somme(x). */
static int32_t dot_s4s8(const uint8_t *w4, const int8_t *x, size_t n)
{
    const __m512i m0f   = _mm512_set1_epi8(0x0F);
    const __m512i eight = _mm512_set1_epi8(8);
    __m512i acc = _mm512_setzero_si512(), bias = acc;
    size_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(w4 + i / 2)));
        v = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi16(v, 4)), m0f);
        __m512i u  = _mm512_xor_si512(v, eight);
        __m512i vx = _mm512_loadu_si512(x + i);
        acc  = _mm512_dpbusd_epi32(acc, u, vx);
        bias = _mm512_dpbusd_epi32(bias, eight, vx);
    }
    if (i < n) {
        size_t rem    = n - i;                       /* 1..63 éléments   */
        size_t nbytes = (rem + 1) / 2;               /* 1..32 octets     */
        __mmask32 kw  = (__mmask32)((1ULL << nbytes) - 1ULL);
        __m512i v = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(kw, w4 + i / 2));
        v = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi16(v, 4)), m0f);
        __m512i u  = _mm512_xor_si512(v, eight);
        /* x masqué à 0 : un quartet haut excédentaire (n impair) ne compte pas. */
        __m512i vx = _mm512_maskz_loadu_epi8(tail_mask(rem), x + i);
        acc  = _mm512_dpbusd_epi32(acc, u, vx);
        bias = _mm512_dpbusd_epi32(bias, eight, vx);
    }
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, bias));
}

/* Somme entière d'un bloc Q4 x Q8 sur 8 voies int32 (VNNI 256 bits : un
 * bloc fait exactement 32 éléments). Le quartet brut u = w + 8 est déjà non
 * signé ; on retire 8 * somme(x). */
static inline __m256i q4q8_block(const qk_block_q4 *w, const qk_block_q8 *x)
{
    const __m256i m0f   = _mm256_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i zero  = _mm256_setzero_si256();

    __m128i p  = _mm_loadu_si128((const __m128i *)w->qs);
    __m256i u  = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), m0f);
    __m256i vx = _mm256_loadu_si256((const __m256i *)x->qs);
    return _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, u, vx),
                            _mm256_dpbusd_epi32(zero, eight, vx));
}

static inline __m256 q4q8_scale(const qk_block_q4 *w, const qk_block_q8 *x)
{
    return _mm256_set1_ps(_cvtsh_ss(w->d) * _cvtsh_ss(x->d));
}

static float dot_q4q8(const qk_block_q4 *w, const qk_block_q8 *x, size_t nblocks)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t b = 0;

    for (; b + 2 <= nblocks; b += 2) {
        acc0 = _mm256_fmadd_ps(q4q8_scale(w + b, x + b),
                               _mm256_cvtepi32_ps(q4q8_block(w + b, x + b)), acc0);
        acc1 = _mm256_fmadd_ps(q4q8_scale(w + b + 1, x + b + 1),
                               _mm256_cvtepi32_ps(q4q8_block(w + b + 1, x + b + 1)), acc1);
    }
    if (b < nblocks)
        acc0 = _mm256_fmadd_ps(q4q8_scale(w + b, x + b),
                               _mm256_cvtepi32_ps(q4q8_block(w + b, x + b)), acc0);

    __m256 v = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

const qk_ops qk_ops_avx512vnni = {
    .name         = "avx512vnni",
    .dot_s8s8     = dot_s8s8,
    .dot_s8s8_sym = dot_s8s8,   /* déjà exact : pas besoin de la variante restreinte */
    .dot_u8s8     = dot_u8s8,
    .dot_s4s8     = dot_s4s8,
    .dot_q4q8     = dot_q4q8,
};

#endif /* __x86_64__ */
