/*
 * Noyaux AVX2 (+ FMA, F16C). À compiler avec -mavx2 -mfma -mf16c.
 *
 * Point clé : vpmaddubsw (u8 x s8 -> somme de 2 produits en int16) SATURE.
 * Chaque noyau ci-dessous justifie donc sa plage de valeurs.
 */
#include "qkernels.h"

#if defined(__x86_64__)
#include <immintrin.h>

static inline int32_t hsum_epi32(__m256i v)
{
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float hsum_ps(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* int8 x int8, exact pour toute entrée.
 * On élargit en int16 puis vpmaddwd : |a*b| <= 16384, la somme de deux
 * produits tient largement en int32. 16 éléments par vpmaddwd. */
static int32_t dot_s8s8(const int8_t *a, const int8_t *b, size_t n)
{
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i)));
        __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + i + 16)));
        __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
    }
    uint32_t acc = (uint32_t)hsum_epi32(_mm256_add_epi32(acc0, acc1));
    for (; i < n; i++)
        acc += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)acc;
}

/* int8 x int8 avec b dans [-127, 127] : 32 éléments par vpmaddubsw.
 *   |a| en non signé (abs(-128) = 0x80 = 128, correct en u8),
 *   sign(b, a) reporte le signe de a sur b. Sans -128 dans b, la négation
 *   ne déborde pas et |somme de paire| <= 2*128*127 = 32512 < 32767. */
static int32_t dot_s8s8_sym(const int8_t *a, const int8_t *b, size_t n)
{
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        __m256i va  = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb  = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(va), _mm256_sign_epi8(vb, va));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
    }
    uint32_t r = (uint32_t)hsum_epi32(acc);
    for (; i < n; i++)
        r += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)r;
}

/* uint8 x int8, exact. vpmaddubsw saturerait ici (2*255*127 > 32767),
 * donc élargissement en int16 + vpmaddwd. */
static int32_t dot_u8s8(const uint8_t *a, const int8_t *b, size_t n)
{
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i)));
        __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(a + i + 16)));
        __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
    }
    uint32_t acc = (uint32_t)hsum_epi32(_mm256_add_epi32(acc0, acc1));
    for (; i < n; i++)
        acc += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)acc;
}

/* INT4 empaqueté x int8, exact. 32 éléments (16 octets empaquetés) par tour.
 *
 * Dépaquetage : chaque octet B = hi<<4 | lo est étendu en mot de 16 bits v ;
 * (v | v<<4) & 0x0F0F place lo dans l'octet bas et hi dans l'octet haut,
 * soit les quartets dans l'ordre des éléments.
 *
 * Produit : c'est x qu'on passe en valeur absolue (128 tient en u8) et w qui
 * reçoit le signe de x ; w est dans [-8, 7], sa négation ne déborde jamais.
 * |somme de paire| <= 2*128*8 = 2048 : aucune saturation. */
static int32_t dot_s4s8(const uint8_t *w4, const int8_t *x, size_t n)
{
    const __m256i m0f   = _mm256_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones  = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(w4 + i / 2)));
        v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi16(v, 4)), m0f);
        __m256i w   = _mm256_sub_epi8(_mm256_xor_si256(v, eight), eight); /* signe 4 bits */
        __m256i vx  = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(vx), _mm256_sign_epi8(w, vx));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
    }
    uint32_t r = (uint32_t)hsum_epi32(acc);
    for (; i < n; i++) {
        uint32_t nib = (i & 1) ? (uint32_t)(w4[i >> 1] >> 4) : (uint32_t)(w4[i >> 1] & 0x0F);
        r += (uint32_t)(((int32_t)(nib ^ 8u) - 8) * (int32_t)x[i]);
    }
    return (int32_t)r;
}

/* Somme entière d'un bloc Q4 x Q8, répartie sur 8 voies int32. */
static inline __m256i q4q8_block(const qk_block_q4 *w, const qk_block_q8 *x)
{
    const __m256i m0f   = _mm256_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones  = _mm256_set1_epi16(1);

    /* Disposition Q4 : quartets bas = éléments 0..15, hauts = 16..31.
     * Aucun entrelacement à défaire : un décalage et un masque suffisent. */
    __m128i p  = _mm_loadu_si128((const __m128i *)w->qs);
    __m256i q  = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), m0f);
    q = _mm256_sub_epi8(q, eight);                                  /* [-8, 7] */
    __m256i vx  = _mm256_loadu_si256((const __m256i *)x->qs);
    __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(vx), _mm256_sign_epi8(q, vx));
    return _mm256_madd_epi16(p16, ones);
}

static inline __m256 q4q8_scale(const qk_block_q4 *w, const qk_block_q8 *x)
{
    return _mm256_set1_ps(_cvtsh_ss(w->d) * _cvtsh_ss(x->d));
}

/* Deux accumulateurs flottants : la chaîne de dépendance du FMA (4 cycles)
 * limiterait sinon le débit à un bloc par latence de FMA. */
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
    return hsum_ps(_mm256_add_ps(acc0, acc1));
}

const qk_ops qk_ops_avx2 = {
    .name         = "avx2",
    .dot_s8s8     = dot_s8s8,
    .dot_s8s8_sym = dot_s8s8_sym,
    .dot_u8s8     = dot_u8s8,
    .dot_s4s8     = dot_s4s8,
    .dot_q4q8     = dot_q4q8,
};

#endif /* __x86_64__ */
