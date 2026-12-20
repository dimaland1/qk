/* Voir qk_gemm.h. À compiler avec
 *   -O3 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mfma -mf16c */
#include "qk_gemm.h"

#include <immintrin.h>

void qk_repack_q4x16(const qk_block_q4 *src, size_t rows, size_t cols, qk_q4x16 *dst)
{
    size_t nb = cols / QK_BLOCK;
    for (size_t rg = 0; rg < rows / QK_GR; rg++) {
        for (size_t b = 0; b < nb; b++) {
            qk_q4x16 *o = &dst[rg * nb + b];
            for (size_t r = 0; r < QK_GR; r++) {
                const qk_block_q4 *in = &src[(rg * QK_GR + r) * nb + b];
                o->d[r] = in->d;
                for (size_t k = 0; k < 4; k++)
                    for (size_t c = 0; c < 4; c++)
                        o->qs[64 * k + 4 * r + c] = in->qs[4 * k + c];
            }
        }
    }
}

void qk_pack_act16(const float *x, size_t ntok, size_t cols, qk_act16 *dst)
{
    size_t nb = cols / QK_BLOCK;
    size_t ngroups = (ntok + QK_GT - 1) / QK_GT;

    for (size_t g = 0; g < ngroups; g++) {
        for (size_t t = 0; t < QK_GT; t++) {
            size_t tok = g * QK_GT + t;
            for (size_t b = 0; b < nb; b++) {
                qk_act16 *o = &dst[g * nb + b];
                if (tok >= ntok) {                       /* mot de remplissage */
                    memset(o->x[t], 0, QK_BLOCK);
                    o->dx[t] = 0.0f;
                    o->nb[t] = 0;
                    continue;
                }
                const float *v = x + tok * cols + b * QK_BLOCK;
                __m512 v0 = _mm512_loadu_ps(v);
                __m512 v1 = _mm512_loadu_ps(v + 16);
                float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
                float d  = amax / 127.0f;
                float id = d != 0.0f ? 1.0f / d : 0.0f;
                __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, _mm512_set1_ps(id)));
                __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, _mm512_set1_ps(id)));
                _mm_storeu_si128((__m128i *)(o->x[t]),      _mm512_cvtepi32_epi8(q0));
                _mm_storeu_si128((__m128i *)(o->x[t] + 16), _mm512_cvtepi32_epi8(q1));
                o->dx[t] = _cvtsh_ss(_cvtss_sh(d, 0));
                o->nb[t] = -8 * _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
            }
        }
    }
}

static inline __m512i bc4(const int8_t *p)
{
    int32_t v;
    memcpy(&v, p, 4);
    return _mm512_set1_epi32(v);        /* replié en opérande {1to16} de vpdpbusd */
}

/* Un mot contre les 8 registres de poids du bloc courant (16 lignes x 32 colonnes).
 * L'accumulateur part de -8*somme(x) ; 8 vpdpbusd ; puis mise à l'échelle. */
#define QK_TOK(t)                                                                        \
    do {                                                                                 \
        const int8_t *xt = a[b].x[t];                                                    \
        __m512i s = _mm512_set1_epi32(a[b].nb[t]);                                       \
        s = _mm512_dpbusd_epi32(s, w0, bc4(xt));                                         \
        s = _mm512_dpbusd_epi32(s, w1, bc4(xt + 4));                                     \
        s = _mm512_dpbusd_epi32(s, w2, bc4(xt + 8));                                     \
        s = _mm512_dpbusd_epi32(s, w3, bc4(xt + 12));                                    \
        s = _mm512_dpbusd_epi32(s, w4, bc4(xt + 16));                                    \
        s = _mm512_dpbusd_epi32(s, w5, bc4(xt + 20));                                    \
        s = _mm512_dpbusd_epi32(s, w6, bc4(xt + 24));                                    \
        s = _mm512_dpbusd_epi32(s, w7, bc4(xt + 28));                                    \
        f##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s),                                    \
                               _mm512_mul_ps(dw, _mm512_set1_ps(a[b].dx[t])), f##t);     \
    } while (0)

/* 16 lignes x 16 mots, toutes les colonnes. */
static void gemm_16x16(const qk_q4x16 *w, const qk_act16 *a, size_t nb,
                       float *out, size_t out_stride, size_t nvalid)
{
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;
    __m512 f8 = f0, f9 = f0, f10 = f0, f11 = f0, f12 = f0, f13 = f0, f14 = f0, f15 = f0;

    for (size_t b = 0; b < nb; b++) {
        __m512i p0 = _mm512_loadu_si512(w[b].qs);
        __m512i p1 = _mm512_loadu_si512(w[b].qs + 64);
        __m512i p2 = _mm512_loadu_si512(w[b].qs + 128);
        __m512i p3 = _mm512_loadu_si512(w[b].qs + 192);
        __m512i w0 = _mm512_and_si512(p0, m0f);
        __m512i w1 = _mm512_and_si512(p1, m0f);
        __m512i w2 = _mm512_and_si512(p2, m0f);
        __m512i w3 = _mm512_and_si512(p3, m0f);
        __m512i w4 = _mm512_and_si512(_mm512_srli_epi16(p0, 4), m0f);
        __m512i w5 = _mm512_and_si512(_mm512_srli_epi16(p1, 4), m0f);
        __m512i w6 = _mm512_and_si512(_mm512_srli_epi16(p2, 4), m0f);
        __m512i w7 = _mm512_and_si512(_mm512_srli_epi16(p3, 4), m0f);
        __m512  dw = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)w[b].d));

        QK_TOK(0);  QK_TOK(1);  QK_TOK(2);  QK_TOK(3);
        QK_TOK(4);  QK_TOK(5);  QK_TOK(6);  QK_TOK(7);
        QK_TOK(8);  QK_TOK(9);  QK_TOK(10); QK_TOK(11);
        QK_TOK(12); QK_TOK(13); QK_TOK(14); QK_TOK(15);
    }

    __m512 f[QK_GT] = { f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15 };
    for (size_t t = 0; t < nvalid; t++)
        _mm512_storeu_ps(out + t * out_stride, f[t]);
}

void qk_gemm_q4x16(const qk_q4x16 *w, size_t cols, const qk_act16 *a, size_t ntok,
                   float *out, size_t out_stride, size_t rg_begin, size_t rg_end)
{
    size_t nb = cols / QK_BLOCK;
    size_t ngroups = (ntok + QK_GT - 1) / QK_GT;

    /* Découpage pour le cache : on prend un paquet de groupes de lignes dont
     * les poids tiennent dans ~256 Ko (cache L2), et on fait défiler tous les
     * mots dessus avant de passer au paquet suivant. Les poids ne sont ainsi
     * lus en mémoire vive qu'une seule fois pour tout le lot de mots. */
    size_t chunk = (256u * 1024u) / (nb * sizeof(qk_q4x16));
    if (chunk == 0) chunk = 1;

    for (size_t c0 = rg_begin; c0 < rg_end; c0 += chunk) {
        size_t c1 = c0 + chunk < rg_end ? c0 + chunk : rg_end;
        for (size_t g = 0; g < ngroups; g++) {
            size_t t0 = g * QK_GT;
            size_t nvalid = ntok - t0 < QK_GT ? ntok - t0 : QK_GT;
            for (size_t rg = c0; rg < c1; rg++)
                gemm_16x16(w + rg * nb, a + g * nb, nb,
                           out + t0 * out_stride + rg * QK_GR, out_stride, nvalid);
        }
    }
}
