/*
 * Référence scalaire. C'est la définition de ce que chaque noyau doit calculer.
 *
 * Ce fichier est compilé deux fois par build.ps1 :
 *   - sans vectorisation (-fno-tree-vectorize)        -> qk_ops_scalar
 *   - avec -O3 -march=native -DQK_IMPL=autovec         -> qk_ops_autovec
 *     (uniquement pour le banc de mesure : montre ce que le compilateur
 *      obtient seul à partir de ce même code).
 */
#include "qkernels.h"

#ifndef QK_IMPL
#define QK_IMPL scalar
#endif
#define QK_CAT_(a, b) a##b
#define QK_CAT(a, b)  QK_CAT_(a, b)
#define QK_STR_(x)    #x
#define QK_STR(x)     QK_STR_(x)

/* Les sommes sont accumulées en uint32_t : le résultat est exact modulo 2^32,
 * sans comportement indéfini en cas de dépassement. */

static int32_t dot_s8s8(const int8_t *a, const int8_t *b, size_t n)
{
    uint32_t acc = 0;
    for (size_t i = 0; i < n; i++)
        acc += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)acc;
}

static int32_t dot_u8s8(const uint8_t *a, const int8_t *b, size_t n)
{
    uint32_t acc = 0;
    for (size_t i = 0; i < n; i++)
        acc += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)acc;
}

static int32_t dot_s4s8(const uint8_t *w4, const int8_t *x, size_t n)
{
    uint32_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t nib = (i & 1) ? (uint32_t)(w4[i >> 1] >> 4) : (uint32_t)(w4[i >> 1] & 0x0F);
        int32_t  w   = (int32_t)(nib ^ 8u) - 8;      /* extension de signe 4 bits */
        acc += (uint32_t)(w * (int32_t)x[i]);
    }
    return (int32_t)acc;
}

static float dot_q4q8(const qk_block_q4 *w, const qk_block_q8 *x, size_t nblocks)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nblocks; b++) {
        int32_t isum = 0;
        for (int j = 0; j < QK_BLOCK / 2; j++) {
            int32_t lo = (int32_t)(w[b].qs[j] & 0x0F) - 8;
            int32_t hi = (int32_t)(w[b].qs[j] >> 4) - 8;
            isum += lo * x[b].qs[j] + hi * x[b].qs[j + QK_BLOCK / 2];
        }
        sum += (float)isum * (qk_f16_to_f32(w[b].d) * qk_f16_to_f32(x[b].d));
    }
    return sum;
}

const qk_ops QK_CAT(qk_ops_, QK_IMPL) = {
    .name         = QK_STR(QK_IMPL),
    .dot_s8s8     = dot_s8s8,
    .dot_s8s8_sym = dot_s8s8,
    .dot_u8s8     = dot_u8s8,
    .dot_s4s8     = dot_s4s8,
    .dot_q4q8     = dot_q4q8,
};
