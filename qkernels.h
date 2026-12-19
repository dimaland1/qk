/*
 * qkernels — produits scalaires SIMD pour l'inférence CPU quantifiée.
 *
 * Formats :
 *   INT8  : int8_t / uint8_t, un élément par octet.
 *   INT4  : deux éléments signés (complément à deux, [-8, 7]) par octet,
 *           l'élément 2j dans le quartet bas, 2j+1 dans le quartet haut.
 *   Q4/Q8 : blocs de 32 poids avec échelle fp16, disposition identique à
 *           block_q4_0 / block_q8_0 de GGML (llama.cpp).
 *
 * Tous les noyaux entiers sont exacts modulo 2^32 pour TOUTES les entrées
 * (y compris -128), sauf dot_s8s8_sym qui exige b[i] != -128.
 */
#ifndef QKERNELS_H
#define QKERNELS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QK_BLOCK 32

#ifdef __cplusplus
#define QK_STATIC_ASSERT static_assert
#else
#define QK_STATIC_ASSERT _Static_assert
#endif

/* Q4 : valeur = ((quartet) - 8) * d. Quartets bas = éléments 0..15 du bloc,
 * quartets hauts = éléments 16..31. */
typedef struct {
    uint16_t d;                /* échelle, IEEE fp16 */
    uint8_t  qs[QK_BLOCK / 2];
} qk_block_q4;

/* Q8 : valeur = qs[i] * d. */
typedef struct {
    uint16_t d;                /* échelle, IEEE fp16 */
    int8_t   qs[QK_BLOCK];
} qk_block_q8;

QK_STATIC_ASSERT(sizeof(qk_block_q4) == 18, "qk_block_q4: taille inattendue");
QK_STATIC_ASSERT(sizeof(qk_block_q8) == 34, "qk_block_q8: taille inattendue");

typedef struct qk_ops {
    const char *name;

    /* sum a[i]*b[i], int8 x int8. Exact pour toute entrée. */
    int32_t (*dot_s8s8)(const int8_t *a, const int8_t *b, size_t n);

    /* Idem, mais PRÉCONDITION : b[i] dans [-127, 127] (quantification
     * symétrique). Résultat indéfini si b contient -128. */
    int32_t (*dot_s8s8_sym)(const int8_t *a, const int8_t *b, size_t n);

    /* sum a[i]*b[i], uint8 (activations) x int8 (poids). Exact. */
    int32_t (*dot_u8s8)(const uint8_t *a, const int8_t *b, size_t n);

    /* Poids INT4 empaquetés x activations INT8. w4 contient (n+1)/2 octets ;
     * si n est impair, le quartet haut du dernier octet est ignoré. Exact. */
    int32_t (*dot_s4s8)(const uint8_t *w4, const int8_t *x, size_t n);

    /* Produit scalaire déquantifié de nblocks blocs Q4 x Q8 (flottant). */
    float (*dot_q4q8)(const qk_block_q4 *w, const qk_block_q8 *x, size_t nblocks);
} qk_ops;

extern const qk_ops qk_ops_scalar;
#if defined(__x86_64__)
extern const qk_ops qk_ops_avx2;        /* AVX2 + FMA + F16C */
extern const qk_ops qk_ops_avx512vnni;  /* AVX-512 F/BW/VL/VNNI + FMA + F16C */
#endif

/* Meilleure implémentation utilisable sur ce processeur (détection à l'exécution). */
const qk_ops *qk_best(void);

/* Remplit out[] avec toutes les implémentations utilisables ici, de la plus
 * lente à la plus rapide. Renvoie leur nombre (au plus max). */
size_t qk_available(const qk_ops **out, size_t max);

/* Conversion fp16 -> fp32 portable (sans F16C). */
static inline float qk_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;

    if (exp == 0) {
        if (man == 0) {
            bits = sign;                               /* zéro signé */
        } else {                                       /* dénormalisé */
            uint32_t e = 0;
            man <<= 1;
            while (!(man & 0x400u)) { man <<= 1; e++; }
            bits = sign | ((112u - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);       /* inf / NaN */
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

#ifdef __cplusplus
}
#endif
#endif /* QKERNELS_H */
