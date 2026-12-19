/*
 * qk_gemm — matrice Q4 x lot de mots (lecture du prompt), AVX-512 VNNI.
 *
 * Même calcul que le produit Q4_0 x Q8_0 de GGML, mais organisé pour que la
 * boucle centrale ne fasse QUE des multiplications :
 *
 *   - Poids : 16 lignes entrelacées par paquets de 4 colonnes. Un registre de
 *     64 octets contient alors, pour 16 lignes, les 4 mêmes colonnes ; chaque
 *     case de 32 bits appartient à une ligne.
 *   - Activations : laissées telles quelles. Les 4 activations correspondantes
 *     sont diffusées dans les 16 cases directement par l'instruction
 *     (opérande mémoire "broadcast" de vpdpbusd) : aucun réarrangement.
 *   - Signes : le quartet Q4 brut u = w + 8 est déjà non signé. Le terme
 *     -8 * somme(x) ne dépend que du mot et du bloc : il est calculé une fois
 *     par mot et sert de valeur initiale à l'accumulateur.
 *
 * Coût par (16 lignes x 1 mot x 1 bloc de 32) : 8 vpdpbusd + 4 instructions.
 */
#ifndef QK_GEMM_H
#define QK_GEMM_H

#include "qkernels.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QK_GR 16   /* lignes par groupe */
#define QK_GT 16   /* mots par groupe   */

/* 16 lignes x 1 bloc de 32 colonnes. Même densité que Q4_0 (18 octets / 32 poids).
 * qs[64*k + 4*r + c] = octet (4k + c) du bloc Q4_0 de la ligne r :
 *   quartet bas  -> colonne 4k + c        (groupe de colonnes k)
 *   quartet haut -> colonne 16 + 4k + c   (groupe de colonnes k + 4) */
typedef struct {
    uint16_t d[QK_GR];
    uint8_t  qs[QK_GR * 16];
} qk_q4x16;

/* 16 mots x 1 bloc de 32 colonnes, quantifiés comme Q8_0. */
typedef struct {
    int8_t  x[QK_GT][QK_BLOCK];
    float   dx[QK_GT];          /* échelle du bloc (passée par fp16, comme Q8_0) */
    int32_t nb[QK_GT];          /* -8 * somme(x) : correction de signe */
} qk_act16;

QK_STATIC_ASSERT(sizeof(qk_q4x16) == 288, "qk_q4x16");
QK_STATIC_ASSERT(sizeof(qk_act16) == 640, "qk_act16");

/* Nombre d'éléments à allouer. rows % 16 == 0 et cols % 32 == 0 exigés. */
static inline size_t qk_q4x16_count(size_t rows, size_t cols) { return (rows / QK_GR) * (cols / QK_BLOCK); }
static inline size_t qk_act16_count(size_t ntok, size_t cols) { return ((ntok + QK_GT - 1) / QK_GT) * (cols / QK_BLOCK); }

/* src : matrice Q4 ligne par ligne (rows * cols/32 blocs). Fait une fois au chargement. */
void qk_repack_q4x16(const qk_block_q4 *src, size_t rows, size_t cols, qk_q4x16 *dst);

/* x : ntok lignes de cols flottants. Quantifie et range par (groupe de mots, bloc). */
void qk_pack_act16(const float *x, size_t ntok, size_t cols, qk_act16 *dst);

/* out[t * out_stride + r] = somme_c W[r][c] * X[t][c], pour les groupes de
 * lignes [rg_begin, rg_end). Sans état partagé : appelable depuis plusieurs threads
 * sur des intervalles disjoints. */
void qk_gemm_q4x16(const qk_q4x16 *w, size_t cols, const qk_act16 *a, size_t ntok,
                   float *out, size_t out_stride, size_t rg_begin, size_t rg_end);

#ifdef __cplusplus
}
#endif
#endif
