/* Sélection de l'implémentation à l'exécution. Compilé SANS option -m...,
 * pour que ce code tourne sur n'importe quel x86-64. */
#include "qkernels.h"

size_t qk_available(const qk_ops **out, size_t max)
{
    size_t n = 0;
    if (n < max) out[n++] = &qk_ops_scalar;

#if defined(__x86_64__)
    __builtin_cpu_init();
    /* __builtin_cpu_supports vérifie aussi que l'OS sauvegarde l'état AVX/AVX-512. */
    int avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
               __builtin_cpu_supports("f16c");
    int vnni = avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
    if (avx2 && n < max) out[n++] = &qk_ops_avx2;
    if (vnni && n < max) out[n++] = &qk_ops_avx512vnni;
#endif
    return n;
}

const qk_ops *qk_best(void)
{
    static const qk_ops *best;          /* résultat idempotent : course bénigne */
    if (!best) {
        const qk_ops *all[8];
        size_t n = qk_available(all, 8);
        best = all[n - 1];
    }
    return best;
}
