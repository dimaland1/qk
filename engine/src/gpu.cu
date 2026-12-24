// The products of qk on an NVIDIA card. Compiled once to PTX (text the driver turns into code
// for the card it finds) and carried inside the executable:
//
//   nvcc -ptx -O3 -fmad=false -arch=sm_61 gpu.cu -o gpu.ptx
//
// Each function returns exactly the bits of the reference kernel in kernels.rs (`Simple`): the
// core of every product is in integers, hence exact, and the floating-point sums are made in
// the same order. `-fmad=false` matters: without it the compiler would
// merge a product and a sum into one rounding, and the bits would differ from the processor's.

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

// IEEE 16-bit float -> 32-bit (weights.rs, `f16`).
__device__ __forceinline__ float half(u32 h)
{
    u32 sign = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        float f = (float)m * 5.9604644775390625e-8f; // m × 2^-24, exact
        return sign ? -f : f;
    }
    if (e == 31) return __uint_as_float(sign | 0x7F800000u | (m << 13));
    return __uint_as_float(sign | ((e + 112u) << 23) | (m << 13));
}

__device__ __forceinline__ u32 word(const u8* p)
{
    return (u32)p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}

// ---------------------------------------------------------------------------------------------
// Dense Q8_0 matrices. Layout on the card: row after row, one 32-bit word per group of 4
// columns, W[(row × nb + block) × 8 + group]; the 16-bit scales as D[row × nb + block].
//
// A block of threads per row, a thread per block of 32 columns: each computes the integer
// product of its block, for up to 8 activation vectors, and its share of the sum; then one
// thread per vector adds the shares in order — the order of the reference kernel, hence its
// bits — instead of one thread walking the whole row.
// X[(vector × nb + block) × 8 + group]: the integers, 4 per word; XD[vector × nb + block];
// OUT[vector × rows + row]. Grid: rows × ceil(nv / 8); block: nb threads (8 at least);
// shared memory: nb × 8 doubles.
extern "C" __global__ void q8(const u32* W, const u16* D, const int* X, const float* XD, float* OUT, int rows, int nb, int nv)
{
    extern __shared__ double part[];
    int row = blockIdx.x, k = threadIdx.x, first = blockIdx.y * 8;
    int n = nv - first < 8 ? nv - first : 8;
    const u32* w = W + ((size_t)row * nb + k) * 8;
    int ww[8];
    for (int g = 0; g < 8; g++) ww[g] = (int)w[g];
    float dw = half(D[(size_t)row * nb + k]);
    for (int v = 0; v < n; v++) {
        const int* x = X + ((size_t)(first + v) * nb + k) * 8;
        int dot = 0;
        for (int g = 0; g < 8; g++) dot = __dp4a(ww[g], x[g], dot);
        part[v * nb + k] = (double)dot * (double)(dw * XD[(size_t)(first + v) * nb + k]);
    }
    __syncthreads();
    if (k < n) {
        double sum = 0.0;
        for (int i = 0; i < nb; i++) sum += part[k * nb + i];
        OUT[(size_t)(first + k) * rows + row] = (float)sum;
    }
}

// The same matrices, for those with many rows, where a thread per row is quicker than a block
// of threads per row. Layout: one 32-bit word per (group of 4 columns, row),
// W[group × rows + row], so that the threads of neighbouring rows read neighbouring words; the
// scales as D[block × rows + row].

// One activation vector. X: its integers, 4 per word; XD: its scale per block of 32.
extern "C" __global__ void q8_1(const u32* W, const u16* D, const int* X, const float* XD, float* OUT, int rows, int nb)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    double sum = 0.0;
    for (int k = 0; k < nb; k++) {
        const u32* w = W + (size_t)(k * 8) * rows + row;
        int dot = 0;
        for (int g = 0; g < 8; g++) dot = __dp4a((int)w[(size_t)g * rows], X[k * 8 + g], dot);
        float scale = half(D[(size_t)k * rows + row]) * XD[k];
        sum += (double)dot * (double)scale;
    }
    OUT[row] = (float)sum;
}

// Eight activation vectors per thread (prompt reading): a word of weights is read once and
// serves the eight. X[group × nvp + vector], XD[block × nvp + vector]; `nvp`: the number of
// vectors rounded up to a multiple of 8 (the extra ones are zeros). OUT[vector × rows + row].
extern "C" __global__ void q8_8(const u32* W, const u16* D, const int* X, const float* XD, float* OUT, int rows, int nb, int nv, int nvp)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int first = blockIdx.y * 8;
    if (row >= rows) return;
    double sum[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < nb; k++) {
        const u32* w = W + (size_t)(k * 8) * rows + row;
        int dot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = 0; g < 8; g++) {
            int ww = (int)w[(size_t)g * rows];
            const int* x = X + (size_t)(k * 8 + g) * nvp + first;
            for (int v = 0; v < 8; v++) dot[v] = __dp4a(ww, x[v], dot[v]);
        }
        float dw = half(D[(size_t)k * rows + row]);
        const float* xd = XD + (size_t)k * nvp + first;
        for (int v = 0; v < 8; v++) sum[v] += (double)dot[v] * (double)(dw * xd[v]);
    }
    for (int v = 0; v < 8 && first + v < nv; v++) OUT[(size_t)(first + v) * rows + row] = (float)sum[v];
}

// ---------------------------------------------------------------------------------------------
// Experts, kept as they are in the file: rows of blocks of 256 weights. A launch computes
// `jobs` products at once, each of one expert matrix by one activation vector. A thread per
// (row, block of 256 weights) computes the share of its block; then one thread per row adds
// the shares in order.

struct Job {
    u64 w; // where the expert's matrix starts on the card
    int x; // which activation vector it meets
    int pad;
};

// Order of the 8 sub-blocks of 32 activations in a prepared block (kernels.rs, `SLOT`).
__device__ __forceinline__ int slot(int j)
{
    return (int)((0x75643120u >> (4 * j)) & 7u);
}

// The 8 multipliers and 8 offsets of a Q4_K or Q5_K block (kernels.rs, `q4k_scales`).
__device__ __forceinline__ void scales(const u8* s, u64* sc, u64* mn)
{
    u32 lo = word(s), mid = word(s + 4), hi = word(s + 8);
    *sc = (u64)(lo & 0x3F3F3F3Fu) | (u64)((hi & 0x0F0F0F0Fu) | (((lo >> 6) & 0x03030303u) << 4)) << 32;
    *mn = (u64)(mid & 0x3F3F3F3Fu) | (u64)(((hi >> 4) & 0x0F0F0F0Fu) | (((mid >> 6) & 0x03030303u) << 4)) << 32;
}

__device__ __forceinline__ double term_q4k(const u8* b, const i8* xq, const short* xs, float xd)
{
    float d = half(b[0] | (u32)b[1] << 8), dmin = half(b[2] | (u32)b[3] << 8);
    u64 sc, mn;
    scales(b + 4, &sc, &mn);
    int dots = 0, offs = 0;
    for (int g = 0; g < 4; g++) {
        // 32 bytes carry two sub-blocks: the low nibbles, then the high ones
        const u32* w = (const u32*)(b + 16 + g * 32);
        const int* x0 = (const int*)(xq + slot(2 * g) * 32);
        const int* x1 = (const int*)(xq + slot(2 * g + 1) * 32);
        int d0 = 0, d1 = 0;
        for (int i = 0; i < 8; i++) {
            u32 v = w[i];
            d0 = __dp4a((int)(v & 0x0F0F0F0Fu), x0[i], d0);
            d1 = __dp4a((int)((v >> 4) & 0x0F0F0F0Fu), x1[i], d1);
        }
        dots += d0 * (int)((sc >> (16 * g)) & 0xFF) + d1 * (int)((sc >> (16 * g + 8)) & 0xFF);
    }
    for (int j = 0; j < 8; j++) offs += (int)xs[j] * (int)((mn >> (8 * j)) & 0xFF);
    return (double)(d * xd) * (double)dots - (double)(dmin * xd) * (double)offs;
}

__device__ __forceinline__ double term_q5k(const u8* b, const i8* xq, const short* xs, float xd)
{
    float d = half(b[0] | (u32)b[1] << 8), dmin = half(b[2] | (u32)b[3] << 8);
    u64 sc, mn;
    scales(b + 4, &sc, &mn);
    const u32* fifth = (const u32*)(b + 16); // bit j of byte i: weight i of sub-block j
    int dots = 0, offs = 0;
    for (int g = 0; g < 4; g++) {
        const u32* w = (const u32*)(b + 48 + g * 32);
        const int* x0 = (const int*)(xq + slot(2 * g) * 32);
        const int* x1 = (const int*)(xq + slot(2 * g + 1) * 32);
        int d0 = 0, d1 = 0;
        for (int i = 0; i < 8; i++) {
            u32 v = w[i], f = fifth[i];
            u32 low = (v & 0x0F0F0F0Fu) | (((f >> (2 * g)) & 0x01010101u) << 4);
            u32 high = ((v >> 4) & 0x0F0F0F0Fu) | (((f >> (2 * g + 1)) & 0x01010101u) << 4);
            d0 = __dp4a((int)low, x0[i], d0);
            d1 = __dp4a((int)high, x1[i], d1);
        }
        dots += d0 * (int)((sc >> (16 * g)) & 0xFF) + d1 * (int)((sc >> (16 * g + 8)) & 0xFF);
    }
    for (int j = 0; j < 8; j++) offs += (int)xs[j] * (int)((mn >> (8 * j)) & 0xFF);
    return (double)(d * xd) * (double)dots - (double)(dmin * xd) * (double)offs;
}

__device__ __forceinline__ double term_q6k(const u8* b, const i8* xq, float xd)
{
    const u8 *low = b, *high = b + 128;
    const i8* sc = (const i8*)(b + 192);
    float d = half(b[208] | (u32)b[209] << 8);
    int dots = 0;
    for (int j = 0; j < 8; j++) { // 8 sub-blocks of 32 weights, each under two multipliers of 16
        int hf = j / 4, t = j % 4;
        const u8* lp = low + hf * 64 + 32 * (t % 2);
        const u8* hp = high + hf * 32;
        const int* x = (const int*)(xq + slot(j) * 32);
        for (int h = 0; h < 2; h++) {
            // weights are 6 bits minus 32: (q - 32)·x = q·x - 32 × the sum of x
            int dot = 0, sum = 0;
            for (int i = h * 4; i < h * 4 + 4; i++) {
                u32 q = ((word(lp + 4 * i) >> (4 * (t / 2))) & 0x0F0F0F0Fu) | (((word(hp + 4 * i) >> (2 * t)) & 0x03030303u) << 4);
                dot = __dp4a((int)q, x[i], dot);
                sum = __dp4a(0x01010101, x[i], sum);
            }
            dots += (int)sc[2 * j + h] * (dot - 32 * sum);
        }
    }
    return (double)(d * xd) * (double)dots;
}

__device__ __forceinline__ double term_iq4xs(const u8* b, const i8* xq, float xd)
{
    // IQ4_NL table (weights.rs, `IQ4NL`)
    const i8 table[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    float d = half(b[0] | (u32)b[1] << 8);
    u32 hi = b[2] | (u32)b[3] << 8;
    const u8 *lo = b + 4, *qs = b + 8;
    int dots = 0;
    for (int j = 0; j < 8; j++) {
        int ls = (int)((lo[j / 2] >> (4 * (j % 2))) & 0xF) | (int)((hi >> (2 * j)) & 3) << 4;
        const u8* wq = qs + j * 16;
        const i8* vq = xq + slot(j) * 32;
        int dot = 0;
        for (int i = 0; i < 16; i++) dot += (int)table[wq[i] & 0xF] * (int)vq[i] + (int)table[wq[i] >> 4] * (int)vq[i + 16];
        dots += dot * (ls - 32);
    }
    return (double)(d * xd) * (double)dots;
}

// XQ, XS, XD: the activation vectors end to end (integers in `SLOT` order, the sum of each
// sub-block, the scale per block of 256). OUT[job × rows + row]. Grid: ceil(rows / per) × jobs,
// with `per` rows per block of threads; block: per × nb threads; shared memory: a double each.
#define EXPERT(NAME, BLOCK, CALL)                                                                                            \
    extern "C" __global__ void NAME(const Job* jobs, const i8* XQ, const short* XS, const float* XD, float* OUT, int rows, int nb) \
    {                                                                                                                        \
        extern __shared__ double part[];                                                                                     \
        int per = blockDim.x / nb, r = threadIdx.x / nb, k = threadIdx.x % nb;                                               \
        int row = blockIdx.x * per + r, j = blockIdx.y;                                                                      \
        if (row < rows) {                                                                                                    \
            const u8* b = (const u8*)jobs[j].w + ((size_t)row * nb + k) * BLOCK;                                             \
            const i8* xq = XQ + ((size_t)jobs[j].x * nb + k) * 256;                                                          \
            const short* xs = XS + ((size_t)jobs[j].x * nb + k) * 8;                                                         \
            float xd = XD[(size_t)jobs[j].x * nb + k];                                                                       \
            (void)xs;                                                                                                        \
            part[threadIdx.x] = CALL;                                                                                        \
        }                                                                                                                    \
        __syncthreads();                                                                                                     \
        if (row < rows && k == 0) {                                                                                          \
            double sum = 0.0;                                                                                                \
            for (int i = 0; i < nb; i++) sum += part[r * nb + i];                                                            \
            OUT[(size_t)j * rows + row] = (float)sum;                                                                        \
        }                                                                                                                    \
    }

EXPERT(ex_q4k, 144, term_q4k(b, xq, xs, xd))
EXPERT(ex_q5k, 176, term_q5k(b, xq, xs, xd))
EXPERT(ex_q6k, 210, term_q6k(b, xq, xd))
EXPERT(ex_iq4xs, 136, term_iq4xs(b, xq, xd))

// ---------------------------------------------------------------------------------------------
// Whole computations on the card, between two products: what the processor used to do on the
// values that came back. Each function is the transcription of its Rust counterpart, operation
// for operation and in the same order, so that the bits stay those of the processor.

// The system's single-precision exponential (glibc and musl share it: Szabolcs Nagy's
// `expf`, in double precision with a table of 32 powers of two). On x86-64, glibc runs a copy
// of it compiled for processors with fused multiply-add, where the compiler merged each
// product with the sum that follows; `fl` says which ones are merged (31: all of them, 0:
// none). `qk card exp` checks the choice against the processor on every one of the 2^32 floats.
static __device__ const u64 EXP_T[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};

__device__ __forceinline__ float exp_sys(float x, int fl)
{
    u32 ix = __float_as_uint(x), top = (ix >> 20) & 0x7ffu;
    if (top >= 0x42bu) { // |x| >= 88, or not a number
        if (ix == 0xff800000u) return 0.0f;
        if (top >= 0x7f8u) return x + x;
        if (x > __uint_as_float(0x42b17217u)) return __uint_as_float(0x7f800000u); // above log(2^128)
        if (x < __uint_as_float(0xc2cff1b4u)) return 0.0f;                         // below log(2^-150)
        if (x < __uint_as_float(0xc2ce8ecfu)) return __uint_as_float(1u);          // below log(2^-149)
    }
    const double inv = __longlong_as_double(0x40471547652b82feLL);   // 32 / ln 2
    const double shift = __longlong_as_double(0x4338000000000000LL); // 1.5 × 2^52
    const double c0 = __longlong_as_double(0x3ebc6af84b912394LL);
    const double c1 = __longlong_as_double(0x3f2ebfce50fac4f3LL);
    const double c2 = __longlong_as_double(0x3f962e42ff0c52d6LL);
    double xd = (double)x;
    double z = inv * xd;
    double kd = (fl & 1) ? fma(inv, xd, shift) : z + shift;
    u64 ki = (u64)__double_as_longlong(kd);
    kd -= shift;
    double r = (fl & 2) ? fma(inv, xd, -kd) : z - kd;
    u64 t = EXP_T[ki & 31u] + (ki << 47);
    double s = __longlong_as_double((long long)t);
    double p = (fl & 4) ? fma(c0, r, c1) : c0 * r + c1;
    double r2 = r * r;
    double y = (fl & 8) ? fma(c2, r, 1.0) : c2 * r + 1.0;
    y = (fl & 16) ? fma(p, r2, y) : p * r2 + y;
    y = y * s;
    return (float)y;
}

// calc.rs, `sigmoid` and `silu`.
__device__ __forceinline__ float sigmoid_sys(float x, int fl) { return 1.0f / (1.0f + exp_sys(-x, fl)); }
__device__ __forceinline__ float silu_sys(float x, int fl) { return x / (1.0f + exp_sys(-x, fl)); }

// For each way of merging and each of the 2^24 floats from `first`, compares the card's
// exponential with the processor's (WANT) and counts the differences in BAD[32]. Two results
// that are both "not a number" count as equal.
extern "C" __global__ void exp_test(const u32* WANT, u32* BAD, u32 first)
{
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = __uint_as_float(first + i);
    u32 want = WANT[i];
    bool want_nan = (want & 0x7fffffffu) > 0x7f800000u;
    for (int fl = 0; fl < 32; fl++) {
        u32 got = __float_as_uint(exp_sys(x, fl));
        if (got != want && !(want_nan && (got & 0x7fffffffu) > 0x7f800000u)) atomicAdd(BAD + fl, 1u);
    }
}

// 32-bit float -> IEEE 16-bit, rounded to nearest, ties to even (calc.rs, `to_f16`).
__device__ __forceinline__ u32 to_half(float x)
{
    u32 b = __float_as_uint(x);
    u32 sign = (b >> 16) & 0x8000u, man = b & 0x7FFFFFu;
    int exp = (int)((b >> 23) & 0xFFu);
    if (exp == 255) return sign | 0x7C00u | (man != 0 ? 0x200u : 0u);
    int e = exp - 112;
    if (e >= 31) return sign | 0x7C00u;
    u32 kept, lost, half_bit;
    if (e <= 0) {
        if (e < -10) return sign;
        u32 sh = (u32)(14 - e), m = man | 0x800000u;
        kept = m >> sh;
        lost = m & ((1u << sh) - 1u);
        half_bit = 1u << (sh - 1u);
    } else {
        kept = ((u32)e << 10) | (man >> 13);
        lost = man & 0x1FFFu;
        half_bit = 0x1000u;
    }
    u32 up = (lost > half_bit || (lost == half_bit && (kept & 1u))) ? 1u : 0u;
    return (sign | (kept + up)) & 0xFFFFu;
}

// 32 activations rounded to Q8_0 (calc.rs, `Q80::of`): their scale, kept on 16 bits, and 32
// integers, 4 per word, as the products above read them.
__device__ __forceinline__ void round32(const float* a, int* x, float* xd)
{
    float max = 0.0f;
    for (int i = 0; i < 32; i++) max = fmaxf(max, fabsf(a[i]));
    float id = max != 0.0f ? 127.0f / max : 0.0f;
    *xd = half(to_half(max / 127.0f));
    for (int g = 0; g < 8; g++) {
        u32 w = 0;
        for (int b = 0; b < 4; b++) w |= ((u32)(int)rintf(a[g * 4 + b] * id) & 255u) << (8 * b);
        x[g] = (int)w;
    }
}

// calc.rs, `rms_norm`, for one group of `n` values: the factor each one is multiplied by. The
// squares are added one after the other, in double precision.
__device__ __forceinline__ float rms_scale(const float* a, int n, float eps)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)(a[i] * a[i]);
    return 1.0f / sqrtf((float)(sum / (double)n) + eps);
}

// Stream mixing (model.rs, `hc_mix_at`), first step: each stream of the residual RES[hc × n]
// is normalized on its own (SCALE[hc], computed by the processor: a long sum in order is no
// work for a card) and weighted by GAMMA, giving XN; XN is rounded to Q8_0 into (X, XD).
// One thread per block of 32 values.
extern "C" __global__ void mix_a(const float* RES, const float* SCALE, const float* GAMMA, float* XN, int* X, float* XD, int n, int total)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k * 32 >= total) return;
    float scale = SCALE[(k * 32) / n];
    float a[32];
    for (int i = 0; i < 32; i++) {
        float v = RES[k * 32 + i] * scale;
        v = v * GAMMA[k * 32 + i];
        a[i] = v;
        XN[k * 32 + i] = v;
    }
    round32(a, X + k * 8, XD + k);
}

// Second step: the first outputs LOW of the narrow projection, scaled by `share`, pass
// through silu and are rounded to Q8_0 into (X, XD). A block of 32 threads per block of 32 values.
extern "C" __global__ void mix_b(const float* LOW, int* X, float* XD, float share, int fl)
{
    __shared__ float a[32];
    int k = blockIdx.x, i = threadIdx.x;
    a[i] = silu_sys(LOW[k * 32 + i] * share, fl);
    __syncthreads();
    if (i == 0) round32(a, X + k * 8, XD + k);
}

// Third step: one gate per value (the sigmoid of GATE), then the mean of the streams.
extern "C" __global__ void mix_c(const float* XN, const float* GATE, float* MIXED, int n, int hc, float share, int fl)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) acc = acc + XN[(size_t)s * n + e] * sigmoid_sys(GATE[(size_t)s * n + e], fl);
    MIXED[e] = acc * share;
}

// ---------------------------------------------------------------------------------------------
// Linear attention (model.rs, `attn_linear`), one token. The layer's memory stays on the card
// from one token to the next: MEM[head][row][column], and HIST, the inputs of the convolution
// for the 3 previous tokens (a ring: `pos` is the oldest row, zeros before the start of the text).

// First step: the causal convolution over the current token (QKV, straight out of the input
// projection) and the 3 before it, silu, then queries and keys (the first `n_norm` values)
// normalized per head of `d` values (calc.rs, `l2_norm`: `eps_d` = eps / d, `k` = 1 / sqrt(d)).
// Grid: n_conv / d blocks of d threads (d <= 256).
extern "C" __global__ void lin_a(const float* QKV, float* HIST, const float* KER, float* OUT, int n_conv, int n_norm, int pos, float eps_d, float k, int fl)
{
    __shared__ float val[256];
    __shared__ float scale;
    int d = blockDim.x, i = threadIdx.x, c = blockIdx.x * d + i;
    const float* w = KER + (size_t)c * 4;
    float cur = QKV[c];
    float* oldest = HIST + (size_t)(pos % 3) * n_conv + c;
    float sum = 0.0f;
    sum += *oldest * w[0];
    sum += HIST[(size_t)((pos + 1) % 3) * n_conv + c] * w[1];
    sum += HIST[(size_t)((pos + 2) % 3) * n_conv + c] * w[2];
    sum += cur * w[3];
    *oldest = cur;
    float v = silu_sys(sum, fl);
    if (c < n_norm) {
        val[i] = v;
        __syncthreads();
        if (i == 0) scale = rms_scale(val, d, eps_d);
        __syncthreads();
        v = v * scale;
        v = v * k;
    }
    OUT[c] = v;
}

// Second step, the delta rule: each value head forgets a little, measures the error between
// the wanted value and what its memory returns for the key, corrects the memory, then queries
// it. Then the per-head normalization, its weights NORM, the output gate (the sigmoid of Z),
// and the rounding to Q8_0 into (X, XD) for the output projection.
// CONV: queries [hk × d], keys [hk × d], values [hv × d]. BG: beta[hv], then forget[hv].
// Grid: hv blocks (heads) of d threads (rows of the memory).
extern "C" __global__ void lin_b(float* MEM, const float* CONV, const float* Z, const float* BG, const float* NORM, int* X, float* XD, int hk, float scale, float eps, int fl)
{
    __shared__ float val[256];
    __shared__ float rs;
    int d = blockDim.x, hv = gridDim.x, h = blockIdx.x, j = threadIdx.x, hq = h % hk;
    int n_qk = hk * d;
    const float* query = CONV + (size_t)hq * d;
    const float* key = CONV + n_qk + (size_t)hq * d;
    float want = CONV[2 * n_qk + (size_t)h * d + j];
    float beta = BG[h], forget = BG[hv + h];
    float* m = MEM + ((size_t)h * d + j) * d;
    double e = 0.0;
    for (int c = 0; c < d; c++) {
        float a = m[c] * forget;
        m[c] = a;
        e += (double)a * (double)key[c];
    }
    float er = (want - (float)e) * beta;
    double o = 0.0;
    for (int c = 0; c < d; c++) {
        float a = m[c] + key[c] * er;
        m[c] = a;
        o += (double)a * (double)query[c];
    }
    float now = (float)o * scale;
    val[j] = now;
    __syncthreads();
    if (j == 0) rs = rms_scale(val, d, eps);
    __syncthreads();
    float out = now * rs;
    out = out * NORM[j] * sigmoid_sys(Z[(size_t)h * d + j], fl);
    __syncthreads();
    val[j] = out;
    __syncthreads();
    if (j % 32 == 0) round32(val + j, X + (((size_t)h * d + j) / 32) * 8, XD + ((size_t)h * d + j) / 32);
}

// ---------------------------------------------------------------------------------------------
// The "experts" half of a layer (model.rs, `ffn`), one token: everything but the router.

// A value among the 256 of a block rounded to Q8_K (calc.rs, `Q8K::of`), in a block of 256
// threads: thread `i` brings value `v`. The value of largest magnitude (the first one, if
// several) becomes -127; the 8 sub-blocks of 32 integers are stored in `slot` order, their sums
// in natural order. `val`, `ints`, `top_p`: shared memory of the block.
__device__ __forceinline__ void round256(float v, int i, float* val, int* ints, float* top_p, i8* xq, short* xs, float* xd)
{
    val[i] = v;
    __syncthreads();
    if (i == 0) {
        float top = 0.0f;
        for (int c = 0; c < 256; c++)
            if (fabsf(val[c]) > fabsf(top)) top = val[c];
        *top_p = top;
    }
    __syncthreads();
    float top = *top_p;
    float iscale = top != 0.0f ? -127.0f / top : 0.0f;
    int r = (int)rintf(iscale * v);
    if (r > 127) r = 127;
    int j = i / 32;
    xq[slot(j) * 32 + i % 32] = (i8)r;
    ints[i] = r;
    __syncthreads();
    if (i % 32 == 0) {
        int sum = 0;
        for (int c = 0; c < 32; c++) sum += ints[i + c];
        xs[j] = (short)sum;
    }
    if (i == 0) *xd = top != 0.0f ? 1.0f / iscale : 0.0f;
}

// A vector A rounded to Q8_K into (XQ, XS, XD). Grid: one block of 256 threads per 256 values.
extern "C" __global__ void q8k(const float* A, i8* XQ, short* XS, float* XD)
{
    __shared__ float val[256];
    __shared__ int ints[256];
    __shared__ float top;
    int b = blockIdx.x, i = threadIdx.x;
    round256(A[(size_t)b * 256 + i], i, val, ints, &top, XQ + (size_t)b * 256, XS + (size_t)b * 8, XD + b);
}

// A vector A of `n` values rounded to Q8_0 into (X, XD). One thread per block of 32.
extern "C" __global__ void q80(const float* A, int* X, float* XD, int n)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k * 32 >= n) return;
    float a[32];
    for (int i = 0; i < 32; i++) a[i] = A[k * 32 + i];
    round32(a, X + k * 8, XD + k);
}

// silu(G) × U, rounded to Q8_0 into (X, XD): the middle of the shared expert. A block of 32
// threads per block of 32 values.
extern "C" __global__ void sh_mid(const float* G, const float* U, int* X, float* XD, int fl)
{
    __shared__ float a[32];
    int k = blockIdx.x, i = threadIdx.x;
    a[i] = silu_sys(G[k * 32 + i], fl) * U[k * 32 + i];
    __syncthreads();
    if (i == 0) round32(a, X + k * 8, XD + k);
}

// silu(G) × U, rounded to Q8_K into (XQ, XS, XD): the middle of the picked experts, all picks
// end to end. Grid: one block of 256 threads per 256 values.
extern "C" __global__ void ex_mid(const float* G, const float* U, i8* XQ, short* XS, float* XD, int fl)
{
    __shared__ float val[256];
    __shared__ int ints[256];
    __shared__ float top;
    int b = blockIdx.x, i = threadIdx.x;
    size_t at = (size_t)b * 256 + i;
    round256(silu_sys(G[at], fl) * U[at], i, val, ints, &top, XQ + (size_t)b * 256, XS + (size_t)b * 8, XD + b);
}

// The end: the outputs DOWN[used × n] of the picked experts, each weighted by its share W,
// added in order; then the shared expert's output, scaled by its gate `dose`.
extern "C" __global__ void ex_sum(const float* DOWN, const float* W, const float* SHARED, float* OUT, int n, int used, float dose)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    float o = 0.0f;
    for (int i = 0; i < used; i++) o += DOWN[(size_t)i * n + e] * W[i];
    float s = SHARED[e] * dose;
    OUT[e] = o + s;
}
