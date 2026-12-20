# Prototypes

First attempts at compute kernels, written in C before the Rust engine existed. The engine does not
use them; they are kept as the record of where its design came from.

- `qkernels.h`, `qk_scalar.c`, `qk_avx2.c`, `qk_avx512.c`, `qk_dispatch.c`: quantized dot products
  (INT8, INT4, Q4, Q8) in plain C, AVX2 and AVX-512, chosen at run time.
- `qk_gemm.h`, `qk_gemm_avx512.c`: Q4 matrix times a batch of tokens (prompt reading), AVX-512 VNNI.
- `qk_test.c`, `qk_gemm_test.c`: their tests.
- `qk_bench.c`, `qk_gemm_bench.c`, `qk_vs_llama.cpp`: their benchmarks, the last one against
  llama.cpp's own kernel.
- `qk_wall.c`: throughput once the weights no longer fit in the processor cache.
- `qk_disk.c`: real read speed of the SSD without the Windows file cache.

Build and test them from the repository root, in PowerShell, with gcc on the path:

```
.\prototypes\build.ps1 -Test
```

Comments are in French.
