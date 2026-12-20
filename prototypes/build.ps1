# Compile la bibliothèque, les tests et le banc de mesure avec gcc.
#   .\prototypes\build.ps1            compile
#   .\prototypes\build.ps1 -Test      compile puis lance les tests
#   .\prototypes\build.ps1 -Bench     compile puis lance le banc de mesure
#   .\prototypes\build.ps1 -Gemm      compile et teste le noyau de lecture de prompt (qk_gemm),
#                          puis lance le face-à-face avec le noyau de llama.cpp
param([switch]$Test, [switch]$Bench, [switch]$Gemm)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
New-Item -ItemType Directory -Force build | Out-Null

function Invoke-Gcc {
    & gcc @args
    if ($LASTEXITCODE -ne 0) { throw "gcc a echoue : $args" }
}

$common = @('-std=c11', '-O2', '-Wall', '-Wextra', '-Wpedantic')

# Chaque fichier SIMD reçoit ses propres options ; le reste est du x86-64 de base,
# pour que la détection à l'exécution ait un sens.
Invoke-Gcc @common -fno-tree-vectorize -c prototypes/qk_scalar.c -o build/qk_scalar.o
Invoke-Gcc @common -mavx2 -mfma -mf16c -c prototypes/qk_avx2.c -o build/qk_avx2.o
Invoke-Gcc @common -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mfma -mf16c -c prototypes/qk_avx512.c -o build/qk_avx512.o
Invoke-Gcc @common -c prototypes/qk_dispatch.c -o build/qk_dispatch.o

$lib = @('build/qk_scalar.o', 'build/qk_avx2.o', 'build/qk_avx512.o', 'build/qk_dispatch.o')

Invoke-Gcc @common prototypes/qk_test.c @lib -o build/qk_test.exe

# Référence scalaire recompilée avec vectorisation automatique, pour comparaison.
Invoke-Gcc -std=c11 -O3 -march=native -DQK_IMPL=autovec -c prototypes/qk_scalar.c -o build/qk_autovec.o
Invoke-Gcc @common prototypes/qk_bench.c @lib build/qk_autovec.o -o build/qk_bench.exe

Write-Host "OK : build/qk_test.exe, build/qk_bench.exe"

if ($Gemm) {
    $v512 = @('-mavx512f', '-mavx512bw', '-mavx512vl', '-mavx512vnni', '-mfma', '-mf16c')
    Invoke-Gcc -std=c11 -O3 -Wall -Wextra @v512 -c prototypes/qk_gemm_avx512.c -o build/qk_gemm_avx512.o
    Invoke-Gcc -std=c11 -O2 -Wall -Wextra prototypes/qk_gemm_test.c build/qk_gemm_avx512.o -o build/qk_gemm_test.exe
    Invoke-Gcc -std=c11 -O2 -Wall -Wextra -fopenmp prototypes/qk_gemm_bench.c build/qk_gemm_avx512.o -o build/qk_gemm_bench.exe
    & build/qk_gemm_test.exe; if ($LASTEXITCODE -ne 0) { throw "tests qk_gemm en echec" }

    # Noyau de llama.cpp (b13435), non modifié, compilé pour ce processeur.
    $ll = 'dl_llamacpp/kernel_src_b13435'
    if (Test-Path "$ll/x86_repack.cpp") {
        & g++ -std=c++17 -O3 -march=znver4 -DNDEBUG "-I$ll" -c "$ll/x86_repack.cpp" -o build/ll_x86_repack.o
        if ($LASTEXITCODE -ne 0) { throw "compilation du noyau llama.cpp en echec" }
        & g++ -std=c++17 -O2 -Wall -Wextra -fopenmp prototypes/qk_vs_llama.cpp build/ll_x86_repack.o build/qk_gemm_avx512.o -o build/qk_vs_llama.exe
        if ($LASTEXITCODE -ne 0) { throw "compilation du face-a-face en echec" }
        & build/qk_vs_llama.exe
    } else {
        Write-Host "sources llama.cpp absentes : face-a-face ignore"
    }
}

if ($Test)  { & build/qk_test.exe;  if ($LASTEXITCODE -ne 0) { throw "tests en echec" } }
if ($Bench) { & build/qk_bench.exe }
