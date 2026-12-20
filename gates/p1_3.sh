#!/bin/bash
# Porte P1.3 : sur un texte imposé (gates/p1_3_texte.txt, 3 267 mots du modèle), qk lit tout le modèle
# et on compare, position par position, son mot préféré et la probabilité qu'il donne au vrai mot
# suivant à ceux de llama.cpp.
# L'étalon : llama.cpp contre lui-même, nourri d'un coup (A) puis mot par mot (B). Les deux
# calculent la même chose, seuls les arrondis diffèrent ; leur désaccord est le bruit du modèle.
# qk lit d'un coup, puis par paquets de 512 mots : les deux lectures doivent être identiques au bit près.
set -e
cd "$(dirname "$0")/.."
export PATH="$PWD/dl_llamacpp/bin:$PATH" PYTHONIOENCODING=utf-8
M=dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
(cd engine && cargo build --release)
g++ -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -static-libstdc++ -static-libgcc \
    -I dl_llamacpp/src_b13435 gates/p1_dump.cpp -o build/p1_dump.exe \
    -L dl_llamacpp/bin -l:llama.dll -l:ggml.dll -l:ggml-base.dll -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
QK_TOUT=1 ./build/p1_dump.exe "$M" gates/p1_3_texte.txt build/p1_3_a.bin "$PWD/dl_llamacpp/bin" result_output 6
QK_TOUT=1 QK_UBATCH=1 ./build/p1_dump.exe "$M" gates/p1_3_texte.txt build/p1_3_b.bin "$PWD/dl_llamacpp/bin" result_output 6
./engine/target/release/qk.exe agree "$M" build/p1_3_a.bin build/p1_3_qk.bin
./engine/target/release/qk.exe agree "$M" build/p1_3_a.bin build/p1_3_qk512.bin 512
cmp build/p1_3_qk.bin build/p1_3_qk512.bin && echo "qk : d'un coup et par paquets de 512 mots, résultats identiques au bit près"
echo "=== étalon : llama.cpp d'un coup / llama.cpp mot par mot ==="
python -I gates/p1_bruit.py build/p1_3_a.bin build/p1_3_b.bin "d'un coup" "mot par mot"
echo "=== qk / llama.cpp d'un coup ==="
python -I gates/p1_bruit.py build/p1_3_a.bin build/p1_3_qk.bin "llama.cpp" "qk"
echo "=== verdict ==="
python -I gates/p1_3_verdict.py build/p1_3_a.bin build/p1_3_b.bin build/p1_3_qk.bin
