#!/bin/bash
# Branche expérimentale, formats d'experts Q5_K, Q6_K et IQ4_XS : la porte P1.3 refaite sur un
# fichier qui mélange ces formats (Qwen4 oblitéré de huihui-ai, quantifié par Unsloth).
# Sur le texte imposé (gates/p1_3_texte.txt), qk et llama.cpp doivent préférer le même mot aussi
# souvent que llama.cpp contre lui-même, avec la même perplexité à 2 % près.
# Usage : ./gates/e5_formats.sh [noyau : simple, fast]
set -e
cd "$(dirname "$0")/.."
export PATH="$PWD/dl_llamacpp/bin:$PATH" PYTHONIOENCODING=utf-8
M=dl_huihui/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
K=${1:-fast}
(cd engine && cargo build --release)
if [ ! -f build/e5_a.bin ]; then
    QK_TOUT=1 ./build/p1_dump.exe "$M" gates/p1_3_texte.txt build/e5_a.bin "$PWD/dl_llamacpp/bin" result_output 6
    QK_TOUT=1 QK_UBATCH=1 ./build/p1_dump.exe "$M" gates/p1_3_texte.txt build/e5_b.bin "$PWD/dl_llamacpp/bin" result_output 6
fi
./engine/target/release/qk.exe agree "$M" build/e5_a.bin build/e5_qk_$K.bin --kernel $K
echo "=== étalon : llama.cpp d'un coup / llama.cpp mot par mot ==="
python -I gates/p1_bruit.py build/e5_a.bin build/e5_b.bin "d'un coup" "mot par mot"
echo "=== qk / llama.cpp d'un coup ==="
python -I gates/p1_bruit.py build/e5_a.bin build/e5_qk_$K.bin "llama.cpp" "qk"
echo "=== verdict ==="
python -I gates/p1_3_verdict.py build/e5_a.bin build/e5_b.bin build/e5_qk_$K.bin
