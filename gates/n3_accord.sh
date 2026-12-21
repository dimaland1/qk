#!/bin/bash
# Chantier NemoChonk — porte N3 : la porte P1.3 refaite sur NemoChonk-Nano-95B-A7B (MXFP4).
#  1. Texte court, lecture forcée : chaque opération de qk, partie de la même entrée que
#     llama.cpp b13526, colle à 0,1 % près ; mêmes experts choisis.
#  2. Texte imposé (gates/p1_3_texte.txt, plus de 2 048 mots : l'indexeur trie) : qk et llama.cpp
#     préfèrent le même mot aussi souvent que llama.cpp contre lui-même (à 1 point près), avec
#     la même perplexité à 2 % près.
#     L'étalon « llama.cpp contre lui-même » n'est pas celui de P1.3 (d'un coup / mot par mot) :
#     sur cette architecture, llama.cpp lu d'un coup ou par morceaux de 256 mots donne exactement
#     les mêmes résultats (100,00 %, mesuré le 20 décembre), ce qui ne dit rien de son bruit.
#     L'étalon est donc llama.cpp avec ses noyaux AVX-512 contre llama.cpp avec ses noyaux AVX2 :
#     même programme, même fichier, seul l'ordre des additions change, comme entre lui et qk.
#  3. qk d'un coup et qk par morceaux de 256 mots : mêmes mots préférés partout.
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/n3_accord.sh
# Les relevés de llama.cpp (build/n3_*.bin, 4 Go pour le texte court) sont gardés d'une fois sur l'autre.
set -e
cd "$(dirname "$0")/.."
export PATH="$PWD/dl_llamacpp_b13526/bin:$PATH" PYTHONIOENCODING=utf-8
M=dl_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
DLL="$PWD/dl_llamacpp_b13526/bin"
mkdir -p build
(cd engine && cargo build --release --quiet)
if [ ! -f build/n_dump.exe ]; then
    g++ -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -static-libstdc++ -static-libgcc -I dl_llamacpp_b13526/src gates/p1_dump.cpp \
        -o build/n_dump.exe -L dl_llamacpp_b13526/bin -l:llama.dll -l:ggml.dll -l:ggml-base.dll -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
fi
if [ ! -f build/n3_court.bin ]; then
    printf '<s>[INST]Bonjour ! Explique-moi en deux phrases pourquoi le ciel est bleu, s'"'"'il te pla\xc3\xaet. \xe4\xbb\x8a\xe5\xa4\xa9\xe5\xa4\xa9\xe6\xb0\x94\xe5\xbe\x88\xe5\xa5\xbd \xf0\x9f\x98\x80 fn main() { let x = 42; }[/INST]' > build/n3_texte.txt
    QK_TOUT=1 ./build/n_dump.exe "$M" build/n3_texte.txt build/n3_court.bin "$DLL" "*" 6
fi
if [ ! -f build/n3_c.bin ]; then
    # le dossier des noyaux ne contient que ceux en AVX2 : llama.cpp n'a pas d'autre choix
    mkdir -p build/n3_avx2 && cp dl_llamacpp_b13526/bin/ggml-cpu-haswell.dll build/n3_avx2/
    QK_TOUT=1 ./build/n_dump.exe "$M" gates/p1_3_texte.txt build/n3_a.bin "$DLL" result_output 6
    QK_TOUT=1 ./build/n_dump.exe "$M" gates/p1_3_texte.txt build/n3_c.bin "$PWD/build/n3_avx2" result_output 6
fi
RATES=""
echo "=== 1. texte court, 40 couches, lecture forcée ==="
./engine/target/release/qk.exe verify "$M" build/n3_court.bin force | grep -E "output:|router|largest gap|error" | grep -v ", 0 different" | cut -c1-200 || RATES="$RATES [opérations]"
echo "=== 2. texte imposé : qk d'un coup, puis par morceaux de 256 mots ==="
./engine/target/release/qk.exe agree "$M" build/n3_a.bin build/n3_qk.bin
./engine/target/release/qk.exe agree "$M" build/n3_a.bin build/n3_qk_256.bin 256
echo "=== étalon : llama.cpp AVX-512 / llama.cpp AVX2 ==="
python -I gates/p1_bruit.py build/n3_a.bin build/n3_c.bin "AVX-512" "AVX2"
echo "=== qk / llama.cpp AVX-512 ==="
python -I gates/p1_bruit.py build/n3_a.bin build/n3_qk.bin "llama.cpp" "qk"
echo "=== verdict ==="
python -I gates/p1_3_verdict.py build/n3_a.bin build/n3_c.bin build/n3_qk.bin || RATES="$RATES [accord]"
echo "=== 3. qk d'un coup / qk par morceaux ==="
python -I gates/p1_bruit.py build/n3_qk.bin build/n3_qk_256.bin "d'un coup" "par morceaux"
if [ -n "$RATES" ]; then echo "N3 ne passe pas :$RATES"; exit 1; fi
echo "N3 passe."
