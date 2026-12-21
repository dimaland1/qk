#!/usr/bin/env bash
# Chantier NemoChonk — porte N1 : même découpage en mots que llama.cpp b13526 sur le corpus
# de la porte P1.1, avec le vocabulaire du fichier NemoChonk.
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/n1_mots.sh [fichier gguf] [nombre d'écarts à montrer]
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/dl_llamacpp_b13526/bin:$PATH"
M=${1:-dl_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}; [ -n "$M" ] || M=dl_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
mkdir -p build

(cd engine && cargo build --release --quiet)
g++ -std=c++17 -O2 -Wall -Wextra -static-libstdc++ -static-libgcc -I dl_llamacpp_b13526/src gates/p1_tokref.cpp \
    -o build/n1_tokref.exe -L dl_llamacpp_b13526/bin -l:llama.dll -l:ggml.dll -l:ggml-base.dll -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
python -I gates/p1_corpus.py . build/p1_corpus.bin

status=0
for mode in "" special; do
    echo "=== mots de contrôle ${mode:-non} reconnus"
    ./build/n1_tokref.exe "$M" build/p1_corpus.bin "build/n1_ref_${mode:-brut}.txt" "$PWD/dl_llamacpp_b13526/bin" $mode
    ./engine/target/release/qk.exe tok "$M" build/p1_corpus.bin "build/n1_qk_${mode:-brut}.txt" $mode
    python -I gates/p1_compare.py "build/n1_ref_${mode:-brut}.txt" "build/n1_qk_${mode:-brut}.txt" build/p1_corpus.bin.types "${2:-0}" || status=1
done

# Les mots de contrôle de Mistral et les nombres coupés par trois : le corpus de P1.1 ne les contient pas.
python -I gates/n1_textes.py build/n1_mistral.bin
for mode in "" special; do
    ./build/n1_tokref.exe "$M" build/n1_mistral.bin "build/n1_mistral_ref_${mode:-brut}.txt" "$PWD/dl_llamacpp_b13526/bin" $mode > /dev/null
    ./engine/target/release/qk.exe tok "$M" build/n1_mistral.bin "build/n1_mistral_qk_${mode:-brut}.txt" $mode > /dev/null
    if cmp -s "build/n1_mistral_ref_${mode:-brut}.txt" "build/n1_mistral_qk_${mode:-brut}.txt"; then
        echo "textes Mistral, mots de contrôle ${mode:-non} reconnus : identiques"
    else
        echo "textes Mistral, mots de contrôle ${mode:-non} reconnus : DIFFÉRENTS"
        diff "build/n1_mistral_ref_${mode:-brut}.txt" "build/n1_mistral_qk_${mode:-brut}.txt" | head -8
        status=1
    fi
done
[ $status -eq 0 ] && echo "N1 passe" || echo "N1 ne passe pas"
exit $status
