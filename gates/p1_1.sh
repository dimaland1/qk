#!/usr/bin/env bash
# Phase 1 — porte P1.1 : même découpage en mots que llama.cpp b13435 sur le corpus.
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p1_1.sh [nombre d'écarts à montrer]
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/dl_llamacpp/bin:$PATH"
M=dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
mkdir -p build

(cd engine && cargo build --release --quiet)
g++ -std=c++17 -O2 -Wall -Wextra -static-libstdc++ -static-libgcc -I dl_llamacpp/src_b13435 gates/p1_tokref.cpp \
    -o build/p1_tokref.exe -L dl_llamacpp/bin -l:llama.dll -l:ggml.dll -l:ggml-base.dll -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
python -I gates/p1_corpus.py . build/p1_corpus.bin

status=0
for mode in "" special; do
    echo "=== mots de contrôle ${mode:-non} reconnus"
    ./build/p1_tokref.exe "$M" build/p1_corpus.bin "build/p1_ref_${mode:-brut}.txt" "$PWD/dl_llamacpp/bin" $mode
    ./engine/target/release/qk.exe tok "$M" build/p1_corpus.bin "build/p1_qk_${mode:-brut}.txt" $mode
    python -I gates/p1_compare.py "build/p1_ref_${mode:-brut}.txt" "build/p1_qk_${mode:-brut}.txt" build/p1_corpus.bin.types "${1:-0}" || status=1
done
exit $status
