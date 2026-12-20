#!/usr/bin/env bash
# Phase 1 — porte P1.2 : chaque opération de qk, calculée à partir de la même entrée que
# llama.cpp b13435, colle à 0,1 % près ; mêmes experts choisis, mêmes blocs retenus.
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p1_2.sh   (le relevé complet pèse 3,8 Go dans build/)
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/dl_llamacpp/bin:$PATH"
M=dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
mkdir -p build

(cd engine && cargo build --release --quiet)
g++ -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -static-libstdc++ -static-libgcc -I dl_llamacpp/src_b13435 gates/p1_dump.cpp \
    -o build/p1_dump.exe -L dl_llamacpp/bin -l:llama.dll -l:ggml.dll -l:ggml-base.dll -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
# Texte d'essai : français accentué, chinois, émoji, code, mots spéciaux, et un mot de fin
# au milieu pour vérifier que la table Engram coupe bien son contexte.
printf '<|im_start|>user\nBonjour ! Explique-moi en deux phrases pourquoi le ciel est bleu, s'"'"'il te plaît. 今天天气很好 😀 fn main() { let x = 42; }<|im_end|>\n<|endoftext|>Deuxième texte après un mot de fin.<|im_start|>assistant\n<think>\n' > build/p1_texte.txt
# Relevé complet : toutes les valeurs nommées des 40 couches, et le mot préféré à chaque position.
QK_TOUT=1 ./build/p1_dump.exe "$M" build/p1_texte.txt build/p1_tout.bin "$PWD/dl_llamacpp/bin" "*" 6
# Lecture forcée (la porte) : chaque opération repart de la valeur de llama.cpp, son écart est
# donc le sien seul. Lecture libre (pour information) : qk enchaîne ses propres calculs dans la
# couche ; l'écart y grossit comme il grossit entre deux lectures de llama.cpp.
RATES=""
essai() { echo "=== $1 ==="; shift; "$@" | grep -E "output:|indexer sort|largest gap|no equivalent|error" | cut -c1-260; [ "${PIPESTATUS[0]}" -eq 0 ] || RATES="$RATES [$4 $5]"; }
essai "texte court, 40 couches, lecture forcée (porte)" ./engine/target/release/qk.exe verify "$M" build/p1_tout.bin force
essai "texte court, 40 couches, lecture libre (information)" ./engine/target/release/qk.exe verify "$M" build/p1_tout.bin

# Texte long (le texte imposé de P1.3, plus de 2 048 mots) : l'attention creuse doit trier.
LONG="l_last-2,hc_mixed-3,indexer_k_raw-3,indexer_pool_k_new-3,indexer_q-3,indexer_k-3,indexer_score-3,indexer_top_k-3,Qcur-3,attn_pregate-3,attn_output-3,hc_combine-3"
./build/p1_dump.exe "$M" gates/p1_3_texte.txt build/p1_long.bin "$PWD/dl_llamacpp/bin" "$LONG" 6
essai "texte long, tri de l'attention creuse, lecture forcée (porte)" ./engine/target/release/qk.exe verify "$M" build/p1_long.bin force
essai "texte long, tri de l'attention creuse, lecture libre (information)" ./engine/target/release/qk.exe verify "$M" build/p1_long.bin
if [ -n "$RATES" ]; then echo "P1.2 ne passe pas :$RATES"; exit 1; fi
echo "P1.2 passe."
