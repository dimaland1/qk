#!/usr/bin/env bash
# Phase 0 — protocole « N Gio » appliqué à llama.cpp b13435 sur du vrai texte.
#
# Trois verrous :
#   1. limite de N Gio sur la mémoire réservée (Job Object) ;
#   2. plafond dur de N Gio sur la mémoire résidente du processus ;
#   3. programme témoin qui verrouille la mémoire en trop : il ne reste que
#      N + 1,5 Gio disponibles sur toute la machine, donc le cache de fichiers
#      de Windows ne peut pas garder le modèle à la place du moteur.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p0_protocole.sh <Gio> [mots par question, défaut 600]
set -u
N=${1:?usage : ./gates/p0_protocole.sh <Gio> [mots par question]}
WORDS=${2:-600}
cd "$(dirname "$0")/.."
export PATH="$PWD/dl_llamacpp/bin:$PATH"
T=$(cygpath -w "$PWD/build/p0_trace.exe")
M=$(cygpath -w "$PWD/dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
D=$(cygpath -w "$PWD/dl_llamacpp/bin")
LEAVE=$(python -I -c "print($N + 1.5)")

./build/p0_ballast.exe "$LEAVE" 1500 > build/p0_ballast.out 2>&1 &
BPID=$!
cleanup() { kill "$BPID" 2>/dev/null; taskkill //F //IM p0_ballast.exe > /dev/null 2>&1; }
trap cleanup EXIT
for _ in $(seq 1 90); do grep -q "^PRET\|erreur" build/p0_ballast.out 2>/dev/null && break; sleep 1; done
cat build/p0_ballast.out
grep -q "^PRET" build/p0_ballast.out || { echo "programme temoin non pret : abandon"; exit 1; }

QK_NO_REPACK=1 QK_NO_TRACE=1 timeout 1400 ./build/p0_cap.exe "$N" "$N" "$T" "$M" build/p0_q4.txt build/p0_q4.bin "$WORDS" "$D" 6 2> /dev/null | grep -v "debut :\|start:"
echo "code de sortie ${PIPESTATUS[0]}"
