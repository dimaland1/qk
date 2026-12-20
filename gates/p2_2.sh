#!/usr/bin/env bash
# Phase 2 — porte P2.2 : les sorties du moteur sous 8 Go sont identiques, au mot près, à
# celles de la phase 1.
#
# Le moteur de la phase 1 est recompilé depuis son commit (241a9f9), puis on compare :
#   1. sur le texte imposé de 3 267 mots, les trois nombres donnés à chaque position (mot
#      préféré, avance sur le deuxième, probabilité du vrai mot suivant), au bit près ;
#   2. une réponse écrite avec la même graine, caractère par caractère — avec le cache de
#      4 Go, puis avec un cache de 1 Go pour forcer les experts à sortir et revenir.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p2_2.sh
set -eu
cd "$(dirname "$0")/.."
M=dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
P1=build/p1_moteur
mkdir -p build

(cd engine && cargo build --release --quiet)
if [ ! -x $P1/cible/release/qk.exe ]; then
  rm -rf $P1 && mkdir -p $P1
  git archive 241a9f9 moteur | tar -x -C $P1
  (cd $P1/moteur && CARGO_TARGET_DIR=../cible cargo build --release --quiet)
fi
OLD=$P1/cible/release/qk.exe
NEW=engine/target/release/qk.exe
RATES=""

echo "=== 1. texte imposé, 3 267 mots ==="
[ -f build/p1_3_a.bin ] || { echo "il manque build/p1_3_a.bin : lancer ./gates/p1_3.sh d'abord"; exit 1; }
[ -f build/p1_3_qk.bin ] || $OLD accord "$M" build/p1_3_a.bin build/p1_3_qk.bin > /dev/null 2>&1
$NEW agree "$M" build/p1_3_a.bin build/p2_2_qk.bin 2>&1 | tr '\r' '\n' | grep -v "^token "
if cmp build/p1_3_qk.bin build/p2_2_qk.bin; then echo "identique au bit près"; else RATES="$RATES [texte imposé]"; fi

echo "=== 2. une réponse écrite, même graine ==="
Q="Explique en cinq phrases pourquoi le ciel est bleu, puis donne un exemple de code Rust qui affiche les dix premiers nombres premiers."
# le moteur de la phase 1 a encore ses commandes en français
$OLD parle "$M" "$Q" --graine 7 --max 200 --reflexion low 2> /dev/null > build/p2_2_phase1.txt
ecrit() { "$@" chat "$M" "$Q" --seed 7 --max 200 --reasoning low 2> /dev/null; }
ecrit $NEW > build/p2_2_cache4.txt
ecrit $NEW --cache 1 > build/p2_2_cache1.txt
echo "phase 1 : $(wc -c < build/p2_2_phase1.txt) octets ; début : $(head -c 150 build/p2_2_phase1.txt | tr '\n\033' '  ')"
for f in cache4 cache1; do
  if cmp build/p2_2_phase1.txt build/p2_2_$f.txt; then echo "$f : identique caractère par caractère"; else RATES="$RATES [réponse $f]"; fi
done

if [ -n "$RATES" ]; then echo "P2.2 ne passe pas :$RATES"; exit 1; fi
echo "P2.2 passe."
