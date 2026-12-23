#!/bin/bash
# Mesure du cache d'experts sur une longue session (pas une porte : une mesure d'information).
#
#   ./gates/c1_cache.sh [fiche du modèle] [cache en Go] [mots par réponse]
#
# La question : le taux d'experts trouvés dans le cache monte-t-il quand la conversation dure
# et que le sujet reste le même ? Trois sessions, chacune dans un programme neuf (cache vide
# au départ), même tirage, même longueur de réponse :
#   stable    12 questions à la suite sur un seul sujet (le pain), dans une seule langue ;
#   change    12 questions sur 12 sujets, en alternant français et anglais ; la première
#             question est la même que celle de « stable » ;
#   document  un long texte à lire (le début du README), puis des questions dessus.
# Le moteur écrit ce que voit le cache (QK_CACHE_TRACE) ; gates/c1_cache.py en fait le tableau.
# Ce n'est pas une mesure de vitesse : le PC peut servir à autre chose pendant ce temps.
cd "$(dirname "$0")/.." || exit 1
. "${1:-gates/empreintes/nemochonk.fiche}"
C=${2:-2.5}; N=${3:-250}
QK=engine/target/release/qk.exe
(cd engine && cargo build --release --quiet) || exit 1
[ -f "$FICHIER" ] || { echo "$NOM : absent ($FICHIER)"; exit 2; }
mkdir -p build/c1
python -I gates/c1_cache.py document README.md gates/cache/document.txt build/c1/document.txt || exit 1
cp gates/cache/stable.txt gates/cache/change.txt build/c1/
echo "$NOM, cache de $C Go, $N mots par réponse"
for session in stable change document; do
  T=build/c1/${session}_$C.tsv
  rm -f $T
  QK_CACHE_TRACE=$T $QK --cache $C chat "$FICHIER" --seed 7 --max $N --reasoning low < build/c1/$session.txt > build/c1/${session}_$C.reponses.txt 2> build/c1/${session}_$C.journal.txt
  echo "session $session : finie (code $?)"
done
python -I gates/c1_cache.py tableau build/c1 $C
