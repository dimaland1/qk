#!/bin/bash
# Chantier Socle — porte S6 : la conversation parlée sort de main.rs sans rien changer à ce
# qu'elle fait.
#
#   ./gates/s6_voix.sh avant     avant le déplacement : les portes de la voix, résultats gardés
#   ./gates/s6_voix.sh apres     après : les mêmes portes, comparées à « avant »
#
# Rejoue V-M4 (le décodeur de son contre l'officiel), V-M5 (le moteur dit un texte, et répond à
# voix haute : c'est le chemin du haut-parleur et de la découpe en phrases) et V-M6 (la voix
# s'arrête), puis garde :
#   - leurs lignes de résultat, sans celles qui portent un temps de calcul ;
#   - l'empreinte (sha256) de chaque fichier qu'elles font écrire au moteur : sons, tranches,
#     consignes. Un son identique à l'octet près est la preuve la plus forte.
# « apres » passe si les trois portes passent et si rien ne diffère d'« avant ».
# Il faut le Python isolé de la référence (variable QK_MING_PYTHON, sinon celui de la porte M1),
# pour la première partie de V-M5. Le micro lui-même ne se rejoue pas sans quelqu'un devant.
cd "$(dirname "$0")/.." || exit 1
QUAND=${1:?avant ou apres}
PY=${QK_MING_PYTHON:?"QK_MING_PYTHON : le Python du programme officiel de Ming"}
mkdir -p build
OUT=build/s6_$QUAND.txt
{
  echo "=== V-M4 ==="; python -I gates/vm4_voix.py 2>&1
  echo "=== V-M5 ==="; "$PY" -I gates/vm5_voix.py 2>&1 | grep -a -v "Warning\|warn(" 
  echo "=== V-M6 ==="; ./gates/vm6_arret.sh 2>&1
} > build/s6_${QUAND}_brut.txt
grep -a -v "^vitesse\|^qk speak\|^qk chat --speak\|^le moteur seul" build/s6_${QUAND}_brut.txt > $OUT
echo "=== fichiers écrits par le moteur ===" >> $OUT
sha256sum build/vm4_moteur.bin build/vm4_moteur.wav build/vm5_corpus.txt build/vm5_moteur.wav build/vm5_reponse.wav build/vm6.wav >> $OUT
cat $OUT
[ "$QUAND" = avant ] && exit 0
echo
RATES=""
for porte in V-M4 V-M5 V-M6; do grep -a -q "^$porte : passe" $OUT || RATES="$RATES [$porte]"; done
if cmp -s build/s6_avant.txt $OUT; then echo "comparaison : les mêmes résultats et les mêmes fichiers qu'avant, à l'octet près"; else echo "comparaison : DIFFÉRENCES"; diff build/s6_avant.txt $OUT | head -20; RATES="$RATES [comparaison]"; fi
if [ -z "$RATES" ]; then echo "S6 (voix) : passe"; else echo "S6 (voix) : ne passe pas —$RATES"; fi
