#!/bin/bash
# La batterie : une seule, pour tous les modèles (chantier Socle, porte S3).
#
#   ./gates/batterie.sh [dossier de fiches]          (par défaut : gates/empreintes)
#
# Chaque modèle porte sa fiche, gates/empreintes/<nom>.fiche : où est son fichier, d'où il
# vient, ce qu'il doit rendre. La batterie commence par ce qui ne demande aucun modèle (les
# tests du socle, `qk kernels`), puis passe sur chaque fiche :
#   fichier absent : « absent, sauté », sans faire échouer le reste ;
#   BANC_<n>       : les 4 empreintes de `qk bench` à n mots (texte : gates/empreintes/banc.txt) ;
#   TIRAGE=oui     : la même question, la même graine, 8 réglages (fils, cache, calcul simple) :
#                    8 réponses identiques ;
#   ACCORD         : `qk agree` contre une référence gardée du programme officiel : les lignes attendues.
# Ajouter un modèle, c'est ajouter une fiche ; en retirer un du disque ne casse rien.
# Ne mesure ni la vitesse ni la justesse : ce sont les contrôles de gel d'une version, PC au
# calme (gates/p3_batterie.sh et gates/n6_batterie.sh, contrôles « vitesse » et « justesse »).
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
FICHES=${1:-gates/empreintes}
QK=engine/target/release/qk.exe
TEXTE=gates/empreintes/banc.txt
Q="Écris une fonction Rust qui lit un fichier ligne par ligne et compte les mots, puis explique-la en quelques phrases."
mkdir -p build
RATES=""; VUS=0; ABSENTS=0

echo "=== sans modèle ==="
(cd engine && cargo build --release --quiet) || exit 1
(cd engine && cargo test --release -- --skip a_written_sound --skip the_microphone 2>&1) | grep -a "^test result" | tee build/batterie_tests.txt
grep -q "^test result: ok" build/batterie_tests.txt || RATES="$RATES [tests du socle]"
$QK kernels | tail -1 | tee build/batterie_noyaux.txt
grep -q " 0 different" build/batterie_noyaux.txt || RATES="$RATES [noyaux]"

for fiche in "$FICHES"/*.fiche; do
  [ -f "$fiche" ] || continue
  unset NOM FICHIER SOURCE OPTIONS TIRAGE ACCORD ACCORD_ATTENDU
  for v in ${!BANC_*}; do unset "$v"; done
  . "$fiche"
  cle=$(basename "$fiche" .fiche)
  echo "=== $NOM ==="
  if [ ! -f "$FICHIER" ]; then
    echo "absent, sauté ($FICHIER)"
    ABSENTS=$((ABSENTS + 1))
    continue
  fi
  VUS=$((VUS + 1))
  for v in ${!BANC_*}; do
    n=${v#BANC_}
    VUES=$($QK bench "$FICHIER" $TEXTE $n $OPTIONS 2>&1 | tee build/batterie_${cle}_$n.txt | grep -a -o "fingerprint [0-9a-f]*" | cut -d' ' -f2 | tr '\n' ' ' | sed 's/ $//')
    if [ "$VUES" = "${!v}" ]; then echo "banc à $n mots : les 4 empreintes attendues"; else echo "banc à $n mots : empreintes DIFFÉRENTES : $VUES"; RATES="$RATES [$cle banc $n]"; fi
  done
  if [ "$TIRAGE" = oui ]; then
    R=build/rep_$cle
    mkdir -p $R
    ecrit() { n=$1; shift; $QK "$@" chat "$FICHIER" "$Q" --seed 7 --max 200 --reasoning low 2> /dev/null > $R/$n.txt; }
    ecrit reference
    ecrit encore; ecrit fils2 --threads 2; ecrit fils12 --threads 12; ecrit cache1 --cache 1; ecrit cache12 --cache 12
    ecrit simple --kernel simple; ecrit simple_cache1 --kernel simple --cache 1
    IDENTIQUES=0
    [ -s $R/reference.txt ] || RATES="$RATES [$cle réponse vide]"
    for f in encore fils2 fils12 cache1 cache12 simple simple_cache1; do
      if cmp -s $R/reference.txt $R/$f.txt; then IDENTIQUES=$((IDENTIQUES + 1)); else echo "tirage $f : DIFFÉRENT"; RATES="$RATES [$cle tirage $f]"; fi
    done
    echo "tirage : référence de $(wc -c < $R/reference.txt) octets, $((IDENTIQUES + 1)) réponses identiques sur 8 réglages"
  fi
  if [ -n "$ACCORD" ]; then
    $QK --cache 4 agree "$FICHIER" "$ACCORD" 2> /dev/null > build/batterie_${cle}_accord.txt
    for ligne in "${ACCORD_ATTENDU[@]}"; do
      if grep -a -q -F "$ligne" build/batterie_${cle}_accord.txt; then echo "accord : $ligne"; else echo "accord DIFFÉRENT, attendu : $ligne"; RATES="$RATES [$cle accord]"; fi
    done
  fi
done

echo
echo "modèles vérifiés : $VUS ; absents : $ABSENTS"
if [ -n "$RATES" ]; then echo "batterie : ne passe pas —$RATES"; exit 1; fi
if [ $VUS = 0 ]; then echo "batterie : aucun modèle présent, seul le socle est prouvé"; exit 2; fi
echo "batterie : passe"
