#!/bin/bash
# Porte V-M6 — la voix s'arrête : un texte écrit pour être lu (liste, chiffres, parenthèses,
# gras) ne donne plus de morceau de son qui ne finit pas.
#
#   ./gates/vm6_arret.sh [fichier voix] [tirages]
#
# Le texte : gates/vm6_recette.txt, la réponse du petit Ming à « donne-moi une recette de tarte
# aux pommes », celle où le défaut a été trouvé (un morceau de 69 s au lieu de 2).
# Deux passes de N tirages chacune :
#   - tel quel (--raw), pour mémoire : combien de morceaux le filet a dû redire ;
#   - rendu disable (le défaut) : la porte.
# Passe si, texte rendu disable, aucun morceau n'a dû être redit, et si dans les deux passes
# aucun morceau ne dépasse 12 s de son.
set -e
cd "$(dirname "$0")/.."
VOIX=${1:-dl_ming_voix/qk/ming-voix-q8.gguf}
N=${2:-6}
QK=./engine/target/release/qk.exe
mkdir -p build
verdict=passe
for mode in "--raw" ""; do
  morceaux=0; redits=0; coupes=0; long=0
  for s in $(seq 1 "$N"); do
    out=$(QK_PROFILE=1 $QK speak "$VOIX" build/vm6.wav "$(cat gates/vm6_recette.txt)" --language fr --seed "$s" $mode 2>&1)
    morceaux=$((morceaux + $(echo "$out" | grep -cE "^\[ *[0-9.]+ s of sound in")))
    redits=$((redits + $(echo "$out" | grep -c "did not stop, said again" || true)))
    coupes=$((coupes + $(echo "$out" | grep -c "did not stop, cut short" || true)))
    l=$(echo "$out" | grep -oE "^\[ *[0-9.]+ s of sound in" | grep -oE "[0-9.]+" | sort -n | tail -1)
    long=$(awk "BEGIN{print ($l > $long) ? $l : $long}")
  done
  echo "texte ${mode:-rendu disable} : $morceaux morceaux, $redits redits, $coupes coupes, le plus long $long s"
  if awk "BEGIN{exit !($long > 12)}"; then verdict="ne passe pas"; fi
  if [ -z "$mode" ] && [ $((redits + coupes)) -gt 0 ]; then verdict="ne passe pas"; fi
done
echo "V-M6 : $verdict"
