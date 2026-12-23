#!/bin/bash
# Chantier Socle — porte S2 : le socle se prouve sans modèle.
#
#   ./gates/s2_socle.sh
#
#   tests          : `cargo test`, sans les deux tests qui touchent le haut-parleur et le micro.
#                    Le socle : calcul (chaque format d'expert et chaque usage d'une matrice
#                    dense contre la définition du format ; chaque noyau rapide contre le noyau
#                    simple, bit pour bit), choix des experts, cache, lecture des experts.
#   contre-épreuve : neuf erreurs introduites exprès, une par une ; chacune doit faire
#                    échouer au moins un test (gates/s2_contre_epreuve.py).
# Aucun modèle n'est lu : le seul fichier est un GGUF de quelques kilo-octets, en deux
# morceaux, écrit par le test dans le dossier temporaire.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
mkdir -p build
{
  echo "== tests sans modèle"
  (cd engine && cargo test --release -- --skip a_written_sound --skip the_microphone 2>&1) | grep "^test \|^running"
  echo "== contre-épreuve"
  python -I gates/s2_contre_epreuve.py
  echo "== tests sur le code remis en état"
  (cd engine && cargo test --release -- --skip a_written_sound --skip the_microphone 2>&1) | grep "^test result"
} 2>&1 | tee build/s2.txt
if [ "$(grep -c "^test result: ok" build/s2.txt)" = 2 ] && ! grep -q "FAILED\|RATÉE\|NE COMPILE PAS" build/s2.txt && grep -q "erreurs attrapées : 9 sur 9" build/s2.txt; then
  echo "S2 : passe" | tee -a build/s2.txt
else
  echo "S2 : ne passe pas" | tee -a build/s2.txt
fi
