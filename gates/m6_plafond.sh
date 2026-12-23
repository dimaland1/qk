#!/bin/bash
# Chantier Ming, étape 6 de la trame — la mémoire du petit Ming sous un plafond imposé.
#
#   ./gates/m6_plafond.sh [sons des questions...]
#
# Un échange parlé entier : chaque question est un son (par défaut trois questions prises au
# micro, gardées dans build/), le modèle l'écoute, écrit sa réponse et la dit (le son est écrit
# dans un fichier, pas joué). Quatre passes du même échange, même tirage :
#   libre   sans plafond, réglages par défaut : la référence, et ses pics de mémoire ;
#   8 Gio   plafond dur sur la mémoire résidente et limite sur la mémoire réservée, réglages
#           par défaut : c'est la porte ;
#   6 Gio   même chose avec un cache d'experts de 1 Go ; pour information ;
#   4 Gio   même chose avec le cache d'experts au minimum ; pour information.
# La porte passe si, sous 8 Gio, le programme finit normalement, écrit les mêmes réponses et
# le même son que sans plafond (à l'octet près), et si ses deux pics restent sous 8 Gio.
# Les questions sont données comme fichiers de son, comme les écrit le mode micro, mais sans
# sa consigne : la mémoire n'en dépend pas. Ce n'est pas une mesure de vitesse.
cd "$(dirname "$0")/.." || exit 1
QK='engine\target\release\qk.exe'  # chemin Windows : c'est p0_cap qui le lance
M=dl_ming_tiny/qk/ming-tiny-q4_0.gguf
V=dl_ming_voix/qk/ming-voix-q8.gguf
[ $# -gt 0 ] || set -- build/micro_question.wav build/micro_q2.wav build/micro_q3.wav
(cd engine && cargo build --release --quiet) || exit 1
[ -x build/p0_cap.exe ] || gcc -O2 gates/p0_cap.c -o build/p0_cap.exe -lpsapi || exit 1
mkdir -p build
: > build/m6_questions.txt
for son in "$@"; do [ -f "$son" ] && echo "$son" >> build/m6_questions.txt; done
echo "échange de $(wc -l < build/m6_questions.txt) questions parlées"
passe() { # nom, plafond en Gio (0 = libre), options de qk
  local nom=$1 gio=$2; shift 2
  ./build/p0_cap.exe "$gio" "$gio" $QK "$@" chat $M --speak $V --language fr --silent --sound build/m6_$nom.wav --seed 7 --max 200 < build/m6_questions.txt > build/m6_$nom.brut.txt 2> build/m6_$nom.journal.txt
  grep -a -v "^\[p0_cap\]" build/m6_$nom.brut.txt > build/m6_$nom.txt
  local pics; pics=$(grep -a "pics atteints" build/m6_$nom.brut.txt | sed 's/.*pics atteints : //; s/, defauts.*//')
  local code; code=$(grep -a -o "code de sortie [0-9]*" build/m6_$nom.brut.txt | grep -o "[0-9]*$")
  local meme="—"
  if [ "$nom" != libre ]; then
    if cmp -s build/m6_libre.txt build/m6_$nom.txt && cmp -s build/m6_libre.wav build/m6_$nom.wav; then meme="mêmes réponses, même son"; else meme="RÉPONSES OU SON DIFFÉRENTS"; fi
  fi
  echo "$nom : code de sortie ${code:-?} ; $pics ; $meme"
  grep -a "answer said" build/m6_$nom.journal.txt | sed 's/ →.*//' | cut -c1-160
  [ "${code:-1}" = 0 ] && [ "$meme" != "RÉPONSES OU SON DIFFÉRENTS" ]
}
passe libre 0 || { echo "la référence sans plafond a échoué"; exit 1; }
passe 8gio 8; P8=$?
passe 6gio 6 --cache 1; P6=$?
passe 4gio 4 --cache 0; P4=$?
python -I - <<'PY'
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = open("build/m6_8gio.brut.txt", encoding="utf-8", errors="replace").read()
p = re.search(r"residente ([\d.]+) Gio, memoire reservee ([\d.]+) Gio", t)
print(f"sous 8 Gio : pic résident {p[1]} Gio, pic réservé {p[2]} Gio" if p else "pics non lus")
sys.exit(0 if p and max(float(p[1]), float(p[2])) <= 8.0 else 1)
PY
PICS=$?
echo
[ $P6 = 0 ] && echo "pour information : tient aussi sous 6 Gio (cache de 1 Go)" || echo "pour information : ne tient pas sous 6 Gio"
[ $P4 = 0 ] && echo "pour information : tient aussi sous 4 Gio (cache au minimum)" || echo "pour information : ne tient pas sous 4 Gio"
if [ $P8 = 0 ] && [ $PICS = 0 ]; then echo "étape 6 (plafond de 8 Gio) : passe"; else echo "étape 6 (plafond de 8 Gio) : ne passe pas"; exit 1; fi
