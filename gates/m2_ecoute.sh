#!/bin/bash
# Porte M2 — le petit Ming écoute un son et répond comme le programme officiel.
#
#   ./gates/m2_ecoute.sh <python de la référence> <son.wav> [mots de réponse au plus]
#
# Il faut : ce que demande gates/m1_texte.sh (modèle converti, Python isolé), plus torchaudio
# et soundfile dans ce Python (le code officiel s'en sert pour lire le son).
# Son de la porte : examples/audio/introduce_ant_group.wav du dépôt officiel
# (inclusionAI/Ming-3.0-audio-flash), « 介绍一下蚂蚁集团。 », 2,48 s.
# Deux tâches, celles de l'exemple officiel : répondre à la question parlée (chat), transcrire (asr).
# Sorties dans build/m2_*.
set -e
cd "$(dirname "$0")/.."
PY="$1"
SON="$2"
MOTS="${3:-96}"
QK=./engine/target/release/qk.exe
D=dl_ming_tiny
NOM=$(basename "$SON" .wav)

for tache in chat asr; do
  # l'officiel : attentions et oreille en 32 bits, rotation des positions de son propre code
  "$PY" -I gates/m2_reference.py $D "$SON" build/m2_ref_${NOM}_${tache}.bin $tache $MOTS attention32 oreille32 rotation | tee build/m2_ref_${NOM}_${tache}.txt
  for f in bf16 q4_0; do
    echo "== qk $f, $tache"
    $QK --cache 20 hear $D/qk/ming-tiny-$f.gguf "$SON" build/m2_ref_${NOM}_${tache}.bin $MOTS 2>/dev/null | grep -v "audio-bloc" | tee build/m2_qk_${NOM}_${tache}_$f.txt
    "$PY" -I gates/m2_texte.py $D $(grep "^tokens:" build/m2_qk_${NOM}_${tache}_$f.txt | cut -d: -f2)
  done
done
