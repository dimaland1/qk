#!/bin/bash
# Porte M1 — le petit Ming lit un texte comme le programme officiel.
#
#   ./gates/m1_texte.sh <python de la référence> [convertir]
#
# Il faut : le petit modèle dans dl_ming_tiny/ (dépôt inclusionAI/Ming-3.0-audio-tiny), et un
# Python isolé avec torch, transformers 5.14.1, einops, safetensors, openai-whisper et
# flash-linear-attention (dont un seul fichier sert, voir gates/m1_reference.py).
# Sorties dans build/m1_*.
set -e
cd "$(dirname "$0")/.."
PY="$1"
QK=./engine/target/release/qk.exe
D=dl_ming_tiny
T=gates/p1_3_texte.txt
export PYTHONIOENCODING=utf-8
mkdir -p build $D/qk

if [ "$2" = "convertir" ]; then
  $QK convert $D $D/qk/ming-tiny-bf16.gguf bf16   # experts tels quels : pour vérifier le calcul
  $QK convert $D $D/qk/ming-tiny-q4_0.gguf        # experts en 4 bits : le fichier d'usage
fi

# 1. L'officiel : tel qu'il tourne (16 bits partout), avec ses attentions en 32 bits, puis avec
#    la rotation des positions écrite dans son code.
#    « zero » : les fréquences de position à zéro, ce que le chargement officiel donne en pratique.
#    « rotation » : la formule du code, que le moteur applique par défaut (QK_MING_ROTATE=0 l'ôte).
"$PY" -I gates/m1_reference.py $D $T build/m1_ref_court_zero.bin 1000 attention32 zero
"$PY" -I gates/m1_reference.py $D $T build/m1_ref_long_zero.bin 9600 zero
"$PY" -I gates/m1_reference.py $D $T build/m1_ref_long_attention32_zero.bin 9600 attention32 zero
"$PY" -I gates/m1_reference.py $D $T build/m1_ref_long_attention32_rotation.bin 9600 attention32 rotation

# 2. L'étalon : l'officiel contre lui-même.
"$PY" -I gates/m1_ecart.py build/m1_ref_long_zero.bin build/m1_ref_long_attention32_zero.bin | tee build/m1_etalon.txt

# 3. Le moteur, brique par brique sur le texte court (experts tels quels).
QK_MING_ROTATE=0 $QK --cache 20 agree $D/qk/ming-tiny-bf16.gguf build/m1_ref_court_zero.bin 2>/dev/null | tee build/m1_briques.txt

# 4. Le moteur contre l'officiel sur le texte long, experts tels quels puis en 4 bits.
for f in bf16 q4_0; do
  for r in zero attention32_zero; do
    echo "== qk $f contre officiel $r"
    QK_MING_ROTATE=0 $QK --cache 20 agree $D/qk/ming-tiny-$f.gguf build/m1_ref_long_$r.bin 2>/dev/null
  done
  echo "== qk $f (rotation) contre officiel (rotation)"
  $QK --cache 20 agree $D/qk/ming-tiny-$f.gguf build/m1_ref_long_attention32_rotation.bin 2>/dev/null
done | tee build/m1_accord.txt
