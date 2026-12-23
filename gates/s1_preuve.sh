#!/bin/bash
# Chantier Socle — porte S1 : la dernière preuve sur l'existant, avant de détacher la preuve
# des modèles. Le moteur d'aujourd'hui doit rendre ce que rendait la version figée 0.7.0.
#
#   ./gates/s1_preuve.sh
#
#   noyaux     : `qk kernels` à 0 différence
#   Qwen4      : les 4 empreintes du banc à 150 mots et les 4 à 600 mots ; la même question,
#                la même graine, 8 réglages : 8 réponses identiques (gates/p3_batterie.sh tirage)
#   NemoChonk  : la porte N3, les 4 empreintes du banc, 8 réponses identiques
#                (gates/n6_batterie.sh calcul tirage)
# Ne rejoue pas la vitesse sous 8 Gio ni les 24 tâches de justesse (contrôles de gel d'une
# version, PC au calme). Les vitesses imprimées ici sont données pour mémoire, PC non mis au calme.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
QK=engine/target/release/qk.exe
M=dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
E150="a9fcc70a84d50d80 31488e2f70656583 1fe3375a92bb33ba d16068c550fedd1a"
E600="f93a89e109ec30f5 1797b02d174e7791 bdfaa2f9e12d85ec c8d5ec0080f2d68b"
mkdir -p build
RATES=""
echo "=== Qwen4, empreintes ==="
for n in 150 600; do
  $QK bench "$M" build/p0_q4.txt $n > build/s1_qwen_$n.txt 2>&1
  VUES=$(grep -a -o "fingerprint [0-9a-f]*" build/s1_qwen_$n.txt | cut -d' ' -f2 | tr '\n' ' ' | sed 's/ $//')
  ATTENDU=$([ $n = 150 ] && echo "$E150" || echo "$E600")
  if [ "$VUES" = "$ATTENDU" ]; then echo "$n mots : les 4 empreintes attendues"; else echo "$n mots : empreintes DIFFÉRENTES : $VUES"; RATES="$RATES [Qwen4 $n]"; fi
  grep -a -i "tokens/s\|mots/s" build/s1_qwen_$n.txt | tail -2 | cut -c1-160
done
echo "=== Qwen4, tirage ==="
./gates/p3_batterie.sh tirage 2>&1 | grep -a -v "^===" | tee build/s1_qwen_tirage.txt
grep -a -q "DIFFÉRENT\|ne passe pas" build/s1_qwen_tirage.txt && RATES="$RATES [Qwen4 tirage]"
echo "=== NemoChonk, calcul et tirage ==="
./gates/n6_batterie.sh calcul tirage 2>&1 | grep -a -v "^===" | tee build/s1_nemo.txt
grep -a -q "DIFFÉRENT\|RATÉ\|ne passe pas" build/s1_nemo.txt && RATES="$RATES [NemoChonk]"
grep -a -q "empreintes du banc : les 4 attendues" build/s1_nemo.txt || RATES="$RATES [NemoChonk empreintes]"
grep -a -q " 0 different" build/n6_noyaux.txt || RATES="$RATES [noyaux]"
echo
if [ -z "$RATES" ]; then echo "S1 : passe"; else echo "S1 : ne passe pas —$RATES"; fi
