#!/usr/bin/env bash
# Portes P5.3 et P5.7 : toutes les portes précédentes repassent sur la version finale.
#
#   ./gates/p5_3.sh exact    ce qui ne mesure aucune vitesse (la machine peut servir à autre chose) :
#                      P1.1 découpage en mots, P1.2 opérations, P1.3 texte imposé, P1.4 gabarit et
#                      client OpenAI, P2.2 calcul au bit près, même tirage même réponse, justesse,
#                      P5.6 lecture reprise du disque.
#   ./gates/p5_3.sh vitesse  les mesures de vitesse, sur une machine calme :
#                      P2.1, P2.3, P3.2 (trois passages sous 8 Gio), P3.3 (sans limite de mémoire),
#                      P3.4 (lecture du prompt), P4.1 et P4.2 (avec le module MTP), P5.5 (premier
#                      message d'OpenCode, réglage court).
#
# Pour P3.2, P3.3 et P3.4, non passées en phase 3, le plan demande que la version finale ne soit
# pas plus lente que la version 0.3.1 : 10,8 mots/s sous 8 Gio, 12,4 sans limite, 37,6 en lecture.
# Chaque étape écrit sa sortie complète dans build/p5_3_<étape>.txt ; le résumé va dans build/p5_3_<partie>.txt.
set -u
cd "$(dirname "$0")/.."
M=dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
S=dl_mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf
QK=engine/target/release/qk.exe
PART=${1:?usage : ./gates/p5_3.sh exact|vitesse}
mkdir -p build
(cd engine && cargo build --release --quiet) || exit 1
SUM=build/p5_3_$PART.txt
: > "$SUM"
# etape <nom de fichier> <titre> <lignes gardées dans le résumé> <commande…>
etape() {
  local name=$1 title=$2 keep=$3; shift 3
  echo "=== $title ===" | tee -a "$SUM"
  "$@" > "build/p5_3_$name.txt" 2>&1
  local code=$?
  tail -n "$keep" "build/p5_3_$name.txt" | cut -c1-220 | tee -a "$SUM"
  echo "code de sortie $code" | tee -a "$SUM"
}
client() {
  "$QK" --mtp "$S" --saved off serve "$M" --port 8089 > build/p5_3_serveur.txt 2>&1 &
  local srv=$!
  sleep 8
  python -I gates/p1_4_client.py 8089
  local code=$?
  kill "$srv" 2>/dev/null
  return $code
}
case $PART in
exact)
  etape p1_1 "P1.1 : découpage en mots" 4 ./gates/p1_1.sh
  etape p1_2 "P1.2 : chaque opération contre llama.cpp" 3 ./gates/p1_2.sh
  etape p1_3 "P1.3 : texte imposé" 6 ./gates/p1_3.sh
  etape p1_4g "P1.4 : gabarit" 1 python -I gates/p1_4_gabarit.py "$M" "$QK"
  etape p1_4c "P1.4 : client OpenAI officiel" 1 client
  etape batterie "P2.2 et P3.5 : calcul, tirage, justesse" 30 ./gates/p3_batterie.sh calcul tirage justesse
  etape garde "P5.6 : lecture reprise du disque contre lecture complète" 2 python -I gates/p5_garde.py --mtp "$S"
  ;;
vitesse)
  etape sous8 "P2.1, P2.3, P3.2 : trois passages sous 8 Gio, sans module" 8 ./gates/p3_batterie.sh vitesse
  cp build/p2_protocole_8.txt build/p5_3_sans_module.txt
  etape libre "P3.3 : écriture sans limite de mémoire" 2 "$QK" --cache 20 bench "$M" build/p0_q4.txt 600
  etape lecture "P3.4 : lecture du prompt (3 267 mots)" 4 "$QK" --cache 20 agree "$M" build/p1_3_a.bin build/p3_long20.bin
  etape mtp "P4.2 : sous 8 Gio avec le module MTP" 6 ./gates/p2_protocole.sh 8 600 4 --mtp "$S" --ahead 2 --sure 0.7
  etape demarrage "P5.5 : premier message d'OpenCode, réglage court" 6 ./gates/p5_demarrage.sh court --mtp "$S"
  echo "=== P4.1 : mêmes empreintes avec et sans module ===" | tee -a "$SUM"
  grep -a -o "fingerprint [0-9a-f]*" build/p5_3_sans_module.txt > build/p5_3_e1.txt
  grep -a -o "fingerprint [0-9a-f]*" build/p2_protocole_8_mtp.txt > build/p5_3_e2.txt
  if [ -s build/p5_3_e1.txt ] && cmp -s build/p5_3_e1.txt build/p5_3_e2.txt; then echo "$(wc -l < build/p5_3_e1.txt) empreintes identiques : P4.1 passe" | tee -a "$SUM"; else echo "empreintes différentes ou absentes : P4.1 ne passe pas" | tee -a "$SUM"; fi
  ;;
*) echo "partie inconnue : $PART"; exit 1 ;;
esac
