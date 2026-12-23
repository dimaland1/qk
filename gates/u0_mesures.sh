#!/usr/bin/env bash
# Chantier Puissance — porte U0 : les mesures de départ, sans rien changer aux réponses.
#   (a) et (d) : `qk probe` — débit de lecture de la mémoire de 1 à 12 fils ; chaque noyau seul,
#                sur des poids qui tiennent près d'un cœur puis sur un flux de 2 Go ;
#   (b)        : octets de poids passés dans les produits par mot écrit et par mot lu, pour les
#                deux modèles (`qk bench`, `qk agree`) ;
#   (e)        : les vitesses de Qwen4 remesurées : sans limite de mémoire, lecture du prompt,
#                sous 8 Gio sans puis avec le module MTP ;
#   (f)        : pour NemoChonk, la part des choix d'un paquet de lecture qui tombent sur un
#                expert qu'un autre mot du paquet a aussi choisi (`qk agree`).
# Le plafond (c) se calcule à la main : débit de (a) divisé par les octets de (b).
# Usage (Git Bash, depuis la racine du dépôt, PC au repos) : ./gates/u0_mesures.sh [sonde] [qwen] [nemo] [sous8]
set -u
cd "$(dirname "$0")/.."
M=dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
S=dl_mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf
N=dl_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
QK=engine/target/release/qk.exe
(cd engine && cargo build --release --quiet) || exit 1
mkdir -p build
for partie in ${*:-sonde qwen nemo sous8}; do
  echo "=== $partie ==="
  case $partie in
  sonde)
    $QK probe | tee build/u0_probe.txt ;;
  qwen)
    $QK --cache 20 bench "$M" build/p0_q4.txt 600 > build/u0_qwen_ecriture.txt 2>&1
    grep -a "fingerprint\|generation\|per token:\|weights gone" build/u0_qwen_ecriture.txt
    $QK --cache 20 agree "$M" build/p1_3_a.bin build/u0_qwen_lecture.bin > build/u0_qwen_lecture.txt 2>&1
    grep -a "read at\|tokens read by\|top token" build/u0_qwen_lecture.txt | tr '\r' '\n' | grep -a "read at\|tokens read by\|top token" ;;
  nemo)
    $QK --cache 2.5 bench "$N" build/p0_q4.txt 150 > build/u0_nemo_ecriture.txt 2>&1
    grep -a "fingerprint\|generation\|questions read\|per token:\|weights gone" build/u0_nemo_ecriture.txt
    $QK --cache 2.5 agree "$N" build/n3_a.bin build/u0_nemo_lecture.bin > build/u0_nemo_lecture.txt 2>&1
    grep -a "read at\|experts, batches\|top token" build/u0_nemo_lecture.txt | tr '\r' '\n' | grep -a "read at\|experts, batches\|top token" ;;
  sous8)
    ./gates/p2_protocole.sh 8 600 4 > build/u0_sous8.txt 2>&1
    grep -a "fingerprint\|generation\|per token:\|^P2\|^P3\|residente" build/u0_sous8.txt
    ./gates/p2_protocole.sh 8 600 4 --mtp "$S" --ahead 2 --sure 0.7 > build/u0_sous8_mtp.txt 2>&1
    grep -a "fingerprint\|generation\|per token:\|MTP module\|^P2\|^P3\|residente" build/u0_sous8_mtp.txt ;;
  *) echo "partie inconnue : $partie"; exit 1 ;;
  esac
done
