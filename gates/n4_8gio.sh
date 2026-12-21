#!/usr/bin/env bash
# Chantier NemoChonk — porte N4 : NemoChonk-Nano-95B-A7B (MXFP4) sous le protocole « 8 Gio »
# (gates/p2_protocole.sh : limite sur la mémoire réservée, plafond dur sur la mémoire résidente,
# programme témoin qui ne laisse que 9,5 Gio disponibles sur la machine), 4 questions.
#   - les deux pics de mémoire (résidente et réservée) restent sous 8,0 Go ;
#   - au moins 3,0 mots par seconde.
# Les lignes P2.3 et P3.2 qu'affiche le protocole sont les seuils de Qwen4 : elles ne comptent pas ici.
# Usage (Git Bash, depuis la racine du dépôt, PC au repos) : ./gates/n4_8gio.sh [mots par question, défaut 600] [cache en Go, défaut 2.5] [options de qk]
set -u
cd "$(dirname "$0")/.."
WORDS=${1:-600}
CACHE=${2:-2.5}
export QK_MODELE=dl_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf QK_SUFFIXE=_nemo
./gates/p2_protocole.sh 8 "$WORDS" "$CACHE" "${@:3}" | grep -v "^P2.3\|^P3.2"
python -I - "build/p2_protocole_8${3:+_mtp}_nemo.txt" <<'PY'
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
pics = re.search(r"residente ([\d.]+) Gio, memoire reservee ([\d.]+) Gio", t)
vit = re.search(r"generation ([\d.]+) tokens/s", t)
if not pics or not vit or "code de sortie 0" not in t:
    sys.exit("mesure incomplète : pas de verdict")
go = lambda gib: float(gib) * 2**30 / 1e9
pic, v = max(go(pics[1]), go(pics[2])), float(vit[1])
passe = pic <= 8.0 and v >= 3.0
print(f"N4 : plus haut pic de mémoire {pic:.2f} Go (seuil 8,0), {v:.2f} mots/s (seuil 3,0) : {'passe' if passe else 'ne passe pas'}")
sys.exit(0 if passe else 1)
PY
