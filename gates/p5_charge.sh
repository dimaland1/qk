#!/usr/bin/env bash
# Phase 5 — porte P5.4 : le test en charge. Sous 8 Go, avec d'autres programmes qui occupent
# le processeur, qk écrit-il au moins aussi vite que llama.cpp sous la même charge ?
#
# La charge est fixe et rejouable (gates/p5_charge.c) : 4 fils qui travaillent 50 % du temps sur une
# table de 64 Mo chacun, soit 2 cœurs occupés sur 6, mémoire comprise. Elle tourne pendant les
# deux mesures, faites l'une après l'autre sous le protocole « 8 Gio » :
#   1. qk avec son module MTP (gates/p2_protocole.sh, 4 questions de 600 mots) ;
#   2. llama.cpp b13435 (gates/p0_protocole.sh, mêmes questions).
# À lancer sur une machine par ailleurs calme : la seule charge doit être celle du script.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p5_charge.sh [fils, défaut 4] [pourcent, défaut 50]
set -u
THREADS=${1:-4}
DUTY=${2:-50}
cd "$(dirname "$0")/.."
mkdir -p build
gcc -O2 gates/p5_charge.c -o build/p5_charge.exe -lwinmm || exit 1
OUT=build/p5_charge.txt

./build/p5_charge.exe "$THREADS" "$DUTY" 3000 > build/p5_charge.out 2>&1 &
LPID=$!
trap 'kill "$LPID" 2>/dev/null' EXIT
for _ in $(seq 1 30); do grep -q "^PRET" build/p5_charge.out 2>/dev/null && break; sleep 1; done
grep "^PRET" build/p5_charge.out || { echo "charge non prête : abandon"; exit 1; }

{
  cat build/p5_charge.out
  echo "=== qk, module MTP, sous 8 Gio et sous charge"
  ./gates/p2_protocole.sh 8 600 4 --mtp dl_mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf --ahead 2 --sure 0.7 | grep -a "generation\|pics atteints\|code de sortie\|^P2\|^P3"
  echo "=== llama.cpp b13435, sous 8 Gio et sous charge"
  ./gates/p0_protocole.sh 8 600 | grep -a "generation\|pics atteints\|code de sortie"
} 2>&1 | tee "$OUT"
kill "$LPID" 2>/dev/null

python -I - "$OUT" <<'PY'
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
qk, llama = t.split("=== llama.cpp")[0], t.split("=== llama.cpp")[-1]
vitesse = r"generation ([\d.]+) (?:mots|tokens)/s"
a, b = re.search(vitesse, qk), re.search(vitesse, llama)
if not a or not b or t.count("code de sortie 0") < 2:
    sys.exit("mesure incomplète : pas de verdict")
a, b = float(a[1]), float(b[1])
print(f"P5.4 : sous charge, qk {a:.2f} mots/s, llama.cpp {b:.2f} mots/s ({a / b:.2f} fois) : {'passe' if a >= b else 'ne passe pas'}")
print("Repères sur machine calme, même protocole : qk 13,99 mots/s, llama.cpp 8,78.")
PY
