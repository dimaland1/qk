#!/usr/bin/env bash
# Phases 2 et 3 — portes P2.1, P2.3 et P3.2 : qk sous le protocole « N Gio » de la phase 0, le même que
# celui appliqué à llama.cpp (gates/p0_protocole.sh), sur les mêmes 4 questions.
#
# Trois verrous :
#   1. limite de N Gio sur la mémoire réservée (Job Object) ;
#   2. plafond dur de N Gio sur la mémoire résidente du processus ;
#   3. programme témoin qui verrouille la mémoire en trop : il ne reste que N + 1,5 Gio
#      disponibles sur toute la machine. qk lit le SSD en direct, il ne se sert de toute
#      façon pas du cache de fichiers de Windows.
#
# P2.1 : les deux pics de mémoire (résidente et réservée) restent sous 8,0 Go, soit 7,45 Gio.
# P2.3 : l'attente du SSD ne dépasse pas 25 ms par mot écrit.
# P3.2 : la vitesse atteint 85 % du plafond calculé en phase 0 (13,2 mots/s avec un cache de
#        4 Go : 17,6 ms de SSD et 59 ms de calcul par mot), soit 11,2 mots/s. Pour repère,
#        llama.cpp sous le même protocole : 8,78 mots/s.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p2_protocole.sh [Gio, défaut 8] [mots par question, défaut 600] [cache en Go, défaut 4] [options de qk]
# Les options de qk viennent après les trois premiers arguments, par exemple pour le module MTP
# (porte P4.2) : ./gates/p2_protocole.sh 8 600 4 --mtp dl_mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf --avance 2 --sur 0.7
set -u
N=${1:-8}
WORDS=${2:-600}
CACHE=${3:-4}
EXTRA=("${@:4}")
cd "$(dirname "$0")/.."
mkdir -p build
(cd engine && cargo build --release --quiet) || exit 1
gcc -O2 gates/p0_ballast.c -o build/p0_ballast.exe -lpsapi && gcc -O2 gates/p0_cap.c -o build/p0_cap.exe -lpsapi || exit 1
python -I gates/p2_questions.py > build/p0_q4.txt
Q=$(cygpath -w "$PWD/engine/target/release/qk.exe")
# QK_MODELE : un autre fichier que le Qwen4 officiel (le relevé prend alors le suffixe QK_SUFFIXE).
M=$(cygpath -w "$PWD/${QK_MODELE:-dl_huihui/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}")
LEAVE=$(python -I -c "print($N + 1.5)")
OUT=build/p2_protocole_$N${EXTRA:+_mtp}${QK_SUFFIXE:-}.txt

./build/p0_ballast.exe "$LEAVE" 3000 > build/p0_ballast.out 2>&1 &
BPID=$!
cleanup() { kill "$BPID" 2>/dev/null; }
trap cleanup EXIT
for _ in $(seq 1 90); do grep -q "^PRET\|erreur" build/p0_ballast.out 2>/dev/null && break; sleep 1; done
grep -q "^PRET" build/p0_ballast.out || { cat build/p0_ballast.out; echo "programme témoin non prêt : abandon"; exit 1; }

{ cat build/p0_ballast.out; timeout 2900 ./build/p0_cap.exe "$N" "$N" "$Q" bench "$M" build/p0_q4.txt "$WORDS" --cache "$CACHE" "${EXTRA[@]}" 2> /dev/null; } | grep -v "debut :\|start:" | tee "$OUT"
python -I - "$OUT" <<'PY'
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
pics = re.search(r"residente ([\d.]+) Gio, memoire reservee ([\d.]+) Gio", t)
vit = re.search(r"generation ([\d.]+) tokens/s", t)
ssd = re.search(r"of which ([\d.]+) ms waiting for the SSD", t)
if not pics or not vit or not ssd or "code de sortie 0" not in t:
    sys.exit("mesure incomplète : pas de verdict")
res, com, v, wait = float(pics[1]), float(pics[2]), float(vit[1]), float(ssd[1])
go = lambda gib: gib * 2**30 / 1e9
print(f"P2.1 : pic résident {go(res):.2f} Go, pic réservé {go(com):.2f} Go (seuil 8,0 Go) : {'passe' if max(go(res), go(com)) <= 8.0 else 'ne passe pas'}")
print(f"P2.3 : {wait:.1f} ms par mot à attendre le SSD (seuil 25) : {'passe' if wait <= 25 else 'ne passe pas'}")
print(f"P3.2 : {v:.2f} mots/s (seuil 11,2 ; llama.cpp sous le même protocole : 8,78) : {'passe' if v >= 11.2 else 'ne passe pas'}")
PY
