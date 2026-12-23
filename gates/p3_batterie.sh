#!/bin/bash
# Porte P3.5 : la batterie de contrôle d'une version figée (voir PLAN.md, phase 3).
#   calcul   : `qk noyaux` à 0 différence, texte imposé identique au bit près à la phase 1 (gates/p2_2.sh)
#   tirage   : la même question, la même graine, 8 réglages différents : 8 réponses identiques
#   vitesse  : 3 essais du protocole sous 8 Gio, écart d'au plus 5 %, mémoire d'au plus 8,0 Go
#   justesse : 8 tâches vérifiables, 3 tirages chacune, au moins 20 réussites sur 24 (gates/p3_justesse.py)
# Usage : ./gates/p3_batterie.sh [calcul] [tirage] [vitesse] [justesse]     (sans argument : les quatre)
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
M=${QK_MODELE:-dl_huihui/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
QK=engine/target/release/qk.exe
(cd engine && cargo build --release --quiet) || exit 1
RATES=""
for controle in ${*:-calcul tirage vitesse justesse}; do
  echo "=== $controle ==="
  case $controle in
  calcul)
    $QK kernels | tee build/p3_noyaux.txt | tail -1
    grep -q " 0 different" build/p3_noyaux.txt || RATES="$RATES [noyaux]"
    ./gates/p2_2.sh | grep -v "^token " || RATES="$RATES [texte imposé]"
    ;;
  tirage)
    mkdir -p build/rep
    Q="Écris une fonction Rust qui lit un fichier ligne par ligne et compte les mots, puis explique-la en quelques phrases."
    ecrit() { n=$1; shift; $QK "$@" chat "$M" "$Q" --seed 7 --max 200 --reasoning low 2> /dev/null > build/rep/$n.txt; }
    ecrit reference
    ecrit encore; ecrit fils2 --threads 2; ecrit fils12 --threads 12; ecrit cache1 --cache 1; ecrit cache12 --cache 12
    ecrit simple --kernel simple; ecrit simple_cache1 --kernel simple --cache 1
    echo "référence : $(wc -c < build/rep/reference.txt) octets"
    [ -s build/rep/reference.txt ] || RATES="$RATES [réponse vide]"
    for f in encore fils2 fils12 cache1 cache12 simple simple_cache1; do
      if cmp -s build/rep/reference.txt build/rep/$f.txt; then echo "$f : identique"; else echo "$f : DIFFÉRENT"; RATES="$RATES [tirage $f]"; fi
    done
    ;;
  vitesse)
    : > build/p3_vitesse.txt
    for essai in 1 2 3; do
      ./gates/p2_protocole.sh 8 600 4 2>&1 | grep -E "generation|^P2\.1" | sed "s/^/essai $essai : /" | tee -a build/p3_vitesse.txt
    done
    python -I - build/p3_vitesse.txt <<'PY' || RATES="$RATES [vitesse]"
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
v = [float(x) for x in re.findall(r"generation ([\d.]+) tokens/s", t)]
m = [max(float(a), float(b)) for a, b in re.findall(r"pic résident ([\d.]+) Go, pic réservé ([\d.]+) Go", t)]
if len(v) != 3 or len(m) != 3:
    sys.exit("mesure incomplète : pas de verdict")
moyenne, ecart = sum(v) / 3, 100 * (max(v) - min(v)) / (sum(v) / 3)
ok = ecart <= 5 and max(m) <= 8.0
print(f"vitesse : {moyenne:.2f} mots/s en moyenne ({min(v):.2f} à {max(v):.2f}), écart {ecart:.1f} % (seuil 5) ; mémoire {max(m):.2f} Go au plus (seuil 8,0) : {'passe' if ok else 'ne passe pas'}")
sys.exit(0 if ok else 1)
PY
    ;;
  justesse)
    python -I gates/p3_justesse.py 3 8089 || RATES="$RATES [justesse]"
    ;;
  *) echo "contrôle inconnu : $controle"; exit 1 ;;
  esac
done
if [ -n "$RATES" ]; then echo "P3.5 ne passe pas :$RATES"; exit 1; fi
echo "P3.5 : les contrôles lancés passent."
