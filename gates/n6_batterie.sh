#!/bin/bash
# Chantier NemoChonk — porte N6 : la batterie de contrôle de la porte P3.5 (gates/p3_batterie.sh),
# adaptée à NemoChonk-Nano-95B-A7B (MXFP4). Mêmes quatre contrôles, mêmes seuils :
#   calcul   : `qk kernels` à 0 différence ; la porte N3 (opérations, texte imposé de 3 175 mots,
#              lecture d'un coup et par morceaux identiques au bit près) ; les 4 empreintes du banc
#   tirage   : la même question, la même graine, 8 réglages différents : 8 réponses identiques
#   vitesse  : 3 essais du protocole sous 8 Gio (gates/n4_8gio.sh), écart d'au plus 5 %, mémoire
#              d'au plus 8,0 Go, mêmes empreintes aux trois essais
#   justesse : 8 tâches vérifiables, 3 tirages chacune, au moins 20 réussites sur 24
# Usage : ./gates/n6_batterie.sh [calcul] [tirage] [vitesse] [justesse]     (sans argument : les quatre)
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
M=dl_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
QK=engine/target/release/qk.exe
EMPREINTES="d115ed7acedca14f 74a17b56f44620bc fbc0829f997da7b2 3ac2c310bc84d9ba"
(cd engine && cargo build --release --quiet) || exit 1
mkdir -p build
RATES=""
for controle in ${*:-calcul tirage vitesse justesse}; do
  echo "=== $controle ==="
  case $controle in
  calcul)
    $QK kernels | tee build/n6_noyaux.txt | tail -1
    grep -q " 0 different" build/n6_noyaux.txt || RATES="$RATES [noyaux]"
    ./gates/n3_accord.sh > build/n6_accord.txt 2>&1 || RATES="$RATES [N3]"
    grep -a "^ *largest gap:\|top token identical\|^N3 " build/n6_accord.txt | cut -c1-200
    VUES=$($QK bench "$M" build/p0_q4.txt 150 --cache 2.5 2>&1 | grep -a -o "fingerprint [0-9a-f]*" | cut -d' ' -f2 | tr '\n' ' ' | sed 's/ $//')
    if [ "$VUES" = "$EMPREINTES" ]; then echo "empreintes du banc : les 4 attendues"; else echo "empreintes du banc DIFFÉRENTES : $VUES"; RATES="$RATES [empreintes]"; fi
    ;;
  tirage)
    mkdir -p build/rep_nemo
    Q="Écris une fonction Rust qui lit un fichier ligne par ligne et compte les mots, puis explique-la en quelques phrases."
    ecrit() { n=$1; shift; $QK "$@" chat "$M" "$Q" --seed 7 --max 200 --reasoning low 2> /dev/null > build/rep_nemo/$n.txt; }
    ecrit reference
    ecrit encore; ecrit fils2 --threads 2; ecrit fils12 --threads 12; ecrit cache1 --cache 1; ecrit cache12 --cache 12
    ecrit simple --kernel simple; ecrit simple_cache1 --kernel simple --cache 1
    echo "référence : $(wc -c < build/rep_nemo/reference.txt) octets"
    [ -s build/rep_nemo/reference.txt ] || RATES="$RATES [réponse vide]"
    for f in encore fils2 fils12 cache1 cache12 simple simple_cache1; do
      if cmp -s build/rep_nemo/reference.txt build/rep_nemo/$f.txt; then echo "$f : identique"; else echo "$f : DIFFÉRENT"; RATES="$RATES [tirage $f]"; fi
    done
    ;;
  vitesse)
    : > build/n6_vitesse.txt
    for essai in 1 2 3; do
      ./gates/n4_8gio.sh 600 2.5 2>&1 | grep -a -E "fingerprint|^N4" | sed "s/^/essai $essai : /" | tee -a build/n6_vitesse.txt | grep -a "N4"
    done
    python -I - build/n6_vitesse.txt <<'PY' || RATES="$RATES [vitesse]"
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
v = [float(x) for x in re.findall(r"([\d.]+) mots/s \(seuil 3,0\)", t)]
m = [float(x) for x in re.findall(r"pic de mémoire ([\d.]+) Go", t)]
e = [tuple(re.findall(rf"essai {i} : .*fingerprint ([0-9a-f]+)", t)) for i in (1, 2, 3)]
if len(v) != 3 or len(m) != 3 or not all(len(x) == 4 for x in e):
    sys.exit("mesure incomplète : pas de verdict")
moyenne, ecart = sum(v) / 3, 100 * (max(v) - min(v)) / (sum(v) / 3)
memes = e[0] == e[1] == e[2]
ok = ecart <= 5 and max(m) <= 8.0 and memes
print(f"vitesse : {moyenne:.2f} mots/s en moyenne ({min(v):.2f} à {max(v):.2f}), écart {ecart:.1f} % (seuil 5) ; mémoire {max(m):.2f} Go au plus (seuil 8,0) ; "
      f"empreintes {'identiques aux trois essais' if memes else 'DIFFÉRENTES'} : {'passe' if ok else 'ne passe pas'}")
sys.exit(0 if ok else 1)
PY
    ;;
  justesse)
    QK_MODELE="$M" QK_OPTIONS="--cache 2.5" QK_SUFFIXE=_nemo python -I gates/p3_justesse.py 3 8089 || RATES="$RATES [justesse]"
    ;;
  *) echo "contrôle inconnu : $controle"; exit 1 ;;
  esac
done
if [ -n "$RATES" ]; then echo "N6 ne passe pas :$RATES"; exit 1; fi
echo "N6 : les contrôles lancés passent."
