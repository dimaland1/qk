#!/bin/bash
# Étape 2 de l'ordre jusqu'au bout — la courbe mémoire → vitesse.
#
#   ./gates/c2_courbe.sh [mots par question, défaut 600]
#
# Pour NemoChonk et pour le Qwen4 oblitéré, le protocole de vitesse sous plafond
# (gates/p2_protocole.sh : limite sur la mémoire réservée, plafond dur sur la mémoire résidente,
# programme témoin qui ne laisse que N + 1,5 Gio à la machine) est rejoué à 8, 12, 16 et 24 Gio.
# Toute la mémoire en plus va au cache d'experts : le cache vaut la taille moins ce que le reste
# du moteur occupe (5,5 Go pour NemoChonk, 4 Go pour le Qwen4), arrondi comme à 8 Go.
# Une taille n'est pas mesurée si la machine n'a pas N + 1 Gio disponibles à ce moment-là.
# C'est une mesure de vitesse : PC au calme.
cd "$(dirname "$0")/.." || exit 1
MOTS=${1:-600}
libre() { python -I -c "
import ctypes
class M(ctypes.Structure):
    _fields_ = [('n', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ('total', 'avail', 'tp', 'ap', 'tv', 'av', 'ae')]
m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); print(int(m.avail / 2**30))"; }
: > build/c2_courbe.tsv
mesure() {  # nom, fiche, cache à 8, 12, 16, 24
  . "$2"
  [ -f "$FICHIER" ] || { echo "$NOM : absent"; return; }
  local caches=("${@:3}") i=0
  for n in 8 12 16 24; do
    c=${caches[$i]}; i=$((i + 1))
    # le programme témoin de la mesure d'avant rend sa mémoire en quelques secondes : attendre
    # qu'elle soit revenue avant de dire qu'elle manque (jusqu'à 90 s)
    for _ in $(seq 1 45); do d=$(libre); [ "$d" -ge $((n + 1)) ] && break; sleep 2; done
    if [ "$d" -lt $((n + 1)) ]; then echo "$NOM, $n Gio : pas mesuré, $d Gio disponibles sur la machine"; printf "%s\t%s\t%s\tpas mesuré (%s Gio disponibles)\n" "$1" "$n" "$c" "$d" >> build/c2_courbe.tsv; continue; fi
    QK_MODELE="$FICHIER" QK_SUFFIXE=_courbe_$1 ./gates/p2_protocole.sh $n "$MOTS" $c > /dev/null 2>&1
    f=build/p2_protocole_${n}_courbe_$1.txt
    python -I - "$f" "$1" "$n" "$c" "$NOM" <<'PY' | tee -a build/c2_courbe.tsv | cut -f5
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
g = lambda motif: (re.search(motif, t) or [None, "?"])[1]
v, trouves, lus, attente = g(r"generation ([\d.]+) tokens/s"), g(r"experts found in the cache: ([\d.]+) %"), g(r"; ([\d.]+) read from the SSD per token"), g(r"of which ([\d.]+) ms waiting for the SSD")
res, com = g(r"residente ([\d.]+) Gio"), g(r"memoire reservee ([\d.]+) Gio")
fini = "code de sortie 0" in t
emp = " ".join(re.findall(r"fingerprint ([0-9a-f]+)", t))
print("\t".join([sys.argv[2], sys.argv[3], sys.argv[4], "mesuré" if fini else "INCOMPLET",
      f"{sys.argv[5]}, {sys.argv[3]} Gio, cache {sys.argv[4]} Go : {v} mots/s, {trouves} % d'experts trouvés, {lus} lus sur le SSD par mot, {attente} ms d'attente du SSD par mot, pics {res} et {com} Gio{'' if fini else ' — INCOMPLET'}",
      v, trouves, lus, attente, res, com, emp]))
PY
  done
}
mesure nemo gates/empreintes/nemochonk.fiche 2.5 6.5 10.5 18.5
mesure oblitere gates/empreintes/qwen4_oblitere.fiche 4 8 12 20
python -I - build/c2_courbe.tsv <<'PY'
import sys
sys.stdout.reconfigure(encoding="utf-8")
lignes = [l.rstrip("\n").split("\t") for l in open(sys.argv[1], encoding="utf-8")]
for nom in ("nemo", "oblitere"):
    emp = {l[11] for l in lignes if l[0] == nom and len(l) > 11}
    if emp: print(f"{nom} : {'mêmes empreintes à toutes les tailles' if len(emp) == 1 else 'EMPREINTES DIFFÉRENTES selon la taille'}")
PY
echo "courbe : finie"
