#!/bin/bash
# Porte L1 : le moteur sous Linux (le texte ; le micro et les haut-parleurs restent sous Windows).
#
#   ./gates/l1_linux.sh [distribution WSL]          (par défaut : Ubuntu)
#
# Lancée depuis Git Bash, sous Windows. Le moteur est compilé pour Linux depuis Windows
# (il faut : rustup target add x86_64-unknown-linux-musl), en un seul fichier autonome, puis
# il tourne dans WSL. Rien n'est installé dans WSL ; le dossier ~/qk-linux y est créé.
#
# Contrôles :
#   1. `qk kernels` sous Linux : 0 résultat différent, noyau AVX-512 puis noyau AVX2 forcé ;
#   2. les tests du socle sous Linux ;
#   3. le petit Ming, copié sur le disque Linux (ext4) et lu en lecture directe (O_DIRECT) :
#      les lignes d'accord de sa fiche pour Linux ; pas de repli annoncé ; le cache de
#      fichiers de Linux ne grossit pas de la taille du modèle ;
#   4. le Qwen4 oblitéré, lu depuis le disque Windows (9p) : les 4 empreintes à 150 mots de
#      sa fiche pour Linux.
# Les valeurs attendues sous Linux (LINUX_ACCORD_ATTENDU, LINUX_BANC_150 dans les fiches) ne
# sont pas celles de Windows : exp, sin, cos, tanh, ln et powf viennent de la bibliothèque de
# maths du système, et leurs derniers bits diffèrent d'un système à l'autre (prouvé le
# 24 décembre 2026 ; la racine carrée et la multiplication-addition, elles, sont identiques).
# Sous Linux la bibliothèque (musl) est dans l'exécutable : ces valeurs ne dépendent pas de
# la distribution.
# Ne mesure pas la vitesse : WSL est une machine virtuelle, et le disque Windows vu depuis
# WSL est lent. Ne mesure pas non plus un plafond de mémoire posé par Linux : ce WSL ne
# laisse pas un simple utilisateur en poser un.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
DISTRO=${1:-Ubuntu}
CIBLE=x86_64-unknown-linux-musl
ICI=/mnt$(pwd)
mkdir -p build
RATES=""
# Le script part par l'entrée standard : donné en argument, wsl.exe le ferait interpréter deux fois.
wsl() { MSYS_NO_PATHCONV=1 WSL_UTF8=1 wsl.exe -d "$DISTRO" --cd / bash -s; }

echo "=== compilation pour Linux ==="
(cd engine && CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld cargo build --release --quiet --target $CIBLE) || exit 1
ESSAIS=$(cd engine && CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld cargo test --release --target $CIBLE --no-run 2>&1 | grep -a -o "deps[\\\\/]qk-[0-9a-f]*" | tail -1 | tr '\\' '/')
[ -n "$ESSAIS" ] || { echo "tests non compilés"; exit 1; }
wsl <<EOF || exit 1
mkdir -p ~/qk-linux && cp $ICI/engine/target/$CIBLE/release/qk ~/qk-linux/qk && cp $ICI/engine/target/$CIBLE/release/$ESSAIS ~/qk-linux/qk_tests && chmod +x ~/qk-linux/qk ~/qk-linux/qk_tests && uname -sr
EOF

echo "=== sans modèle ==="
echo "~/qk-linux/qk kernels | tail -1" | wsl | tee build/l1_noyaux.txt
grep -q " 0 different" build/l1_noyaux.txt || RATES="$RATES [noyaux]"
echo "~/qk-linux/qk kernels --kernel avx2 | tail -1" | wsl | tee build/l1_noyaux_avx2.txt
grep -q " 0 different" build/l1_noyaux_avx2.txt || RATES="$RATES [noyaux AVX2]"
echo "cd $ICI/engine && ~/qk-linux/qk_tests --skip a_written_sound --skip the_microphone 2>&1 | grep -a '^test result'" | wsl | tee build/l1_tests.txt
grep -q "^test result: ok" build/l1_tests.txt || RATES="$RATES [tests du socle]"

fiche() { unset NOM FICHIER SOURCE OPTIONS TIRAGE ACCORD ACCORD_ATTENDU LINUX_ACCORD_ATTENDU LINUX_BANC_150; for v in ${!BANC_*}; do unset "$v"; done; . "$1"; }

fiche gates/empreintes/ming.fiche
echo "=== $NOM, sur le disque Linux, en lecture directe ==="
if [ -f "$FICHIER" ]; then
  wsl > build/l1_ming.txt <<EOF
cd ~/qk-linux || exit 1
[ -f ming.gguf ] && [ "\$(stat -c %s ming.gguf)" = "\$(stat -c %s $ICI/$FICHIER)" ] || dd if=$ICI/$FICHIER of=ming.gguf bs=16M oflag=direct status=none
cp $ICI/$ACCORD accord.bin
avant=\$(awk '/^Cached:/ {print int(\$2/1024)}' /proc/meminfo)
./qk --cache 4 agree ming.gguf accord.bin 2> agree.err > agree.txt & p=\$!
pic=0; while kill -0 \$p 2>/dev/null; do m=\$(awk '/^VmHWM:/ {print int(\$2/1024)}' /proc/\$p/status 2>/dev/null); [ -n "\$m" ] && pic=\$m; sleep 0.5; done; wait \$p
apres=\$(awk '/^Cached:/ {print int(\$2/1024)}' /proc/meminfo)
cat agree.txt; grep -a '^note:' agree.err
echo "MESURE cache de fichiers \$avant Mo puis \$apres Mo ; pic du moteur \$pic Mo ; modèle \$((\$(stat -c %s ming.gguf) / 1048576)) Mo"
EOF
  for ligne in "${LINUX_ACCORD_ATTENDU[@]}"; do
    if grep -a -q -F "$ligne" build/l1_ming.txt; then echo "accord : $ligne"; else echo "accord DIFFÉRENT, attendu : $ligne"; RATES="$RATES [ming accord]"; fi
  done
  if grep -a -q "^note:" build/l1_ming.txt; then echo "lecture directe REFUSÉE sur le disque Linux"; RATES="$RATES [ming lecture directe]"; else echo "lecture directe : acceptée, aucun repli"; fi
  grep -a "^MESURE" build/l1_ming.txt | sed 's/^MESURE //'
  read -r AVANT APRES < <(grep -a "^MESURE" build/l1_ming.txt | sed 's/[^0-9 ]//g' | awk '{print $1, $2}')
  [ -n "$APRES" ] && [ $((APRES - AVANT)) -lt 1000 ] || { echo "le cache de fichiers a grossi de plus de 1000 Mo, ou n'a pas été relevé"; RATES="$RATES [ming cache de fichiers]"; }
else
  echo "absent, sauté ($FICHIER)"
fi

fiche gates/empreintes/qwen4_oblitere.fiche
echo "=== $NOM, depuis le disque Windows ==="
if [ -f "$FICHIER" ]; then
  echo "cd $ICI && ~/qk-linux/qk bench $FICHIER gates/empreintes/banc.txt 150 $OPTIONS 2>&1" | wsl > build/l1_qwen4_150.txt
  VUES=$(grep -a -o "fingerprint [0-9a-f]*" build/l1_qwen4_150.txt | cut -d' ' -f2 | tr '\n' ' ' | sed 's/ $//')
  if [ "$VUES" = "$LINUX_BANC_150" ]; then echo "banc à 150 mots : les 4 empreintes attendues sous Linux"; else echo "banc à 150 mots : empreintes DIFFÉRENTES : $VUES"; RATES="$RATES [qwen4 banc 150]"; fi
  if grep -a -q "^note:" build/l1_qwen4_150.txt; then echo "repli sur le cache de fichiers : annoncé par le moteur"; else echo "pas de repli annoncé : le disque Windows vu depuis WSL a accepté l'ouverture en lecture directe"; fi
else
  echo "absent, sauté ($FICHIER)"
fi

echo
if [ -n "$RATES" ]; then echo "porte L1 : ne passe pas —$RATES"; exit 1; fi
echo "porte L1 : passe"
