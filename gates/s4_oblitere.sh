#!/bin/bash
# Chantier Socle — porte S4 : l'oblitéré devient le Qwen4 de travail.
#
#   ./gates/s4_oblitere.sh
#
#   empreintes : le banc à 150 et à 600 mots, deux passes : les 4 empreintes de chaque longueur
#                doivent être les mêmes aux deux passes ;
#   module MTP : le banc refait avec le module du fichier officiel (--mtp, réglage de la porte
#                P4.2) : les empreintes sont-elles les mêmes, et combien de mots devine-t-il
#                juste ? Le verdict est écrit quel qu'il soit, il ne fait pas échouer la porte ;
#   batterie   : une fiche est écrite avec les empreintes de la première passe (build/s4_fiche),
#                et la batterie passe dessus (troisième prise des empreintes, tirage sous 8 réglages).
# La fiche n'entre dans gates/empreintes qu'à la main, une fois la porte passée.
# Les vitesses imprimées sont données pour mémoire, PC non mis au calme.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
QK=engine/target/release/qk.exe
M=dl_huihui/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
S=dl_mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf
T=gates/empreintes/banc.txt
(cd engine && cargo build --release --quiet) || exit 1
mkdir -p build
RATES=""
empreintes() { grep -a -o "fingerprint [0-9a-f]*" "$1" | cut -d' ' -f2 | tr '\n' ' ' | sed 's/ $//'; }
for n in 150 600; do
  echo "=== banc à $n mots ==="
  for passe in 1 2; do $QK bench "$M" $T $n > build/s4_${n}_$passe.txt 2>&1; done
  A=$(empreintes build/s4_${n}_1.txt); B=$(empreintes build/s4_${n}_2.txt)
  echo "passe 1 : $A"
  if [ "$A" = "$B" ] && [ $(echo $A | wc -w) = 4 ]; then echo "passe 2 : les mêmes"; else echo "passe 2 : DIFFÉRENTES : $B"; RATES="$RATES [banc $n]"; fi
  grep -a "generation" build/s4_${n}_2.txt | cut -c1-120
  eval "E$n=\"$A\""
  if [ -f "$S" ]; then
    $QK bench "$M" $T $n --mtp "$S" --ahead 2 --sure 0.7 > build/s4_${n}_mtp.txt 2>&1
    if [ "$(empreintes build/s4_${n}_mtp.txt)" = "$A" ]; then echo "avec le module MTP : les mêmes empreintes"; else echo "avec le module MTP : empreintes différentes : $(empreintes build/s4_${n}_mtp.txt)"; fi
    grep -a "generation\|MTP module" build/s4_${n}_mtp.txt | cut -c1-140
  else
    echo "module MTP absent ($S) : non essayé"
  fi
done
echo "=== batterie sur la fiche ==="
rm -rf build/s4_fiche && mkdir -p build/s4_fiche
cat > build/s4_fiche/qwen4_oblitere.fiche <<FICHE
# Fiche d'empreintes — Qwen4-35B-A3B oblitéré (huihui-ai, quantifié par Unsloth : experts en
# Q4_K, Q5_K, Q6_K et IQ4_XS mélangés) : le Qwen4 de travail depuis la porte S4.
# Lue par gates/batterie.sh. Empreintes prises par gates/s4_oblitere.sh.
NOM="Qwen4 oblitéré (UD-Q4_K_M)"
FICHIER=$M
SOURCE="Hugging Face, huihui-ai : Qwen4-35B-A3B-UD-Q4_K_M, 2 morceaux (-00001-of-00002 et -00002-of-00002), 35,18 Go"
OPTIONS=""
BANC_150="$E150"
BANC_600="$E600"
TIRAGE=oui
FICHE
./gates/batterie.sh build/s4_fiche 2>&1 | tee build/s4_batterie.txt | grep -a -v "^$"
grep -a -q "^batterie : passe" build/s4_batterie.txt || RATES="$RATES [batterie]"
echo
if [ -z "$RATES" ]; then echo "S4 : passe"; else echo "S4 : ne passe pas —$RATES"; fi
