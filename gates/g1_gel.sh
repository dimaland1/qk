#!/bin/bash
# Étape 4 de l'ordre jusqu'au bout — les contrôles du gel de la version 0.8.1.
#
#   ./gates/g1_gel.sh
#
# La batterie de contrôle d'une version figée (porte P3.5), sur les modèles de travail :
#   calcul, tirage : gates/batterie.sh (tests sans modèle, noyaux, empreintes de chaque modèle,
#                    8 réponses identiques sous 8 réglages, accord du petit Ming avec l'officiel) ;
#   vitesse        : 3 essais du protocole sous 8 Gio, écart d'au plus 5 %, mémoire d'au plus 8,0 Go ;
#   justesse       : 8 tâches vérifiables, 3 tirages chacune, au moins 20 réussites sur 24 ;
# vitesse et justesse pour le Qwen4 oblitéré (gates/p3_batterie.sh) puis pour NemoChonk
# (gates/n6_batterie.sh). Mesure de vitesse : PC au calme.
cd "$(dirname "$0")/.." || exit 1
RATES=""
echo "##### batterie"; ./gates/batterie.sh 2>&1 | grep -a -v "^$" | tee build/g1_batterie.txt | tail -4
grep -q "^batterie : passe" build/g1_batterie.txt || RATES="$RATES [batterie]"
echo "##### Qwen4 oblitéré"; QK_SUFFIXE=_oblitere ./gates/p3_batterie.sh vitesse justesse 2>&1 | tee build/g1_oblitere.txt | grep -a "^vitesse\|^justesse\|réussi\|^P3.5\|^===" | cut -c1-260
grep -q "^P3.5 : les contrôles lancés passent" build/g1_oblitere.txt || RATES="$RATES [Qwen4 oblitéré]"
echo "##### NemoChonk"; ./gates/n6_batterie.sh vitesse justesse 2>&1 | tee build/g1_nemo.txt | grep -a "^vitesse\|^justesse\|réussi\|^N6\|^===" | cut -c1-260
grep -q "^N6 : les contrôles lancés passent" build/g1_nemo.txt || RATES="$RATES [NemoChonk]"
if [ -n "$RATES" ]; then echo "gel 0.8.1 : ne passe pas :$RATES"; exit 1; fi
echo "gel 0.8.1 : les contrôles passent"
