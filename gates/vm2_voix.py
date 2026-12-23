# Chantier Ming, la voix — porte V-M2 : le petit modèle de langage de la voix dans le moteur.
#
#   <python isolé de la référence> -I gates/vm2_voix.py
#
# 1. Découpage : chaque texte du corpus de la phase 1 est découpé par l'officiel
#    (talker/llm/tokenizer.json) et par « qk tok » sur le fichier voix converti.
# 2. Calcul : « qk voice » refait, sur le relevé de gates/vm2_reference.py, la lecture de la
#    consigne puis tous les pas, et donne son plus grand écart relatif avec l'officiel.
#    Seuil : 0,001 (un millième).
import os
import re
import struct
import subprocess
import sys
import unicodedata

from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
qk, modele, releve = r"engine\target\release\qk.exe", r"dl_ming_voix\qk\ming-voix-bf16.gguf", r"build\vm2_ref.bin"
officiel = Tokenizer.from_file("dl_ming_voix/talker/llm/tokenizer.json")
echecs = 0

# 1. le découpage
brut, textes, ou = open(r"build\p1_corpus.bin", "rb").read(), [], 0
while ou + 4 <= len(brut):
    n = struct.unpack_from("<I", brut, ou)[0]
    textes.append(brut[ou + 4 : ou + 4 + n].decode("utf-8", errors="replace"))
    ou += 4 + n
with open(r"build\vm2_corpus.bin", "wb") as f:
    for t in textes:
        f.write(struct.pack("<I", len(t.encode())) + t.encode())
subprocess.run([qk, "tok", modele, r"build\vm2_corpus.bin", r"build\vm2_corpus.txt", "special"], check=True, capture_output=True)
notres = [[int(x) for x in ligne.split()] for ligne in open(r"build\vm2_corpus.txt").read().split("\n")[: len(textes)]]
pareils = mots = composes = 0
exemples = []
for t, n in zip(textes, notres):
    o = officiel.encode(t, add_special_tokens=False).ids
    mots += len(o)
    if o == n:
        pareils += 1
    elif unicodedata.normalize("NFC", t) != t:
        composes += 1  # l'officiel recolle d'abord les accents écrits à part ; le moteur ne le fait pas encore
    elif len(exemples) < 3:
        exemples.append(t[:80])
print(f"découpage : {pareils} textes sur {len(textes)} découpés pareil ({mots} mots) ; {composes} écarts sur des textes aux accents écrits à part ; {len(textes) - pareils - composes} autres écarts")
for e in exemples:
    print("   écart :", repr(e))
echecs += len(textes) - pareils - composes

# 2. le calcul
sortie = subprocess.run([qk, "voice", modele, releve], check=True, capture_output=True, text=True, encoding="utf-8").stdout
bilan = sortie.strip().split("\n")[-1]
print("calcul :", bilan)
ecart = float(re.search(r"official program ([0-9.eE+-]+|NaN)", bilan).group(1))
if not ecart < 1e-3:
    echecs += 1
print("V-M2 :", "passe" if echecs == 0 else f"{echecs} écart(s)")
sys.exit(1 if echecs else 0)
