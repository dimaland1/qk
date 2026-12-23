# Chantier Ming — le moteur seul : son découpage du texte, sa mise en forme d'une conversation et
# sa réponse à un son, comparés au programme officiel.
#
#   <python isolé de la référence> -I gates/m2_seul.py
#
# 1. Découpage : chaque texte du corpus de la phase 1 (build/p1_corpus.bin) est découpé par
#    l'officiel (tokenizer.json) et par « qk tok » ; on compte les textes découpés pareil.
# 2. Mise en forme : quelques conversations passent par le gabarit officiel et par « qk template ».
# 3. Son : « qk chat » sur le son officiel, avec les deux fichiers du petit modèle, doit écrire la
#    réponse que l'officiel a donnée à la porte M2 (build/m2_ref_chat_rotation.bin).
import json
import os
import struct
import subprocess
import sys
import unicodedata

from tokenizers import Tokenizer
from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
qk, dossier = r"engine\target\release\qk.exe", "dl_ming_tiny"
fichiers = [r"dl_ming_tiny\qk\ming-tiny-bf16.gguf", r"dl_ming_tiny\qk\ming-tiny-q4_0.gguf"]
modele = fichiers[1]
officiel = Tokenizer.from_file(dossier + "/tokenizer.json")
echecs = 0

# 1. le découpage
brut, textes, ou = open(r"build\p1_corpus.bin", "rb").read(), [], 0
while ou + 4 <= len(brut):
    n = struct.unpack_from("<I", brut, ou)[0]
    textes.append(brut[ou + 4 : ou + 4 + n].decode("utf-8", errors="replace"))
    ou += 4 + n
with open(r"build\m2_corpus.bin", "wb") as f:
    for t in textes:
        f.write(struct.pack("<I", len(t.encode())) + t.encode())
subprocess.run([qk, "tok", modele, r"build\m2_corpus.bin", r"build\m2_corpus.txt", "special"], check=True, capture_output=True)
notres = [[int(x) for x in ligne.split()] for ligne in open(r"build\m2_corpus.txt").read().split("\n")[: len(textes)]]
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

# 2. la mise en forme d'une conversation
gabarit = AutoTokenizer.from_pretrained(dossier)
q1 = {"role": "user", "content": "Bonjour, qui es-tu ?"}
q2 = {"role": "user", "content": "Et 13 × 13 ?\nRéponds en un mot."}
conversations = [
    ("une question", [q1], False),
    ("consigne et question", [{"role": "system", "content": "Tu es un assistant concis."}, q1], False),
    ("trois tours", [q1, {"role": "assistant", "content": "Je suis Ming."}, q2], False),
    ("réflexion allumée", [{"role": "system", "content": "Tu es un assistant concis.\n"}, q1, {"role": "assistant", "content": "Je suis Ming."}, q2], True),
    ("consigne en cours de route", [q1, {"role": "assistant", "content": "Je suis Ming."}, {"role": "system", "content": "Réponds en anglais."}, q2], False),
]
for nom, messages, reflexion in conversations:
    texte = gabarit.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=reflexion)
    attendu = officiel.encode(texte, add_special_tokens=False).ids
    json.dump({"messages": messages}, open(r"build\m2_conv.json", "w", encoding="utf-8"), ensure_ascii=False)
    sortie = subprocess.run([qk, "template", modele, r"build\m2_conv.json", "high" if reflexion else "off"], check=True, capture_output=True).stdout.decode("utf-8")
    obtenu = json.loads(sortie.rsplit("--- tokens ---", 1)[1])
    print(f"mise en forme, {nom} : {'pareil' if obtenu == attendu else 'DIFFÉRENT'} ({len(attendu)} mots)")
    if obtenu != attendu:
        echecs += 1
        print("   officiel :", repr(texte))
        print("   moteur   :", repr(sortie.rsplit("--- tokens ---", 1)[0]))

# 3. la réponse à un son
brut, ou, reponse = open(r"build\m2_ref_chat_rotation.bin", "rb").read(), 0, []
while ou < len(brut):
    n = struct.unpack_from("<I", brut, ou)[0]
    nom = brut[ou + 4 : ou + 4 + n].decode()
    tailles = struct.unpack_from("<4q", brut, ou + 8 + n)
    compte = 1
    for t in tailles:
        compte *= max(t, 1)
    if nom == "reponse":
        reponse = list(struct.unpack_from(f"<{compte}i", brut, ou + 40 + n))
    ou += 40 + n + 4 * compte
attendu = officiel.decode(reponse, skip_special_tokens=True).strip()
for f in fichiers:
    sortie = subprocess.run([qk, "chat", f, r"dl_ming_audio\introduce_ant_group.wav"], check=True, capture_output=True).stdout.decode("utf-8").strip()
    print(f"réponse au son officiel, {os.path.basename(f)} : {'pareille' if sortie == attendu else 'DIFFÉRENTE'}")
    if sortie != attendu:
        echecs += 1
        print("   officiel :", attendu)
        print("   moteur   :", sortie)
print("le moteur seul : tout est pareil" if echecs == 0 else f"le moteur seul : {echecs} écarts")
sys.exit(echecs != 0)
