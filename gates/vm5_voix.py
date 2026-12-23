# Chantier Ming, la voix — porte V-M5 : le moteur dit un texte tout seul (« qk speak »).
#
#   <python isolé de la référence> -I gates/vm5_voix.py
#
# 1. La consigne : pour chaque texte du corpus de la phase 1, le programme officiel coupe le
#    texte en morceaux et prépare, pour chaque morceau, ce que lit le modèle de langage de la
#    voix (langue : français, voix par défaut). « qk voice-prompt » doit donner les mêmes mots,
#    morceau par morceau. Les textes aux accents écrits à part sont comptés à part (même limite
#    que le découpage, voir V-M2), ceux où l'officiel plante aussi.
# 2. Le son : « qk speak » dit TEXTE (tirage 1) ; le moteur réécoute et doit entendre TEXTE.
#    La vitesse affichée est celle de la chaîne entière, chargement compris.
# 3. La réponse à voix haute : « qk chat --speak » répond à QUESTION et dit sa réponse dans un
#    fichier (sans la jouer) ; le moteur réécoute ce fichier et doit y retrouver au moins neuf
#    dixièmes des lettres de la réponse écrite, dans l'ordre. En lettres et pas en mots : la
#    transcription colle parfois deux mots (« bleuàcause »), ce qui n'est pas une faute de la voix.
#    Le compte en mots est affiché à côté.
import difflib
import os
import re
import struct
import subprocess
import sys
import unicodedata

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import voix_officielle

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEXTE = "La nature du bois est simple : c'est un matériau vivant, fait de fibres de cellulose liées par de la lignine. Il respire, il travaille avec l'humidité, et il garde la mémoire de l'arbre."
QUESTION = "Explique en deux phrases pourquoi le ciel est bleu."
qk, voix, oreille = r"engine\target\release\qk.exe", r"dl_ming_voix\qk\ming-voix-bf16.gguf", r"dl_ming_tiny\qk\ming-tiny-q4_0.gguf"
echecs = 0

# 1. la consigne
modele = voix_officielle.charge("dl_ming_voix")
from talker.tts_prompt import DEFAULT_TTS_PROMPT, append_optional_target_language, build_task_instruction

demande = append_optional_target_language(DEFAULT_TTS_PROMPT, "fr")
description = build_task_instruction("IP", ip=voix_officielle.VOIX)
vus = []
modele.model.get_input_embeddings().register_forward_hook(lambda module, entrees, sortie: vus.append(entrees[0][0].tolist()))
brut, textes, ou = open(r"build\p1_corpus.bin", "rb").read(), [], 0
while ou + 4 <= len(brut):
    n = struct.unpack_from("<I", brut, ou)[0]
    textes.append(brut[ou + 4 : ou + 4 + n].decode("utf-8", errors="replace"))
    ou += 4 + n
textes.append(TEXTE)
with open(r"build\vm5_corpus.bin", "wb") as f:
    for t in textes:
        f.write(struct.pack("<I", len(t.encode())) + t.encode())
subprocess.run([qk, "voice-prompt", voix, r"build\vm5_corpus.bin", r"build\vm5_corpus.txt", "fr"], check=True, capture_output=True)
notres = [[[int(x) for x in morceau.split()] for morceau in ligne.split(";") if morceau] for ligne in open(r"build\vm5_corpus.txt").read().split("\n")[: len(textes)]]
pareils = morceaux = composes = plantes = 0
exemples = []
for t, nous in zip(textes, notres):
    vus.clear()
    try:
        for morceau in modele.text_fragments(re.sub(r"^[A-Za-z]{1,16}\t", "", t)):
            modele.input_embeddings(morceau, demande, description, None, None, None)
    except IndexError:
        plantes += 1  # un saut de ligne suivi d'un point : l'officiel lit le dernier caractère d'une chaîne vide
        continue
    morceaux += len(vus)
    if vus == nous:
        pareils += 1
    elif unicodedata.normalize("NFC", t) != t:
        composes += 1
    elif len(exemples) < 3:
        exemples.append((t[:70], len(vus), len(nous)))
autres = len(textes) - pareils - composes - plantes
print(f"consigne : {pareils} textes sur {len(textes)} préparés pareil ({morceaux} morceaux) ; {composes} aux accents écrits à part ; {plantes} où l'officiel plante ; {autres} autres écarts")
for texte, eux, nous in exemples:
    print(f"   écart : {texte!r} — {eux} morceaux pour l'officiel, {nous} pour le moteur")
echecs += autres

# 2. le son
sortie = subprocess.run([qk, "speak", voix, r"build\vm5_moteur.wav", TEXTE, "--language", "fr", "--seed", "1"], check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()
print("qk speak :", sortie.split("\n")[-1])
consigne = "Please recognize the language of this speech and transcribe it, placing a `\t` between the identified language and the transcribe."
entendu = subprocess.run([qk, "chat", oreille, r"build\vm5_moteur.wav " + consigne], check=True, capture_output=True, text=True, encoding="utf-8").stdout
entendu = next((ligne.split("\t", 1)[1] for ligne in entendu.split("\n") if "\t" in ligne), "")
simple = lambda t: " ".join(re.sub(r"[^\w' ]", " ", t.lower()).split())
pareil = simple(entendu) == simple(TEXTE)
echecs += not pareil
print(f"son : le moteur y entend « {entendu} » — {'le texte, mot pour mot' if pareil else 'PAS le texte'}")

# 3. la réponse à voix haute
fait = subprocess.run([qk, "chat", oreille, QUESTION, "--speak", voix, "--language", "fr", "--sound", r"build\vm5_reponse.wav", "--silent", "--seed", "1", "--max", "200"], check=True, capture_output=True, text=True, encoding="utf-8")
reponse = fait.stdout.strip()
print("qk chat --speak :", next((ligne for ligne in fait.stderr.split("\n") if "answer said" in ligne), "aucun son"))
entendu = subprocess.run([qk, "chat", oreille, r"build\vm5_reponse.wav " + consigne], check=True, capture_output=True, text=True, encoding="utf-8").stdout
entendu = next((ligne.split("\t", 1)[1] for ligne in entendu.split("\n") if "\t" in ligne), "")
mots = lambda t: re.sub(r"[^\w]", " ", t.lower()).split()
lettres = lambda t: "".join(mots(t))
commun = lambda a, b: sum(bloc.size for bloc in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
en_mots, en_lettres = commun(mots(reponse), mots(entendu)), commun(lettres(reponse), lettres(entendu))
print(f"réponse à voix haute : {en_lettres} lettres sur {len(lettres(reponse))} réentendues dans l'ordre ({en_mots} mots entiers sur {len(mots(reponse))})")
print(f"   écrit   : {reponse}\n   entendu : {entendu}")
echecs += en_lettres < 0.9 * len(lettres(reponse))
print("V-M5 :", "passe" if echecs == 0 else f"{echecs} écart(s)")
sys.exit(1 if echecs else 0)
