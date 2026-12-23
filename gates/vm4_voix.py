# Chantier Ming, la voix — porte V-M4 : le décodeur de son dans le moteur, et un fichier WAV
# sorti du moteur seul.
#
#   python -I gates/vm4_voix.py
#
# Il faut le relevé du programme officiel sur la phrase TEXTE (gates/vm2_reference.py) :
# build/vm2_ref.bin, et le son qu'il a rendu, build/vm2_officiel.wav. Plus rien d'officiel ne
# tourne ici.
#
# 1. Brique par brique (« qk voice ») : le décodeur de son reçoit les tranches de l'officiel et
#    doit rendre son onde, écart relatif sous 0,001 ; les autres briques aussi, arrêts compris.
# 2. Le moteur seul, avec les bruits de l'officiel : tranches, décodage, coupe du silence,
#    fichier WAV. Même durée que le son officiel, à l'échantillon près.
# 3. À l'oreille de la machine : le moteur réécoute son propre fichier et doit entendre TEXTE.
import os
import re
import struct
import subprocess
import sys
import wave

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEXTE = "La nature du bois est simple : c'est un matériau vivant, fait de fibres de cellulose liées par de la lignine. Il respire, il travaille avec l'humidité, et il garde la mémoire de l'arbre."
# Cette porte compare l'onde à celle de l'officiel : la voix y garde ses poids en 16 bits
# (depuis la quantification, elle les arrondit à 8 bits par défaut).
os.environ["QK_VOICE_BITS"] = "16"
qk, voix, oreille = r"engine\target\release\qk.exe", r"dl_ming_voix\qk\ming-voix-bf16.gguf", r"dl_ming_tiny\qk\ming-tiny-q4_0.gguf"
echecs = 0

# 1. brique par brique, et le fichier du moteur
sortie = subprocess.run([qk, "voice", voix, r"build\vm2_ref.bin", r"build\vm4_moteur.bin", r"build\vm4_moteur.wav"], check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip().split("\n")
bilan = sortie[-1]
noms = ["language model", "diffusion head", "aggregator", "sound decoder"]
briques = [float(re.search(nom + r" ([0-9.]+|NaN)", bilan).group(1)) for nom in noms]
arrets = int(re.search(r"wrong stops (\d+)", bilan).group(1))
print(f"brique par brique : écart du modèle de langage {briques[0]:.6f}, de la tête de diffusion {briques[1]:.6f}, de l'agrégateur {briques[2]:.6f}, du décodeur de son {briques[3]:.6f} ; arrêts faux : {arrets}")
echecs += sum(not e < 1e-3 for e in briques) + arrets
print("vitesse :", sortie[-2].split(": ", 1)[1])
print("le moteur seul :", sortie[-3])


# 2. le fichier du moteur à côté du son officiel
def onde(chemin):
    with wave.open(chemin, "rb") as f:
        assert (f.getnchannels(), f.getsampwidth()) == (1, 2), chemin
        return f.getframerate(), struct.unpack(f"<{f.getnframes()}h", f.readframes(f.getnframes()))


(cadence, nous), (cadence_eux, eux) = onde(r"build\vm4_moteur.wav"), onde(r"build\vm2_officiel.wav")
meme_duree = cadence == cadence_eux and len(nous) == len(eux)
echecs += not meme_duree
pareils = sum(abs(a - b) <= 1 for a, b in zip(nous, eux))
print(f"fichier : {len(nous)} échantillons à {cadence} Hz, l'officiel {len(eux)} à {cadence_eux} Hz — {'même durée' if meme_duree else 'DURÉES DIFFÉRENTES'} ; {100 * pareils / max(len(eux), 1):.1f} % des échantillons identiques à un cran près (un morceau du texte est sensible aux arrondis, voir V-M3)")

# 3. à l'oreille de la machine
consigne = "Please recognize the language of this speech and transcribe it, placing a `\t` between the identified language and the transcribe."
entendu = subprocess.run([qk, "chat", oreille, r"build\vm4_moteur.wav " + consigne], check=True, capture_output=True, text=True, encoding="utf-8").stdout
entendu = next((ligne.split("\t", 1)[1] for ligne in entendu.split("\n") if "\t" in ligne), "")
simple = lambda t: " ".join(re.sub(r"[^\w' ]", " ", t.lower()).split())
pareil = simple(entendu) == simple(TEXTE)
echecs += not pareil
print(f"son : le moteur y entend « {entendu} » — {'le texte, mot pour mot' if pareil else 'PAS le texte'}")
print("V-M4 :", "passe" if echecs == 0 else f"{echecs} écart(s)")
sys.exit(1 if echecs else 0)
