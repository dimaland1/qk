# Chantier Ming, la voix — porte V-M3 : la tête de diffusion, l'agrégateur et la tête d'arrêt
# dans le moteur.
#
#   <python isolé de la référence> -I gates/vm3_voix.py
#
# Il faut d'abord les deux relevés du programme officiel sur la phrase TEXTE (gates/vm2_reference.py) :
#   build/vm2_ref.bin            le relevé normal
#   build/vm3_ref_secousse.bin   le même, l'officiel bousculé d'un millionième (dernier argument 1e-6)
#
# 1. Brique par brique (« qk voice »), chacune sur ce que l'officiel a donné à la sienne :
#    plus grand écart relatif sous 0,001, et l'arrêt au même pas.
# 2. Tout enchaîné, avec les bruits de l'officiel : le moteur fabrique seul toutes les tranches.
#    Un écart d'arrondi sur une tranche nourrit la suivante et peut grossir. La règle : sur
#    chaque morceau de texte, le moteur reste à moins de 0,001 de l'officiel, ou bien l'officiel
#    bousculé d'un millionième quitte lui aussi ce millième sur ce morceau.
# 3. À l'oreille de la machine : les tranches du moteur passent par le décodeur de son officiel
#    (le moteur n'a pas encore le sien), et le moteur réécoute le son : il doit entendre TEXTE.
import math
import os
import re
import struct
import subprocess
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import voix_officielle

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Cette porte compare nombre à nombre : la voix y tourne avec ses sommes en double précision.
# (Depuis l'étape vitesse, la voix additionne par défaut en simple précision : deux fois moins
# de calcul, des nombres à quelques millionièmes près.)
os.environ["QK_VOICE_EXACT"] = "1"
TEXTE = "La nature du bois est simple : c'est un matériau vivant, fait de fibres de cellulose liées par de la lignine. Il respire, il travaille avec l'humidité, et il garde la mémoire de l'arbre."
qk, voix, oreille = r"engine\target\release\qk.exe", r"dl_ming_voix\qk\ming-voix-bf16.gguf", r"dl_ming_tiny\qk\ming-tiny-q4_0.gguf"
echecs = 0


def tranches(chemin):
    """Les tranches de son d'un relevé : par morceau de texte, une liste de 64 nombres par tranche."""
    brut, ou, rendu = open(chemin, "rb").read(), 0, {}
    while ou < len(brut):
        n = struct.unpack_from("<I", brut, ou)[0]
        nom = brut[ou + 4 : ou + 4 + n].decode()
        tailles = struct.unpack_from("<4q", brut, ou + 8 + n)
        ou += n + 40
        combien = tailles[0] * tailles[1] * tailles[2] * tailles[3]
        if nom.endswith(".latents"):
            valeurs = struct.unpack_from(f"<{combien}f", brut, ou)
            rendu[int(nom[1 : nom.index(".")])] = [valeurs[i : i + 64] for i in range(0, combien, 64)]
        ou += 4 * combien
    return [rendu[k] for k in sorted(rendu)]


def ecart(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / max(sum(y * y for y in b), 1e-30))


def pire(nous, eux):
    ecarts = [ecart(a, b) for a, b in zip(nous, eux)]
    return max(ecarts), next((i for i, e in enumerate(ecarts) if e > 1e-3), None), len(nous) == len(eux)


# 1. brique par brique
sortie = subprocess.run([qk, "voice", voix, r"build\vm2_ref.bin", r"build\vm3_moteur.bin"], check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip().split("\n")
print("vitesse :", sortie[-2].split(": ", 1)[1])
bilan = sortie[-1]
briques = [float(x) for x in re.search(r"language model ([0-9.]+), diffusion head ([0-9.]+), aggregator ([0-9.]+)", bilan).groups()]
arrets = int(re.search(r"wrong stops (\d+)", bilan).group(1))
print(f"brique par brique : écart du modèle de langage {briques[0]:.6f}, de la tête de diffusion {briques[1]:.6f}, de l'agrégateur {briques[2]:.6f} ; arrêts faux : {arrets}")
echecs += sum(not e < 1e-3 for e in briques) + arrets

# 2. tout enchaîné
officiel, bouscule, moteur = tranches(r"build\vm2_ref.bin"), tranches(r"build\vm3_ref_secousse.bin"), tranches(r"build\vm3_moteur.bin")
for k, eux in enumerate(officiel):
    (m, m_ou, m_long), (b, b_ou, _) = pire(moteur[k], eux), pire(bouscule[k], eux)
    bon = m_long and (m < 1e-3 or b > 1e-3)
    echecs += not bon
    print(f"enchaîné, morceau {k} ({len(eux)} tranches) : moteur à {m:.6f} de l'officiel" + (f" (quitte le millième à la tranche {m_ou})" if m_ou is not None else "") + f" ; l'officiel bousculé d'un millionième à {b:.6f}" + (f" (tranche {b_ou})" if b_ou is not None else "") + ("" if bon else "  ← ÉCART"))

# 3. à l'oreille de la machine
modele = voix_officielle.charge("dl_ming_voix")
import soundfile
import torch

sons = []
with torch.inference_mode():
    for morceau in moteur:
        onde, _, _ = modele.audio_vae.decode(torch.tensor(morceau, dtype=torch.float32).unsqueeze(0), use_cache=False, last_chunk=True)
        sons.append(modele.silence_holder(onde.detach().float().cpu(), modele.audio_vae.config.sample_rate)[0])
onde = torch.cat(sons, dim=-1).reshape(-1).numpy()
soundfile.write(r"build\vm3_moteur.wav", onde, modele.audio_vae.config.sample_rate, subtype="PCM_16")
consigne = "Please recognize the language of this speech and transcribe it, placing a `\t` between the identified language and the transcribe."
entendu = subprocess.run([qk, "chat", oreille, r"build\vm3_moteur.wav " + consigne], check=True, capture_output=True, text=True, encoding="utf-8").stdout
entendu = next((ligne.split("\t", 1)[1] for ligne in entendu.split("\n") if "\t" in ligne), "")
simple = lambda t: " ".join(re.sub(r"[^\w' ]", " ", t.lower()).split())
pareil = simple(entendu) == simple(TEXTE)
echecs += not pareil
print(f"son : {len(onde) / modele.audio_vae.config.sample_rate:.2f} s → build\\vm3_moteur.wav ; le moteur y entend : « {entendu} » — {'le texte, mot pour mot' if pareil else 'PAS le texte'}")
print("V-M3 :", "passe" if echecs == 0 else f"{echecs} écart(s)")
sys.exit(1 if echecs else 0)
