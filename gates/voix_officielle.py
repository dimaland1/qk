# Chantier Ming, la voix — charge le programme officiel de la voix (dossier talker/) dans le
# Python isolé, sur le processeur. Utilisé par les scripts gates/vm*_reference.py.
#
# Trois bibliothèques que le programme officiel importe sans s'en servir pour une voix nommée
# sont remplacées par des coquilles vides : onnxruntime (clonage de voix), diffusers (encodage
# d'un son d'exemple) et pynini (mise en mots des nombres chinois et anglais).
import importlib.machinery
import struct
import sys
import types

sys.stdout.reconfigure(encoding="utf-8")
VOIX = "灵小柔"  # la voix par défaut de l'exemple officiel


def coquille(nom, **contenu):
    module = types.ModuleType(nom)
    module.__dict__.update(contenu)
    module.__path__ = []
    module.__spec__ = importlib.machinery.ModuleSpec(nom, None)
    sys.modules[nom] = module


class SansMiseEnMots:
    def normalize(self, texte):
        return texte


def charge(dossier, bf16=False):
    """Le programme officiel, en 32 bits (bf16=True : sa précision d'origine, plus lente ici)."""
    coquille("onnxruntime")
    for nom in ("diffusers", "diffusers.models", "diffusers.models.autoencoders"):
        coquille(nom)
    coquille("diffusers.models.autoencoders.autoencoder_oobleck", OobleckDiagonalGaussianDistribution=object)
    sys.path.append(dossier)  # en dernier : rien de ce dossier ne passe devant une bibliothèque
    coquille("talker.talker_tn")
    coquille("talker.talker_tn.talker_tn", TalkerTN=SansMiseEnMots)
    import torch
    from talker import MingTalker

    torch.set_num_threads(6)
    return MingTalker.from_pretrained(dossier + "/talker", dtype=torch.bfloat16 if bf16 else torch.float32, device="cpu")


def bloc(nom, valeurs):
    """Un enregistrement du relevé : nom, genre (1 entiers, 0 flottants), 4 tailles, valeurs de 4 octets."""
    import torch

    entier = not valeurs.is_floating_point()
    valeurs = valeurs.detach().to(torch.int32 if entier else torch.float32).cpu()
    tailles = list(valeurs.shape)[-4:] or [1]
    tailles += [1] * (4 - len(tailles))
    return struct.pack("<I", len(nom.encode())) + nom.encode() + struct.pack("<I", int(entier)) + struct.pack("<4q", *tailles) + valeurs.numpy().tobytes()
