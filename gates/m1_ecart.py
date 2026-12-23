# Porte M1 — l'écart entre deux relevés (gates/m1_reference.py), brique par brique.
#   python -I gates/m1_ecart.py <relevé A> <relevé B>
import struct
import sys

import numpy as np


def lire(chemin):
    brut, i, sortie = open(chemin, "rb").read(), 0, {}
    while i < len(brut):
        (n,) = struct.unpack_from("<I", brut, i)
        nom = brut[i + 4:i + 4 + n].decode()
        genre, *tailles = struct.unpack_from("<I4q", brut, i + 4 + n)
        i += 4 + n + 36
        total = int(np.prod(tailles))
        sortie[nom] = np.frombuffer(brut, dtype=np.float32 if genre == 0 else np.int32, count=total, offset=i)
        i += 4 * total
    return sortie


a, b = lire(sys.argv[1]), lire(sys.argv[2])
n = len(a["tokens"])
print(f"{n} mots ; mot préféré identique : {(a['top1'] == b['top1']).sum()} ({100 * (a['top1'] == b['top1']).mean():.2f} %)")
pa, pb = np.exp(-a["logp"][:-1].mean()), np.exp(-b["logp"][:-1].mean())
print(f"perplexité : {pa:.4f} et {pb:.4f} (écart {100 * (pa / pb - 1):+.2f} %)")
pire = {}
for nom in a:
    if nom in b and a[nom].dtype == np.float32 and "-" in nom and nom.split("-")[0] in ("attention", "experts", "couche", "norme"):
        e = float(np.linalg.norm(a[nom] - b[nom]) / max(np.linalg.norm(b[nom]), 1e-30))
        pire.setdefault(nom.split("-")[0], []).append((int(nom.split("-")[1]), e))
for brique, liste in pire.items():
    print(brique, " ".join(f"{i}:{e:.3f}" for i, e in liste))
