# Porte M1 — la référence : le programme officiel de Ming lit un texte, sur le processeur.
#
#   python -I gates/m1_reference.py <dossier du modèle> <texte> <sortie.bin> [octets du texte] [attention32] [zero|rotation]
#
# Le chargement du programme officiel est dans gates/ming_officiel.py.
# Sortie : le même format que les autres relevés du projet (nom, type, 4 tailles, valeurs) :
# les mots, le mot préféré, l'avance, le logarithme du vrai mot suivant, et l'état après
# chaque brique de chaque couche (attention, experts, couche).
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I ôte le dossier du script
from ming_officiel import bloc, charge  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

dossier, texte, sortie = sys.argv[1], sys.argv[2], sys.argv[3]
octets = int(sys.argv[4]) if len(sys.argv) > 4 else 1000

torch.manual_seed(0)
decoupe = AutoTokenizer.from_pretrained(dossier)
brut = open(texte, "rb").read()[:octets].decode("utf-8", errors="ignore")
mots = decoupe(brut, return_tensors="pt", add_special_tokens=False)["input_ids"]
print(f"{mots.shape[1]} mots", flush=True)

modele = charge(dossier, sys.argv[5:])

etats = []


def note(nom):
    def crochet(_module, _entree, sortie):
        s = sortie[0] if isinstance(sortie, tuple) else sortie
        etats.append((nom, s.detach().float().reshape(-1, s.shape[-1])))
    return crochet


couches = modele.model.layers[: len(modele.model.layers) - modele.config.text_config.num_nextn_predict_layers]
for i, couche in enumerate(couches):
    couche.attention.register_forward_hook(note(f"attention-{i}"))
    couche.mlp.register_forward_hook(note(f"experts-{i}"))
    couche.register_forward_hook(note(f"couche-{i}"))
modele.model.norm.register_forward_hook(note("norme-0"))

with torch.no_grad():
    entree = modele.model.get_input_embeddings()(mots)
    etats.append(("entree-0", entree.float().reshape(-1, entree.shape[-1])))
    scores = modele(input_ids=mots, use_cache=False).logits[0].float()

logp = torch.log_softmax(scores, dim=-1)
deux = scores.topk(2, dim=-1)
suivant = torch.cat([mots[0, 1:], mots[0, :1]])
vrai = logp.gather(1, suivant[:, None])[:, 0]
vrai[-1] = 0.0


with open(sortie, "wb") as f:
    n = mots.shape[1]
    f.write(bloc("tokens", 1, [n], mots[0].to(torch.int32).numpy().tobytes()))
    f.write(bloc("top1", 1, [n], deux.indices[:, 0].to(torch.int32).numpy().tobytes()))
    f.write(bloc("marge", 0, [n], (deux.values[:, 0] - deux.values[:, 1]).numpy().tobytes()))
    f.write(bloc("logp", 0, [n], vrai.numpy().tobytes()))
    for nom, e in etats if n <= 600 else []:  # au-delà, les états pèseraient des gigaoctets
        f.write(bloc(nom, 0, [e.shape[1], e.shape[0]], e.contiguous().numpy().tobytes()))
print(f"perplexité sur le vrai mot suivant : {torch.exp(-vrai[:-1].mean()).item():.4f}")
print("suite préférée :", repr(decoupe.decode(deux.indices[-8:, 0])))
