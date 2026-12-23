"""ZONOS3-Small — lire les en-têtes sans télécharger les poids.

    python -I gates/z1_entetes.py lire <dossier vide>     # réseau : 2 petits fichiers + 2 en-têtes
    python -I gates/z1_entetes.py dire <dossier>          # hors réseau : ce que disent les en-têtes

« lire » prend, dans zonos3/ de Zyphra/ZONOS3-Small (Hugging Face) : config.json, manifest.json,
et le seul en-tête de lm_dense.safetensors et de lm_experts_nvfp4.safetensors (les 8 premiers
octets donnent sa longueur ; requêtes partielles, aucun poids). Un en-tête de plus de 16 Mo est
refusé. Ces fichiers viennent du réseau : ils sont lus comme des données, rien n'y est exécuté.
"""
import json, os, struct, sys, urllib.request
from collections import defaultdict

BASE = "https://huggingface.co/Zyphra/ZONOS3-Small/resolve/main/zonos3/"
PLAFOND = 16 << 20

def prendre(nom, debut=None, fin=None):
    r = urllib.request.Request(BASE + nom, headers={"User-Agent": "model-downloader"})
    if debut is not None:
        r.add_header("Range", f"bytes={debut}-{fin}")
    with urllib.request.urlopen(r, timeout=60) as rep:
        return rep.read(PLAFOND + 1024)

def lire(dossier):
    os.makedirs(dossier, exist_ok=True)
    assert not os.listdir(dossier), "dossier non vide"
    total = 0
    for nom in ("config.json", "manifest.json"):
        d = prendre(nom)
        assert len(d) < 1 << 20, f"{nom} : {len(d)} octets, trop gros"
        open(f"{dossier}/{nom}", "wb").write(d)
        total += len(d)
        print(f"{nom} : {len(d)} octets")
    for nom in ("lm_dense.safetensors", "lm_experts_nvfp4.safetensors"):
        tete = prendre(nom, 0, 7)
        assert len(tete) == 8, f"{nom} : la requête partielle n'a pas été honorée"
        n = struct.unpack("<Q", tete)[0]
        assert n <= PLAFOND, f"{nom} : en-tête de {n} octets, refusé"
        d = prendre(nom, 8, 8 + n - 1)
        assert len(d) == n, f"{nom} : {len(d)} octets reçus pour {n}"
        json.loads(d)
        open(f"{dossier}/{nom}.entete.json", "wb").write(d)
        total += 8 + n
        print(f"{nom} : en-tête de {n} octets")
    print(f"total reçu : {total} octets")

def dire(dossier):
    sys.stdout.reconfigure(encoding="utf-8")
    for nom in ("config.json", "manifest.json"):
        print(f"=== {nom} ===")
        print(json.dumps(json.load(open(f"{dossier}/{nom}", encoding="utf-8")), indent=1, ensure_ascii=False)[:6000])
    for nom in ("lm_dense.safetensors", "lm_experts_nvfp4.safetensors"):
        t = json.load(open(f"{dossier}/{nom}.entete.json", encoding="utf-8"))
        meta = t.pop("__metadata__", None)
        print(f"=== {nom} : {len(t)} tenseurs ; métadonnées : {json.dumps(meta)[:600]}")
        types, octets = defaultdict(int), defaultdict(int)
        formes = defaultdict(list)
        for k, v in t.items():
            n = 1
            for d in v["shape"]:
                n *= d
            types[v["dtype"]] += n
            octets[v["dtype"]] += v["data_offsets"][1] - v["data_offsets"][0]
            # un gabarit du nom : les numéros remplacés par #
            gabarit = "".join("#" if c.isdigit() else c for c in k)
            while "##" in gabarit:
                gabarit = gabarit.replace("##", "#")
            formes[gabarit].append((k, v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0]))
        for ty in types:
            print(f"  {ty:<6} {types[ty] / 1e9:9.3f} milliards de valeurs, {octets[ty] / 1e9:8.3f} Go")
        print(f"  {len(formes)} gabarits de noms :")
        for g, liste in sorted(formes.items(), key=lambda kv: -sum(x[3] for x in kv[1])):
            _, ty, forme, _ = liste[0]
            autres = {tuple(x[2]) for x in liste}
            print(f"  {sum(x[3] for x in liste) / 1e9:8.3f} Go  ×{len(liste):<5} {ty:<5} {forme}{' …' if len(autres) > 1 else ''}  {g}")

if __name__ == "__main__":
    {"lire": lire, "dire": dire}[sys.argv[1]](sys.argv[2])
