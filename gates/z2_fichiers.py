# ZONOS3-Small (Zyphra) : télécharge les sept fichiers nécessaires à la version 4 bits et les
# vérifie contre le manifeste publié (taille et SHA-256). Reprend un fichier interrompu.
# Ne prend ni les experts en 8 et 16 bits, ni le programme de Zyphra.
# Les fichiers reçus sont des données : rien n'y est exécuté.
# Usage : python -I gates/z2_fichiers.py <dossier des en-têtes> <dossier de destination>
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
BASE = "https://huggingface.co/Zyphra/ZONOS3-Small/resolve/main/zonos3/"
NOMS = [
    "tokenizer.json",
    "wave_encoder.safetensors",
    "refcomp.safetensors",
    "codec_encoder.safetensors",
    "codec_decoder.safetensors",
    "lm_dense.safetensors",
    "lm_experts_nvfp4.safetensors",
]


def recoit(nom, chemin, attendu):
    """Complète `chemin` jusqu'à `attendu` octets, en reprenant là où il s'est arrêté."""
    for essai in range(40):
        fait = os.path.getsize(chemin) if os.path.exists(chemin) else 0
        if fait >= attendu:
            return
        r = urllib.request.Request(BASE + nom, headers={"User-Agent": "model-downloader", "Range": f"bytes={fait}-"})
        try:
            with urllib.request.urlopen(r, timeout=60) as rep, open(chemin, "ab") as f:
                if rep.status != 206 and fait:
                    raise OSError("le serveur ne reprend pas au milieu du fichier")
                debut, vu = time.time(), time.time()
                while True:
                    bloc = rep.read(1 << 22)
                    if not bloc:
                        break
                    f.write(bloc)
                    fait += len(bloc)
                    if time.time() - vu > 120:
                        vu = time.time()
                        print(f"  {nom} : {fait / 1e9:.2f} Go sur {attendu / 1e9:.2f}", flush=True)
        except OSError as e:
            print(f"  {nom} : coupure ({e}), reprise", flush=True)
            time.sleep(min(60, 5 * (essai + 1)))
    raise SystemExit(f"{nom} : abandon après 40 reprises")


def empreinte(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        while bloc := f.read(1 << 24):
            h.update(bloc)
    return h.hexdigest()


def main():
    entetes, dest = sys.argv[1], sys.argv[2]
    manifeste = json.load(open(os.path.join(entetes, "manifest.json"), encoding="utf-8"))
    os.makedirs(dest, exist_ok=True)
    total = sum(manifeste[n]["bytes"] for n in NOMS)
    print(f"{len(NOMS)} fichiers, {total / 1e9:.2f} Go, depuis {BASE}", flush=True)
    faux = []
    for nom in NOMS:
        chemin, attendu = os.path.join(dest, nom), manifeste[nom]["bytes"]
        recoit(nom, chemin, attendu)
        taille = os.path.getsize(chemin)
        bon = taille == attendu and empreinte(chemin) == manifeste[nom]["sha256"]
        print(f"{nom} : {taille} octets, {'conforme au manifeste' if bon else 'NE CORRESPOND PAS au manifeste'}", flush=True)
        if not bon:
            faux.append(nom)
    print("Z2 (fichiers) : " + ("passe" if not faux else "ne passe pas : " + ", ".join(faux)))
    sys.exit(1 if faux else 0)


main()
