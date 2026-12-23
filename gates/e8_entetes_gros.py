"""Étape 8 de la trame Ming — ce que disent les en-têtes du gros modèle, sans le télécharger.

    python -I gates/e8_entetes_gros.py <dossier des en-têtes>

Le dossier contient entete-01.json … entete-25.json (l'en-tête de chaque fichier safetensors
de inclusionAI/Ming-3.0-audio-flash, lu par requêtes partielles) et config.json. Ces fichiers
viennent du réseau : ils sont lus comme des données, rien n'y est exécuté.

Sortie : le nombre de poids par famille (experts, couches denses, oreille, tables), la taille
de la partie fixe selon le nombre de bits, et ce qu'un mot fait lire sur le SSD.
"""
import glob, json, re, sys
from collections import defaultdict

dossier = sys.argv[1]
config = json.load(open(f"{dossier}/config.json", encoding="utf-8"))
texte = config.get("text_config", config)
tenseurs = {}
for chemin in sorted(glob.glob(f"{dossier}/entete-*.json")):
    for nom, t in json.load(open(chemin, encoding="utf-8")).items():
        if nom != "__metadata__":
            n = 1
            for d in t["shape"]:
                n *= d
            tenseurs[nom] = (t["dtype"], t["shape"], n)

def famille(nom):
    if re.search(r"\.experts\.\d+\.", nom): return "experts"
    if "shared_expert" in nom: return "expert partagé"
    if nom.startswith(("model.audio", "audio", "linear_proj_audio")) or ".audio." in nom: return "oreille"
    if "embed_tokens" in nom or "word_embeddings" in nom: return "table des mots (entrée)"
    if nom.startswith("lm_head"): return "table des mots (sortie)"
    if re.search(r"layers\.\d+\.", nom): return "couches (attention, mélangeur, routeur)"
    return "autre"

poids, exemples = defaultdict(int), {}
for nom, (_, forme, n) in tenseurs.items():
    f = famille(nom)
    poids[f] += n
    exemples.setdefault(f, (nom, forme))
total = sum(poids.values())
print(f"{len(tenseurs)} tenseurs, {total / 1e9:.2f} milliards de poids, types : {sorted({t[0] for t in tenseurs.values()})}")
for cle in ("hidden_size", "num_hidden_layers", "num_experts", "num_experts_per_tok", "n_group", "moe_intermediate_size", "intermediate_size", "vocab_size", "num_attention_heads"):
    if cle in texte: print(f"  {cle} = {texte[cle]}")
for f, n in sorted(poids.items(), key=lambda kv: -kv[1]):
    print(f"{n / 1e9:9.3f} milliards  {100 * n / total:5.1f} %  {f:<42} ex. {exemples[f][0]} {exemples[f][1]}")

experts = poids["experts"]
fixe = total - experts
go = lambda n, octets: n * octets / 1e9
print(f"\nPartie fixe (tout sauf les experts) : {fixe / 1e9:.3f} milliards de poids")
for nom, octets in (("16 bits", 2), ("8 bits (Q8_0)", 34 / 32), ("4 bits (Q4_0)", 18 / 32)):
    print(f"  en {nom:<14} : {go(fixe, octets):6.2f} Go")
table = poids["table des mots (entrée)"]
print(f"  dont la table des mots d'entrée, lue ligne par ligne sur le SSD et pas gardée en mémoire : {go(table, 2):.2f} Go en 16 bits")
sans = fixe - table
for nom, octets in (("16 bits", 2), ("8 bits (Q8_0)", 34 / 32), ("4 bits (Q4_0)", 18 / 32)):
    print(f"  sans elle, en {nom:<14} : {go(sans, octets):6.2f} Go")

nb = texte.get("num_experts", 0)
par_mot = texte.get("num_experts_per_tok", 0)
couches = len({re.search(r"layers\.(\d+)\.", n).group(1) for n in tenseurs if re.search(r"\.experts\.\d+\.", n)})
un = experts / max(1, nb * couches)
print(f"\nExperts : {couches} couches × {nb} experts, {un / 1e6:.2f} millions de poids chacun ; {par_mot} choisis par couche et par mot")
print(f"  sur le disque : {go(experts, 2):.1f} Go en 16 bits, {go(experts, 18 / 32):.1f} Go en 4 bits (Q4_0)")
print(f"  un expert en 4 bits : {un * 18 / 32 / 1e6:.2f} Mo ; un mot en appelle {par_mot * couches} : {par_mot * couches * un * 18 / 32 / 1e6:.0f} Mo à avoir en mémoire ou à lire")
print(f"\nFichier entier, experts en 4 bits : {go(experts, 18 / 32) + go(fixe, 2):.1f} Go si la partie fixe reste en 16 bits, {go(experts, 18 / 32) + go(fixe, 34 / 32):.1f} Go si elle passe en 8 bits")
