# Mesure du cache d'experts sur une longue session : voir gates/c1_cache.sh.
#
#   python -I gates/c1_cache.py document <texte> <questions> <sortie>   la session « document »
#   python -I gates/c1_cache.py tableau <dossier> <cache en Go>          le tableau des sessions
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
if sys.argv[1] == "document":
    texte = " ".join(open(sys.argv[2], encoding="utf-8").read()[:9000].split())
    questions = open(sys.argv[3], encoding="utf-8").read()
    with open(sys.argv[4], "w", encoding="utf-8", newline="\n") as f:
        f.write(f"Here is a document. {texte} End of the document. Summarize this document in five sentences.\n{questions}")
    sys.exit(0)

dossier, cache = sys.argv[2], sys.argv[3]
taux = lambda trouves, lus: 100 * trouves / max(trouves + lus, 1)


def tours(chemin):
    """Une session : pour chaque question, la lecture (mots, trouvés, lus sur le SSD) et les
    relevés de l'écriture (mots écrits, trouvés, lus sur le SSD, cumulés depuis son début)."""
    liste = []
    for ligne in open(chemin, encoding="utf-8"):
        quoi, mots, trouves, lus = ligne.split("\t")
        if quoi == "read":
            liste.append({"lecture": (int(mots), int(trouves), int(lus)), "ecriture": []})
        else:
            liste[-1]["ecriture"].append((int(mots), int(trouves), int(lus)))
    return [t for t in liste if t["ecriture"]]


sessions = {}
for nom in ("stable", "change", "document"):
    chemin = os.path.join(dossier, f"{nom}_{cache}.tsv")
    if os.path.exists(chemin):
        sessions[nom] = tours(chemin)

for nom, liste in sessions.items():
    print(f"\n=== session {nom} : {len(liste)} questions ===")
    print("question | mots lus | trouvés à la lecture | mots écrits | trouvés à l'écriture | dont les 25 premiers mots | dont la suite")
    for i, t in enumerate(liste, 1):
        mots_lus, lt, ll = t["lecture"]
        mots, et, el = t["ecriture"][-1]
        d_mots, dt, dl = t["ecriture"][0]
        debut = f"{taux(dt, dl):5.1f} %" if d_mots <= 30 and mots > d_mots else "   —   "
        suite = f"{taux(et - dt, el - dl):5.1f} %" if d_mots <= 30 and mots > d_mots else "   —   "
        print(f"{i:8} | {mots_lus:8} | {taux(lt, ll):18.1f} % | {mots:11} | {taux(et, el):18.1f} % | {debut:>25} | {suite:>13}")
    ecrit = [t["ecriture"][-1] for t in liste]
    lu = [t["lecture"] for t in liste]
    tout = lambda part: taux(sum(x[1] for x in part), sum(x[2] for x in part))
    print(f"écriture, toute la session : {tout(ecrit):.1f} % ; questions 1 à 3 : {tout(ecrit[:3]):.1f} % ; les trois dernières : {tout(ecrit[-3:]):.1f} %")
    print(f"lecture, toute la session : {tout(lu):.1f} % ({sum(x[0] for x in lu)} mots lus)")

if "stable" in sessions and "change" in sessions:
    print("\n=== côte à côte : experts trouvés à l'écriture, question par question ===")
    print("question | sujet stable | sujet qui change | écart")
    for i, (a, b) in enumerate(zip(sessions["stable"], sessions["change"]), 1):
        ta, tb = taux(*a["ecriture"][-1][1:]), taux(*b["ecriture"][-1][1:])
        print(f"{i:8} | {ta:10.1f} % | {tb:14.1f} % | {ta - tb:+5.1f}")
