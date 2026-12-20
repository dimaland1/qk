"""Phase 5 : le repère de fin de prompt rend-il la même réponse qu'une lecture complète ?

Beaucoup de clients renvoient la réponse précédente sans sa réflexion : elle n'a plus la forme
que le moteur a écrite. Le moteur ne peut donc pas prolonger sa mémoire telle quelle : il
revient au repère posé à la fin du prompt précédent et ne relit que la suite. Ce script pose la même deuxième question à un serveur qui a le repère et à un serveur qui
vient de démarrer, et compare les deux réponses caractère par caractère.

Usage : python gates/p5_repere.py <port du serveur avec repère> <port du serveur neuf> [premier tour]
  1er appel avec « premier » : joue le premier tour sur le serveur avec repère et l'enregistre.
  2e appel sans : joue le deuxième tour sur les deux serveurs et compare.
"""
import json, sys
from openai import OpenAI

OUTIL = {"type": "function", "function": {"name": "lire", "description": "Lit un fichier.", "parameters": {"type": "object", "properties": {"chemin": {"type": "string"}}, "required": ["chemin"]}}}
Q1 = [{"role": "system", "content": "Tu es un assistant précis."}, {"role": "user", "content": "Explique en trois phrases pourquoi la mer est salée."}]
FICHIER = "build/p5_repere_tour1.json"

def demande(port, messages, effort="low", mots=150):
    c = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="pas-besoin")
    r = c.chat.completions.create(model="qk", temperature=0, max_tokens=mots, reasoning_effort=effort, tools=[OUTIL], messages=messages)
    m = r.choices[0].message
    return {"content": m.content, "reasoning_content": getattr(m, "reasoning_content", None), "lus": r.usage.prompt_tokens, "ecrits": r.usage.completion_tokens}

if len(sys.argv) > 3:
    a = demande(sys.argv[1], Q1)
    json.dump(a, open(FICHIER, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"premier tour : {a['ecrits']} mots écrits, réflexion de {len(a['reasoning_content'] or '')} caractères")
else:
    a = json.load(open(FICHIER, encoding="utf-8"))
    suite = Q1 + [{"role": "assistant", "content": a["content"]}, {"role": "user", "content": "Résume ta réponse en une seule phrase, puis donne un exemple chiffré."}]
    avec, neuf = demande(sys.argv[1], suite), demande(sys.argv[2], suite)
    pareil = avec == neuf
    print(f"avec repère : {avec['ecrits']} mots écrits ; serveur neuf : {neuf['ecrits']} mots écrits")
    print("réponses identiques" if pareil else f"DIFFÉRENT\n  avec repère : {avec}\n  serveur neuf : {neuf}")
    sys.exit(0 if pareil else 1)
