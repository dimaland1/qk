"""Porte N5, seconde moitié : le client OpenAI officiel (paquet Python `openai`), sans aucune
modification, discute-t-il avec qk quand le modèle est NemoChonk ? Lancer d'abord
`qk serve <NemoChonk.gguf> --port 8089`.

Ce sont les essais de gates/p1_4_client.py (Qwen4), avec des limites de longueur plus larges :
ce modèle réfléchit toujours un peu avant de répondre (son gabarit n'a pas de réglage « sans
réflexion » ; qk envoie alors « low »), et ses appels d'outils s'écrivent [TOOL_CALLS]nom[ARGS]{…}.

Usage : python gates/n5_client.py [port]
"""
import json, sys, time

sys.stdout.reconfigure(encoding="utf-8")
from openai import OpenAI

port = sys.argv[1] if len(sys.argv) > 1 else "8089"
client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="pas-besoin")
ok = True

def verifie(nom, condition, detail=""):
    global ok
    ok &= bool(condition)
    print(("  OK   " if condition else "  RATÉ ") + nom + (f" — {detail}" if detail else ""))

modeles = [m.id for m in client.models.list().data]
verifie("liste des modèles", modeles, ", ".join(modeles))
modele = modeles[0]

# 1. réponse d'un bloc, réflexion au plus bas
t = time.time()
r = client.chat.completions.create(
    model=modele, temperature=0, max_tokens=300, reasoning_effort="none",
    messages=[{"role": "user", "content": "Quelle est la capitale de l'Espagne ? Un seul mot."}],
)
texte = r.choices[0].message.content
verifie("réponse d'un bloc", "Madrid" in texte, f"{texte!r}, {r.usage.completion_tokens} mots en {time.time() - t:.0f} s, fin : {r.choices[0].finish_reason}")

# 2. au fil de l'eau, avec consigne et réflexion
morceaux, reflexion, fin = [], [], None
flux = client.chat.completions.create(
    model=modele, temperature=0, max_tokens=400, reasoning_effort="low", stream=True,
    stream_options={"include_usage": True},
    messages=[{"role": "system", "content": "Tu réponds en une phrase courte."}, {"role": "user", "content": "Combien font 12 fois 12 ?"}],
)
usage = None
for evt in flux:
    usage = evt.usage or usage
    for c in evt.choices:
        fin = c.finish_reason or fin
        if c.delta.content:
            morceaux.append(c.delta.content)
        if getattr(c.delta, "reasoning_content", None):
            reflexion.append(c.delta.reasoning_content)
texte = "".join(morceaux)
verifie("réponse au fil de l'eau", "144" in texte and len(morceaux) > 1, f"{texte!r} en {len(morceaux)} morceaux, fin : {fin}")
verifie("réflexion séparée de la réponse", reflexion and "[THINK]" not in texte, f"{len(reflexion)} morceaux de réflexion")
verifie("décompte des mots", usage and usage.completion_tokens > 0, f"{usage.prompt_tokens} lus, {usage.completion_tokens} écrits" if usage else "absent")

# 3. deuxième tour : le client renvoie toute la discussion
r = client.chat.completions.create(
    model=modele, temperature=0, max_tokens=300, reasoning_effort="none",
    messages=[
        {"role": "user", "content": "Retiens ce nombre : 4821."},
        {"role": "assistant", "content": "C'est noté : 4821."},
        {"role": "user", "content": "Quel nombre t'ai-je demandé de retenir ?"},
    ],
)
verifie("discussion à plusieurs tours", "4821" in r.choices[0].message.content, repr(r.choices[0].message.content))

# 4. limite de longueur respectée
r = client.chat.completions.create(model=modele, max_tokens=5, reasoning_effort="none", messages=[{"role": "user", "content": "Raconte une longue histoire."}])
verifie("limite de mots", r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 5, f"{r.usage.completion_tokens} mots, fin : {r.choices[0].finish_reason}")

# 5. requête invalide → erreur propre
try:
    client.chat.completions.create(model=modele, messages=[])
    verifie("requête invalide refusée", False)
except Exception as e:
    verifie("requête invalide refusée", "400" in str(e), type(e).__name__)

# 6. les outils (phase 5) : le modèle appelle une fonction, d'un bloc puis au fil de l'eau
METEO = {
    "type": "function",
    "function": {
        "name": "meteo",
        "description": "Donne la météo actuelle d'une ville.",
        "parameters": {"type": "object", "properties": {"ville": {"type": "string", "description": "Nom de la ville"}, "jours": {"type": "integer", "description": "Nombre de jours de prévision"}}, "required": ["ville"]},
    },
}
question = [{"role": "user", "content": "Quel temps fait-il à Lyon pour les 2 prochains jours ? Sers-toi de l'outil."}]
r = client.chat.completions.create(model=modele, temperature=0, max_tokens=500, reasoning_effort="low", tools=[METEO], messages=question)
appels = r.choices[0].message.tool_calls or []
args = json.loads(appels[0].function.arguments) if appels else {}
verifie("appel d'outil, d'un bloc", appels and appels[0].function.name == "meteo" and "Lyon" in str(args.get("ville")) and r.choices[0].finish_reason == "tool_calls", f"{appels[0].function.name if appels else None} {args}, fin : {r.choices[0].finish_reason}, texte : {r.choices[0].message.content!r}")
verifie("argument entier rendu comme un nombre", args.get("jours") == 2, repr(args.get("jours")))

nom, texte_args, texte, fin = "", "", [], None
for evt in client.chat.completions.create(model=modele, temperature=0, max_tokens=500, reasoning_effort="none", tools=[METEO], messages=question, stream=True):
    for c in evt.choices:
        fin = c.finish_reason or fin
        texte.append(c.delta.content or "")
        for t in c.delta.tool_calls or []:
            nom += t.function.name or ""
            texte_args += t.function.arguments or ""
verifie("appel d'outil, au fil de l'eau", nom == "meteo" and "Lyon" in texte_args and fin == "tool_calls" and "[TOOL_CALLS]" not in "".join(texte), f"{nom} {texte_args}, fin : {fin}, texte : {''.join(texte)!r}")

# 7. le résultat de l'outil revient : le modèle s'en sert pour répondre
suite = question + [
    {"role": "assistant", "content": None, "tool_calls": [{"id": "appel_1", "type": "function", "function": {"name": "meteo", "arguments": json.dumps({"ville": "Lyon", "jours": 2})}}]},
    {"role": "tool", "tool_call_id": "appel_1", "content": "Aujourd'hui 17 °C et pluie. Demain 21 °C et soleil."},
]
r = client.chat.completions.create(model=modele, temperature=0, max_tokens=400, reasoning_effort="none", tools=[METEO], messages=suite)
reponse = r.choices[0].message.content or ""
verifie("réponse à partir du résultat de l'outil", "21" in reponse and not r.choices[0].message.tool_calls, repr(reponse))

# 8. des outils proposés, mais une question qui n'en demande pas
r = client.chat.completions.create(model=modele, temperature=0, max_tokens=300, reasoning_effort="none", tools=[METEO], messages=[{"role": "user", "content": "Combien font 3 fois 7 ? Réponds par le nombre seul."}])
verifie("pas d'appel quand l'outil ne sert à rien", "21" in (r.choices[0].message.content or "") and not r.choices[0].message.tool_calls and r.choices[0].finish_reason == "stop", repr(r.choices[0].message.content))

# 9. séquence d'arrêt : la réponse finit juste avant
r = client.chat.completions.create(model=modele, temperature=0, max_tokens=300, reasoning_effort="none", stop=["trois", "TROIS"], messages=[{"role": "user", "content": "Compte de un à cinq, en lettres minuscules, séparés par des virgules."}])
texte = r.choices[0].message.content or ""
verifie("séquence d'arrêt", "deux" in texte and "trois" not in texte and r.choices[0].finish_reason == "stop", f"{texte!r}, fin : {r.choices[0].finish_reason}")
morceaux = []
for evt in client.chat.completions.create(model=modele, temperature=0, max_tokens=300, reasoning_effort="none", stop="trois", stream=True, messages=[{"role": "user", "content": "Compte de un à cinq, en lettres minuscules, séparés par des virgules."}]):
    morceaux += [c.delta.content or "" for c in evt.choices]
verifie("séquence d'arrêt au fil de l'eau", "deux" in "".join(morceaux) and "tr" not in "".join(morceaux), repr("".join(morceaux)))

print("N5, API :", "passe" if ok else "ne passe pas")
sys.exit(0 if ok else 1)
