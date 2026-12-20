"""Phase 5, porte P5.6 : une lecture reprise du disque rend-elle la même réponse qu'une lecture complète ?

Le serveur garde sur le disque la lecture d'un long début de discussion, avec des points de
reprise ; une discussion qui commence par les mêmes mots repart du point le plus loin possible.
Ce script joue les mêmes demandes sur des serveurs qui reprennent leurs lectures et sur un
serveur qui lit tout (`--saved off`), et compare à chaque fois deux choses : l'empreinte de
la mémoire à la fin de la lecture (le serveur l'écrit dans son journal) et la réponse,
caractère par caractère.

  1. un serveur neuf lit tout et garde sa lecture ;
  2. un deuxième serveur reçoit la même demande : rien à lire ;
     puis une autre question sur le même document : seule la question est à lire ;
  3. le document change au tiers (comme le dossier de travail dans le texte d'un agent) :
     la lecture repart du dernier point d'avant, et garde un point à l'endroit du changement ;
  4. il change encore au même endroit : la lecture repart exactement de là.

Usage : python -I gates/p5_garde.py [--mtp <module.gguf>]
"""
import json, os, re, shutil, subprocess, sys, threading, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8")
MODELE = "dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
QK = os.path.abspath("engine/target/release/qk.exe")
DOSSIER = os.path.abspath("build/p5_garde_lectures")
PORT = 8093
MTP = sys.argv[sys.argv.index("--mtp") + 1] if "--mtp" in sys.argv else None
TEXTE = open("build/p1_texte_long.txt", encoding="utf-8").read()
OUTIL = {"type": "function", "function": {"name": "lire", "description": "Lit un fichier.", "parameters": {"type": "object", "properties": {"chemin": {"type": "string"}}, "required": ["chemin"]}}}


def demande(texte, question):
    return [{"role": "system", "content": "Tu es un assistant précis. Voici un document.\n\n" + texte}, {"role": "user", "content": question}]


def change(mot):
    at = TEXTE.index(" ", len(TEXTE) * 35 // 100)
    return TEXTE[:at] + f" [dossier de travail : {mot}]" + TEXTE[at:]


DEMANDES = {
    "A": demande(TEXTE, "Résume ce document en deux phrases."),
    "B": demande(TEXTE, "Cite trois mots importants de ce document."),
    "C": demande(change("alpha"), "Résume ce document en deux phrases."),
    "D": demande(change("beta"), "Résume ce document en deux phrases."),
}


class Serveur:
    def __init__(self, lectures):
        args = [QK] + (["--mtp", MTP] if MTP else []) + ["--saved", lectures, "serve", MODELE, "--port", str(PORT)]
        self.p = subprocess.Popen(args, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        self.journal = []
        threading.Thread(target=lambda: [self.journal.append(l.rstrip()) for l in self.p.stderr], daemon=True).start()
        while not any("qk listening" in l for l in self.journal):
            if self.p.poll() is not None:
                sys.exit("le serveur ne démarre pas :\n" + "\n".join(self.journal))
            time.sleep(0.2)

    def joue(self, nom):
        """Rend ce que le journal dit de la lecture, et la réponse."""
        avant = len(self.journal)
        corps = json.dumps({"model": "qk", "temperature": 0, "max_tokens": 40, "reasoning_effort": "low", "tools": [OUTIL], "messages": DEMANDES[nom]}).encode()
        debut = time.time()
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", corps, {"Content-Type": "application/json"}), timeout=1800) as r:
            m = json.load(r)["choices"][0]["message"]
        time.sleep(0.3)
        lignes = self.journal[avant:]
        bilan = next(re.search(r"(\d+) prompt tokens, (\d+) read in ([\d.]+) s \(fingerprint (\w+)\)", l) for l in lignes if "fingerprint" in l)
        return {
            "prompt": int(bilan[1]),
            "lus": int(bilan[2]),
            "empreinte": bilan[4],
            "reponse": (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""),
            "repris": next((int(re.search(r": (\d+) tokens already read", l)[1]) for l in lignes if "resumed from disk" in l), 0),
            "garde": next((l.split(": ", 1)[1] for l in lignes if "read saved to disk" in l), ""),
            "duree": time.time() - debut,
        }

    def stop(self):
        self.p.terminate()
        self.p.wait()


def montre(titre, r):
    print(f"  {titre} : {r['prompt']} mots de prompt, {r['repris']} repris du disque, {r['lus']} lus, {r['duree']:.0f} s" + (f" ; gardé : {r['garde']}" if r["garde"] else ""), flush=True)


shutil.rmtree(DOSSIER, ignore_errors=True)
ok = True


def verifie(quoi, vrai):
    global ok
    ok &= bool(vrai)
    print(f"    {'oui' if vrai else 'NON'} : {quoi}", flush=True)


print("1. serveur neuf, rien de gardé : il lit tout et garde sa lecture", flush=True)
s = Serveur(DOSSIER)
a1 = s.joue("A")
s.stop()
montre("demande A", a1)
verifie("tout est lu et la lecture est gardée", a1["lus"] == a1["prompt"] and a1["garde"])

print("2. deuxième serveur, avec la lecture gardée", flush=True)
s = Serveur(DOSSIER)
a2 = s.joue("A")
montre("demande A", a2)
verifie("rien à lire", a2["lus"] == 0 and a2["repris"] == a2["prompt"])
verifie("même empreinte et même réponse que la lecture complète", (a2["empreinte"], a2["reponse"]) == (a1["empreinte"], a1["reponse"]))
b2 = s.joue("B")
s.stop()
montre("demande B", b2)
verifie("seule la question est lue", 0 < b2["lus"] < 60)

print("   serveur sans lecture gardée : il lit tout, pour comparer", flush=True)
s = Serveur("off")
b0, c0, d0 = s.joue("B"), s.joue("C"), s.joue("D")
s.stop()
for nom, r in (("B", b0), ("C", c0), ("D", d0)):
    montre(f"demande {nom}", r)
verifie("il a tout lu, trois fois", all(r["lus"] == r["prompt"] and r["repris"] == 0 for r in (b0, c0, d0)))
verifie("demande B : même empreinte et même réponse que la lecture complète", (b2["empreinte"], b2["reponse"]) == (b0["empreinte"], b0["reponse"]))

print("3. le document change au tiers", flush=True)
s = Serveur(DOSSIER)
c3 = s.joue("C")
s.stop()
montre("demande C", c3)
verifie("la lecture repart d'un point d'avant le changement", 0 < c3["repris"] < c3["prompt"] * 35 // 100 and c3["lus"] == c3["prompt"] - c3["repris"])
verifie("même empreinte et même réponse que la lecture complète", (c3["empreinte"], c3["reponse"]) == (c0["empreinte"], c0["reponse"]))

print("4. il change encore, au même endroit", flush=True)
s = Serveur(DOSSIER)
d4 = s.joue("D")
s.stop()
montre("demande D", d4)
verifie("la lecture repart plus loin : de l'endroit du changement", d4["repris"] > c3["repris"])
verifie("même empreinte et même réponse que la lecture complète", (d4["empreinte"], d4["reponse"]) == (d0["empreinte"], d0["reponse"]))

print(f"fichiers gardés : {', '.join(f'{f} ({os.path.getsize(os.path.join(DOSSIER, f)) / 1e6:.0f} Mo)' for f in sorted(os.listdir(DOSSIER)))}")
print("P5.6 : " + ("passe, les lectures reprises du disque rendent la même mémoire et la même réponse" if ok else "NE PASSE PAS"))
sys.exit(0 if ok else 1)
