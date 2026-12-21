"""Branche experimentale, idée 4 : le raisonnement gardé en mémoire (`--keep-reasoning`).

Un agent renvoie à chaque tour toute la discussion, mais sans le raisonnement des réponses
passées. Sans l'option, le moteur doit alors relire sa propre réponse, puisque ce qu'il a en
mémoire (raisonnement compris) n'est plus ce que l'agent lui présente. Avec l'option, il remet
sa réponse telle qu'il l'a écrite : il ne lit que les nouveaux messages.

Ce script joue la même discussion de trois tours (une réponse longue, un appel d'outil, une
suite) sur un serveur sans l'option puis sur un serveur avec, et relève dans le journal du
serveur combien de mots ont été relus à chaque tour et en combien de temps.

Usage : python -I gates/e4_raisonnement.py [options de qk]
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8")
MODELE = "dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
QK = os.path.abspath("engine/target/release/qk.exe")
PORT = 8094
OUTIL = {"type": "function", "function": {"name": "write_file", "description": "Writes a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
TOURS = [
    "Write a Python module `stats.py` with functions mean, median, variance and a small command line that reads numbers from stdin. Save it with the write_file tool.",
    "Now add a function `mode` and save the whole file again with the tool.",
    "Explain in three sentences what you changed.",
]


class Serveur:
    def __init__(self, options):
        args = [QK] + options + ["--saved", "off", "serve", MODELE, "--port", str(PORT)]
        self.p = subprocess.Popen(args, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        self.journal = []
        threading.Thread(target=lambda: [self.journal.append(l.rstrip()) for l in self.p.stderr], daemon=True).start()
        while not any("qk listening" in l for l in self.journal):
            if self.p.poll() is not None:
                sys.exit("le serveur ne démarre pas :\n" + "\n".join(self.journal))
            time.sleep(0.2)

    def demande(self, messages):
        corps = {"messages": messages, "tools": [OUTIL], "max_tokens": 1500, "temperature": 0, "seed": 7}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(corps).encode(), {"Content-Type": "application/json"})
        avant = len(self.journal)
        rep = json.load(urllib.request.urlopen(req, timeout=1800))
        time.sleep(0.3)
        ligne = next(l for l in self.journal[avant:] if "prompt tokens," in l)
        vu = re.search(r"(\d+) prompt tokens, (\d+) read in ([\d.]+) s", ligne)
        return rep["choices"][0]["message"], int(vu.group(1)), int(vu.group(2)), float(vu.group(3))

    def stop(self):
        self.p.kill()
        self.p.wait()


def discussion(options):
    s = Serveur(options)
    messages, releve = [], []
    try:
        for tour in TOURS:
            messages.append({"role": "user", "content": tour})
            # un tour d'agent : la réponse, puis le résultat de chaque outil appelé, jusqu'à une réponse sans appel
            for _ in range(3):
                m, prompt, lus, secondes = s.demande(messages)
                releve.append((prompt, lus, secondes))
                # ce que l'agent garde de la réponse : le texte et les appels, pas le raisonnement
                garde = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("tool_calls"):
                    garde["tool_calls"] = m["tool_calls"]
                messages.append(garde)
                if not m.get("tool_calls"):
                    break
                for appel in m["tool_calls"]:
                    messages.append({"role": "tool", "tool_call_id": appel["id"], "content": "File written."})
    finally:
        s.stop()
    return releve


options = sys.argv[1:]
for nom, plus in (("sans l'option", []), ("avec --keep-reasoning", ["--keep-reasoning"])):
    releve = discussion(options + plus)
    print(f"{nom} :")
    for i, (prompt, lus, secondes) in enumerate(releve):
        print(f"  demande {i + 1} : {prompt:5d} mots dans la discussion, {lus:5d} lus en {secondes:5.1f} s")
    print(f"  total après la première demande : {sum(r[1] for r in releve[1:])} mots relus en {sum(r[2] for r in releve[1:]):.1f} s")
