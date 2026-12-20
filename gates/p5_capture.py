"""Phase 5, le démarrage : que contient le premier message d'un client, et qu'est-ce qui y change ?

Deux usages.

  python gates/p5_capture.py sers <port> <dossier>
      Un faux serveur OpenAI, sans modèle : il enregistre chaque requête reçue dans <dossier>
      (un fichier JSON par requête) et répond « ok ». Il sert à voir ce qu'un client envoie sans
      attendre que le moteur le lise.

  python gates/p5_capture.py compare <modèle.gguf> <qk.exe> <a.json> <b.json> [...]
      Rend chaque requête avec le gabarit du moteur (`qk template`) et dit, pour chaque paire,
      combien de mots du début sont identiques, et montre l'endroit où les textes se séparent.
"""
import json, os, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.stdout.reconfigure(encoding="utf-8")


def sers(port, dossier):
    os.makedirs(dossier, exist_ok=True)
    compte = [0]
    verrou = threading.Lock()

    class Faux(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            corps = json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_POST(self):
            brut = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            with verrou:
                n = compte[0]
                compte[0] += 1
            with open(os.path.join(dossier, f"requete_{n}.json"), "wb") as f:
                f.write(brut)
            req = json.loads(brut)
            print(f"requête {n} : {len(req.get('messages', []))} messages, {len(req.get('tools') or [])} outils, {len(brut)} octets", flush=True)
            base = {"id": f"faux-{n}", "created": 0, "model": req.get("model", "m")}
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                morceau = lambda delta, fin: "data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n"
                fin = "data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}) + "\n\n"
                self.wfile.write((morceau({"role": "assistant", "content": "ok"}, None) + morceau({}, "stop") + fin + "data: [DONE]\n\n").encode())
            else:
                corps = json.dumps({**base, "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(corps)))
                self.end_headers()
                self.wfile.write(corps)

    print(f"faux serveur sur http://127.0.0.1:{port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Faux).serve_forever()


def rendu(modele, qk, fichier):
    sortie = subprocess.run([os.path.abspath(qk), "template", modele, fichier, "low"], capture_output=True).stdout.decode("utf-8", errors="replace")
    texte, _, mots = sortie.rpartition("--- tokens ---")
    return texte.rstrip("\n"), json.loads(mots)


def compare(modele, qk, fichiers):
    rendus = [(f, *rendu(modele, qk, f)) for f in fichiers]
    for f, texte, mots in rendus:
        req = json.load(open(f, encoding="utf-8"))
        print(f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)} : {len(mots)} mots, {len(req.get('tools') or [])} outils, {len(texte)} caractères")
    ref, t0, m0 = rendus[0]
    for f, t1, m1 in rendus[1:]:
        n = next((i for i, (a, b) in enumerate(zip(m0, m1)) if a != b), min(len(m0), len(m1)))
        c = next((i for i, (a, b) in enumerate(zip(t0, t1)) if a != b), min(len(t0), len(t1)))
        print(f"\n=== {os.path.basename(os.path.dirname(ref))} contre {os.path.basename(os.path.dirname(f))} : {n} premiers mots identiques sur {len(m0)} et {len(m1)} ({100 * n / max(len(m0), 1):.1f} %)")
        if c < min(len(t0), len(t1)):
            print(f"  séparation au caractère {c} :")
            print("  avant  : …" + t0[max(0, c - 160):c].replace("\n", "⏎"))
            print("  l'un   : " + t0[c:c + 120].replace("\n", "⏎"))
            print("  l'autre: " + t1[c:c + 120].replace("\n", "⏎"))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "sers":
        sers(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) >= 6 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(__doc__)
