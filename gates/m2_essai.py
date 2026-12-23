# Chantier Ming — essayer l'écoute sur un son à soi, en passant par le programme officiel pour
# la question (porte M2). Depuis que le moteur répond seul, « qk chat <modèle> » fait la même
# chose sans lui : on y glisse un son, ou on y tape une question.
#
#   python gates/m2_essai.py                          attend tes sons, l'un après l'autre
#   python gates/m2_essai.py <son (wav, mp3, ...)> [asr|chat]      un seul son
#
# asr : le moteur écrit ce qui est dit. chat : il répond à la question parlée.
# Ce que fait la commande pour chaque son :
#   1. un son qui n'est pas un WAV est converti par ffmpeg (le moteur ne lit que le WAV) ;
#   2. le programme officiel prépare la question (le moteur ne découpe pas encore le texte de
#      Ming) et n'écrit qu'un mot de réponse — une trentaine de secondes ;
#   3. le moteur écoute et répond seul ;
#   4. sa réponse est remise en texte.
# Le Python isolé de la référence : variable QK_MING_PYTHON, sinon celui de la porte M1.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
depart = os.getcwd()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
py = os.environ.get("QK_MING_PYTHON") or sys.exit("QK_MING_PYTHON : le Python de l'environnement du programme officiel de Ming")
qk, modele, dossier = r"engine\target\release\qk.exe", r"dl_ming_tiny\qk\ming-tiny-q4_0.gguf", "dl_ming_tiny"
for chemin in (py, qk, modele):
    if not os.path.exists(chemin):
        sys.exit(f"introuvable : {chemin}")
os.makedirs("build", exist_ok=True)


def essai(son, tache):
    son = os.path.join(depart, son.strip().strip('"').strip("'"))
    if not os.path.isfile(son):
        return print(f"introuvable : {son}")
    if not son.lower().endswith(".wav"):
        print("conversion en WAV...", flush=True)
        wav = r"build\m2_essai.wav"
        if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", son, "-ac", "1", "-c:a", "pcm_s16le", wav]).returncode != 0:
            return print("ffmpeg n'a pas pu lire ce son")
        son = wav
    print("préparation de la question (programme officiel, environ 30 s)...", flush=True)
    r = subprocess.run([py, "-I", r"gates\m2_reference.py", dossier, son, r"build\m2_essai.bin", tache, "1", "attention32", "oreille32", "rotation"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return print(r.stderr[-2000:])
    print("le moteur écoute et répond...", flush=True)
    r = subprocess.run([qk, "hear", modele, son, r"build\m2_essai.bin", "600"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return print(r.stdout[-1000:] + r.stderr[-1000:])
    lignes = r.stdout.splitlines()
    mots = next(ligne for ligne in lignes if ligne.startswith("tokens:")).split()[1:]
    texte = subprocess.run([py, "-I", r"gates\m2_texte.py", dossier, *mots], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    texte = texte.replace("<|role_end|>", "")
    print()
    print(texte.replace("\t", " : ", 1) if tache == "asr" else texte)
    print()
    print(next(ligne for ligne in lignes if ligne.startswith("listening")))


if len(sys.argv) > 1:
    essai(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "asr")
else:
    print("Ming dans qk — donne-moi un son (WAV ou MP3).")
    print("Glisse le fichier dans cette fenêtre, ou colle son chemin, puis Entrée. Entrée seule : quitter.")
    while True:
        print()
        son = input("ton son > ").strip()
        if not son:
            break
        if son.startswith("& "):  # PowerShell ajoute « & » devant un fichier glissé
            son = son[2:]
        choix = input("1 = écrire ce qui est dit, 2 = répondre à la question parlée [1] > ").strip()
        essai(son, "chat" if choix == "2" else "asr")
