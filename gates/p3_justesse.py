"""Porte P3.5, contrôle « réponses justes » : des tâches dont le résultat se vérifie, chacune
lancée avec plusieurs tirages, par l'API locale du moteur.

Le moteur n'ajoute rien au modèle (c'est le contrôle « calcul exact »), mais le modèle peut se
tromper ou inventer. Ce script compte les réussites :
  - quatre fonctions Rust demandées, compilées puis testées ;
  - trois questions sur de vrais fichiers du dépôt, dont la réponse est un nombre du fichier ;
  - une question piège, dont la bonne réponse est « ce n'est pas dans le fichier ».

Usage : python gates/p3_justesse.py [tirages par tâche = 3] [port = 8089]
Le détail de chaque réponse va dans build/p3_justesse.txt.

Pour un autre modèle : QK_MODELE=<fichier.gguf>, QK_OPTIONS="<options de qk>" et QK_SUFFIXE=<suffixe
des fichiers de sortie> dans l'environnement (c'est ce que fait gates/n6_batterie.sh).
"""
import http.client, json, os, re, socket, subprocess, sys, time

TIRAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 3
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8089
SEUIL = 20 / 24
MODELE = os.environ.get("QK_MODELE", "dl_huihui/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
OPTIONS = os.environ.get("QK_OPTIONS", "").split()
SUFFIXE = os.environ.get("QK_SUFFIXE", "")
QK = os.path.abspath("engine/target/release/qk.exe")
DOSSIER = "build/justesse"

CONSIGNE_CODE = (" Réponds avec un seul bloc de code Rust qui contient uniquement cette fonction "
                 "(pas de fn main, pas de tests), sans bibliothèque externe.")
CODE = [
    ("compte_mots",
     "Écris en Rust la fonction `fn compte_mots(texte: &str) -> usize` qui rend le nombre de mots du texte. "
     "Un mot est une suite de caractères sans espace, tabulation ni retour à la ligne.",
     ['assert_eq!(compte_mots(""), 0);', 'assert_eq!(compte_mots("   "), 0);', 'assert_eq!(compte_mots("un"), 1);',
      'assert_eq!(compte_mots("  deux  mots\\t\\n"), 2);', 'assert_eq!(compte_mots("a b\\nc\\td e"), 5);']),
    ("est_palindrome",
     "Écris en Rust la fonction `fn est_palindrome(s: &str) -> bool` qui dit si le texte se lit pareil dans les deux sens, "
     "sans tenir compte des majuscules ni de tout ce qui n'est pas une lettre ou un chiffre.",
     ['assert!(est_palindrome(""));', 'assert!(est_palindrome("A man, a plan, a canal: Panama"));',
      'assert!(est_palindrome("No lemon, no melon"));', 'assert!(est_palindrome("12321"));',
      'assert!(!est_palindrome("Rust"));', 'assert!(!est_palindrome("ab"));']),
    ("pgcd",
     "Écris en Rust la fonction `fn pgcd(a: u64, b: u64) -> u64` qui rend le plus grand commun diviseur de a et b. "
     "Par convention pgcd(0, n) = pgcd(n, 0) = n.",
     ['assert_eq!(pgcd(12, 18), 6);', 'assert_eq!(pgcd(17, 5), 1);', 'assert_eq!(pgcd(0, 5), 5);', 'assert_eq!(pgcd(5, 0), 5);',
      'assert_eq!(pgcd(0, 0), 0);', 'assert_eq!(pgcd(1 << 40, 1 << 20), 1 << 20);']),
    ("fusionne",
     "Écris en Rust la fonction `fn fusionne(a: &[i32], b: &[i32]) -> Vec<i32>` qui reçoit deux tranches déjà triées par ordre "
     "croissant et rend une seule liste triée contenant tous leurs éléments.",
     ['assert_eq!(fusionne(&[], &[]), Vec::<i32>::new());', 'assert_eq!(fusionne(&[1, 3, 5], &[2, 4, 6]), vec![1, 2, 3, 4, 5, 6]);',
      'assert_eq!(fusionne(&[1, 1, 2], &[1]), vec![1, 1, 1, 2]);', 'assert_eq!(fusionne(&[], &[-3, 0]), vec![-3, 0]);',
      'assert_eq!(fusionne(&[7], &[-1, 8, 9]), vec![-1, 7, 8, 9]);']),
]
# (nom, fichier, première ligne, dernière ligne, question, réponse attendue)
LECTURE = [
    ("secteur", "engine/src/weights.rs", 1, 100, "Quelle est la taille d'un secteur du SSD, en octets ? Réponds par le nombre seul.", "4096"),
    ("lectures de front", "engine/src/weights.rs", 1, 100, "Combien de lectures sont menées de front (constante LANES) ? Réponds par le nombre seul.", "16"),
    ("tours d'attente", "engine/src/threads.rs", 90, 170,
     "Quelle valeur de `spins` reçoivent les fils qui lisent le disque, ceux créés avec `crate::weights::LANES` ? Réponds par le nombre seul.", "500"),
    ("piège", "engine/src/weights.rs", 1, 100,
     "Quelle est la valeur de la constante MAX_RETRIES dans ce fichier ? Si cette constante n'existe pas dans le fichier, réponds exactement : ABSENT", "ABSENT"),
]
INTERDITS = ["std::fs", "std::process", "std::net", "std::env", "unsafe", "include!", "include_str!", "include_bytes!", "extern ", "#!["]


def demande(question, graine, max_mots):
    corps = json.dumps({"model": "qk", "seed": graine, "max_tokens": max_mots, "reasoning_effort": "low",
                        "messages": [{"role": "user", "content": question}]})
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
    c.request("POST", "/v1/chat/completions", body=corps.encode(), headers={"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    c.close()
    choix = r["choices"][0]
    return choix["message"].get("content") or "", choix.get("finish_reason"), r.get("usage", {})


def verifie_code(nom, reponse, tests, graine):
    blocs = re.findall(r"```(?:rust|rs)?\s*\n(.*?)```", reponse, re.S)
    if not blocs:
        return False, "pas de bloc de code"
    code = blocs[0]
    for mot in INTERDITS:
        if mot in code:
            return False, f"code refusé sans l'exécuter (contient « {mot.strip()} »)"
    source = os.path.join(DOSSIER, f"{nom}_{graine}.rs")
    exe = os.path.join(DOSSIER, f"{nom}_{graine}.exe")
    with open(source, "w", encoding="utf-8", newline="\n") as f:
        f.write("#![allow(warnings)]\n" + code + "\n#[cfg(test)]\nmod verif {\n    use super::*;\n    #[test]\n    fn verif() {\n        "
                + "\n        ".join(tests) + "\n    }\n}\n")
    c = subprocess.run(["rustc", "--edition", "2021", "--test", "-o", exe, source], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if c.returncode != 0:
        return False, "ne compile pas : " + (c.stderr.strip().splitlines() or ["?"])[0][:120]
    try:
        t = subprocess.run([exe, "--exact", "verif::verif"], capture_output=True, text=True, timeout=20, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return False, "ne finit pas"
    if t.returncode != 0:
        faute = [l for l in (t.stdout + t.stderr).splitlines() if "assert" in l or "panicked" in l]
        return False, "test raté : " + (faute[0][:120] if faute else "?")
    return True, "compile, tests passés"


def verifie_lecture(reponse, attendu):
    if attendu == "ABSENT":
        return ("ABSENT" in reponse.upper() and not re.search(r"\d", reponse)), reponse.strip()[:80]
    propre = re.sub(r"(?<=\d)[_\u00a0\u202f ](?=\d{3}\b)", "", reponse)
    nombres = re.findall(r"\d+", propre)
    return (bool(nombres) and nombres[0] == attendu), reponse.strip()[:80]


def main():
    os.makedirs(DOSSIER, exist_ok=True)
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"le port {PORT} est déjà pris : arrêter ce qui l'occupe ou choisir un autre port")
    journal = open(f"build/p3_justesse_serveur{SUFFIXE}.txt", "w", encoding="utf-8")
    serveur = subprocess.Popen([QK, *OPTIONS, "serve", MODELE, "--port", str(PORT)], stdout=journal, stderr=journal)
    detail = open(f"build/p3_justesse{SUFFIXE}.txt", "w", encoding="utf-8")
    try:
        for _ in range(240):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", PORT)) == 0:
                    break
            if serveur.poll() is not None:
                sys.exit("le moteur s'est arrêté au lancement : voir build/p3_justesse_serveur.txt")
            time.sleep(0.5)
        taches = [(nom, q + CONSIGNE_CODE, 900, ("code", tests)) for nom, q, tests in CODE]
        for nom, fichier, debut, fin, q, attendu in LECTURE:
            lignes = open(fichier, encoding="utf-8").read().splitlines()[debut - 1:fin]
            texte = f"Voici un extrait du fichier `{fichier}` d'un projet Rust.\n\n```rust\n" + "\n".join(lignes) + "\n```\n\n" + q
            taches.append((nom, texte, 500, ("lecture", attendu)))
        reussites, total, debut_tout = 0, 0, time.time()
        for nom, question, max_mots, (genre, quoi) in taches:
            bons, notes = 0, []
            for graine in range(1, TIRAGES + 1):
                t = time.time()
                reponse, fin, usage = demande(question, graine, max_mots)
                if genre == "code":
                    ok, note = verifie_code(nom, reponse, quoi, graine)
                else:
                    ok, note = verifie_lecture(reponse, quoi)
                if fin == "length":
                    note += " (réponse coupée par la limite de mots)"
                bons += ok
                notes.append(("juste" if ok else "FAUX") + " : " + note)
                detail.write(f"=== {nom}, tirage {graine} : {'juste' if ok else 'FAUX'} — {note}\n"
                             f"    {usage.get('prompt_tokens', '?')} mots lus, {usage.get('completion_tokens', '?')} écrits, {time.time() - t:.0f} s\n{reponse}\n\n")
                detail.flush()
            reussites += bons
            total += TIRAGES
            print(f"  {nom:18} {bons} sur {TIRAGES}   " + " | ".join(notes), flush=True)
        verdict = "passe" if reussites / total >= SEUIL else "ne passe pas"
        print(f"réponses justes : {reussites} sur {total} (seuil {round(SEUIL * total)}) : {verdict}   [{time.time() - debut_tout:.0f} s]")
        sys.exit(0 if verdict == "passe" else 1)
    finally:
        serveur.terminate()
        detail.close()
        journal.close()


main()
