"""Chantier Socle, porte S2 — la contre-épreuve.

Neuf erreurs sont introduites exprès dans le moteur, une par une ; après chacune les tests sans
modèle sont relancés, puis le fichier est remis tel qu'il était. Une erreur est « attrapée » si
au moins un test échoue. Une suite de tests qui reste verte devant une erreur ne prouve rien.

    python -I gates/s2_contre_epreuve.py        (depuis la racine du dépôt)

Le script modifie des fichiers de engine/src le temps d'un essai : ne rien éditer pendant qu'il tourne.
"""
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")  # les accents, même quand la sortie part dans un fichier

# (ce qui est cassé, fichier, repère après lequel chercher, texte d'origine, texte faux)
ERREURS = [
    ("noyau rapide Q4_K (AVX-512) : deux sous-blocs échangés", "kernels.rs", "unsafe fn q4k_avx512",
     "let picks = [pick(0, 2), pick(1, 3),", "let picks = [pick(0, 2), pick(3, 1),"),
    ("fonction commune aux noyaux simple et rapides Q4_K et Q5_K : un bit de multiplicateur perdu", "kernels.rs", "pub fn q4k_scales",
     "let sc = (lo & 0x3F3F_3F3F)", "let sc = (lo & 0x3F3F_3F1F)"),
    ("noyau simple, mise à jour d'une matrice : la somme devient une différence", "kernels.rs", "impl MatMul for Simple",
     "column.iter_mut().zip(e).for_each(|(w, &e)| *w += v * e);", "column.iter_mut().zip(e).for_each(|(w, &e)| *w -= v * e);"),
    ("arrondi des activations en Q8_0 : 126 au lieu de 127", "calc.rs", "impl Q80",
     "let id = if max != 0.0 { 127.0 / max } else { 0.0 };", "let id = if max != 0.0 { 126.0 / max } else { 0.0 };"),
    ("matrice dense : une ligne rangée une place trop loin dans son paquet", "calc.rs", "pub fn push",
     "* PACK + at / cols % PACK;", "* PACK + (at / cols + 1) % PACK;"),
    ("choix des experts : à égalité, le plus grand numéro d'abord", "calc.rs", "pub fn best",
     ".then(a.cmp(&b)));", ".then(b.cmp(&a)));"),
    ("cache : c'est l'expert utilisé en dernier qui est jeté", "cache.rs", "fn place",
     ".min_by_key(|&s| self.slots[s].used)", ".max_by_key(|&s| self.slots[s].used)"),
    ("lecture d'un expert : un octet trop loin dans son tampon", "weights.rs", "pub fn expert_spans",
     "into.skew[i] = (offset % SECTOR as u64) as usize;", "into.skew[i] = (offset % SECTOR as u64) as usize + 1;"),
    ("lecture d'un expert : c'est son voisin qui est lu", "weights.rs", "pub fn expert_spans",
     "let offset = t.offset + e as u64 * per;", "let offset = t.offset + (e as u64 ^ 1) * per;"),
]
TESTS = ["cargo", "test", "--release", "--", "--skip", "a_written_sound", "--skip", "the_microphone"]

attrapees = 0
for quoi, fichier, repere, juste, faux in ERREURS:
    chemin = "engine/src/" + fichier
    origine = open(chemin, encoding="utf-8", newline="").read()
    ici = origine.index(juste, origine.index(repere))
    try:
        open(chemin, "w", encoding="utf-8", newline="").write(origine[:ici] + faux + origine[ici + len(juste):])
        sortie = subprocess.run(TESTS, cwd="engine", capture_output=True, text=True, encoding="utf-8", errors="replace")
        sortie = sortie.stdout + sortie.stderr
    finally:
        open(chemin, "w", encoding="utf-8", newline="").write(origine)
    rouges = sorted(set(m.split("::")[-1] for m in re.findall(r"^test (\S+) \.\.\. FAILED", sortie, re.M)))
    compile = "could not compile" not in sortie
    attrapees += bool(rouges)
    print(("attrapée        " if rouges else "RATÉE           " if compile else "NE COMPILE PAS  ") + quoi + (" -> " + ", ".join(rouges) if rouges else ""))
print(f"erreurs attrapées : {attrapees} sur {len(ERREURS)}")
