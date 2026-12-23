# Chantier Ming, la voix — porte V-M1 : le programme officiel de la voix dit une phrase sur cette
# machine. C'est le repère : le son que le moteur devra rendre.
#
#   <python isolé de la référence> -I gates/vm1_reference.py <dossier qui contient talker/> <sortie.wav> "<texte>" [langue] [voix] [bf16]
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import voix_officielle

dossier, sortie, texte = sys.argv[1], sys.argv[2], sys.argv[3]
langue = sys.argv[4] if len(sys.argv) > 4 else "fr"
voix = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else voix_officielle.VOIX
debut = time.time()
modele = voix_officielle.charge(dossier, "bf16" in sys.argv[6:])
print(f"chargé en {time.time() - debut:.1f} s")
import soundfile

debut = time.time()
rendu = modele.synthesize(texte, ip_name=voix, language=langue, seed=1)
onde = rendu["audio"].float().reshape(-1).numpy()
duree = len(onde) / rendu["sr"]
soundfile.write(sortie, onde, rendu["sr"], subtype="PCM_16")
print(f"{duree:.2f} s de son à {rendu['sr']} Hz en {time.time() - debut:.1f} s de calcul ({(time.time() - debut) / max(duree, 1e-9):.1f} s par seconde de son) → {sortie}")
