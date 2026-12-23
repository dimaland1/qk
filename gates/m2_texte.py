# Porte M2 — remet en texte des numéros de mots (la sortie « tokens: » de qk hear).
#   python -I gates/m2_texte.py <dossier du modèle> <numéro> <numéro> ...
import sys

from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8")
print(Tokenizer.from_file(sys.argv[1] + "/tokenizer.json").decode([int(n) for n in sys.argv[2:]], skip_special_tokens=False))
