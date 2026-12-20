"""Les 4 questions de la mesure sous plafond : la première de chaque catégorie de
gates/p0_questions.txt (fr, en, code, chat). Usage : python -I gates/p2_questions.py > build/p0_q4.txt"""
import sys

blocks = [b.strip("\n") for b in open("gates/p0_questions.txt", encoding="utf-8").read().split("=====")]
first = {}
for b in blocks:
    first.setdefault(b.split("\n", 1)[0].strip(), b)
sys.stdout.reconfigure(encoding="utf-8", newline="\n")
print("\n=====\n".join(first[k] for k in ("fr", "en", "code", "chat")))
