"""Phase 1 — porte P1.1 : compare deux sorties de découpage, texte par texte.

Usage : python -I gates/p1_compare.py <reference> <qk> <corpus.bin.types> [nombre d'écarts à montrer]
"""
import sys

ref = open(sys.argv[1], encoding="ascii").read().split("\n")
got = open(sys.argv[2], encoding="ascii").read().split("\n")
kinds = open(sys.argv[3], encoding="utf-8").read().split()
show = int(sys.argv[4]) if len(sys.argv) > 4 else 0
assert len(ref) == len(got) == len(kinds) + 1, (len(ref), len(got), len(kinds))

total, bad = {}, {}
for i, kind in enumerate(kinds):
    total[kind] = total.get(kind, 0) + 1
    if ref[i] != got[i]:
        bad[kind] = bad.get(kind, 0) + 1
        if show > 0:
            show -= 1
            a, b = ref[i].split(), got[i].split()
            k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            print(f"  texte {i} ({kind}) : écart au mot {k} — llama.cpp {a[k:k + 6]} / qk {b[k:k + 6]}")
for kind in total:
    print(f"  {kind:10} {total[kind] - bad.get(kind, 0):5} / {total[kind]}")
n_bad = sum(bad.values())
print(f"identiques : {len(kinds) - n_bad} / {len(kinds)}")
sys.exit(1 if n_bad else 0)
