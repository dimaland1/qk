"""Compare deux relevés de p1_dump du même texte : mêmes mots préférés ? mêmes valeurs ?

Usage : python -I gates/p1_bruit.py <relevé A> <relevé B> [nom A] [nom B]
Un relevé fait par petits paquets contient plusieurs morceaux du même nom : on les recolle.
"""
import struct
import sys


def lire(path):
    d = open(path, "rb").read()
    at, out = 0, {}
    while at < len(d):
        (n,) = struct.unpack_from("<I", d, at)
        at += 4
        name = d[at:at + n].decode()
        at += n
        (kind,) = struct.unpack_from("<I", d, at)
        at += 4
        ne = struct.unpack_from("<4q", d, at)
        at += 32
        count = ne[0] * ne[1] * ne[2] * ne[3]
        vals = struct.unpack_from("<%d%s" % (count, "i" if kind else "f"), d, at)
        at += count * 4
        out.setdefault(name, []).extend(vals)
    return out


a, b = lire(sys.argv[1]), lire(sys.argv[2])
na = sys.argv[3] if len(sys.argv) > 3 else "A"
nb = sys.argv[4] if len(sys.argv) > 4 else "B"
assert a["tokens"] == b["tokens"], "les deux relevés ne lisent pas le même texte"
n = len(a["top1"])
assert n == len(b["top1"]), (n, len(b["top1"]))
diff = [i for i in range(n) if a["top1"][i] != b["top1"][i]]
print(f"{n} positions ; mot préféré identique : {n - len(diff)} ({100 * (n - len(diff)) / n:.2f} %), différent : {len(diff)}")
if diff:
    gaps = sorted(a["marge"][i] for i in diff)
    print(f"  avance du premier mot sur le deuxième, aux positions différentes ({na}) : de {gaps[0]:.4f} à {gaps[-1]:.4f}")
    allg = sorted(a["marge"])
    print(f"  pour comparaison, avance médiane sur tout le texte : {allg[n // 2]:.3f}")
if "logp" in a and "logp" in b:
    import math
    pa, pb = (math.exp(-sum(x["logp"][: n - 1]) / (n - 1)) for x in (a, b))
    print(f"  perplexité sur le vrai mot suivant : {na} {pa:.4f}, {nb} {pb:.4f} (écart {100 * (pb / pa - 1):+.2f} %)")
    gaps = sorted(((b["logp"][i] - a["logp"][i], i) for i in range(n - 1)), key=lambda g: -abs(g[0]))
    tot = sum(g for g, _ in gaps)
    print(f"  écart moyen du logarithme : {tot / (n - 1):+.4f} ; les cinq plus gros écarts : " + ", ".join(f"{g:+.2f} (position {i})" for g, i in gaps[:5]))
    absg = sorted(abs(g) for g, _ in gaps)
    print(f"  écart absolu médian : {absg[len(absg) // 2]:.4f} ; 90 % des positions sous {absg[int(len(absg) * 0.9)]:.4f}")
for name in sorted(set(a) & set(b) - {"tokens", "top1", "marge", "logp"}):
    x, y = a[name], b[name]
    if len(x) != len(y):
        print(f"  {name} : tailles différentes")
        continue
    num = sum((p - q) ** 2 for p, q in zip(x, y)) ** 0.5
    den = sum(q * q for q in y) ** 0.5
    same = sum(1 for p, q in zip(x, y) if p == q)
    print(f"  {name} : écart {num / den:.3e}, {same} / {len(x)} valeurs identiques")
