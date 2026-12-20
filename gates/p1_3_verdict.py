"""Porte P1.3 : qk choisit-il le même mot préféré que llama.cpp au moins aussi souvent que
llama.cpp contre lui-même (à 1 point près), avec la même perplexité à 2 % près ?

Usage : python -I gates/p1_3_verdict.py <llama.cpp d'un coup> <llama.cpp mot par mot> <qk>
"""
import math
import struct
import sys

sys.stdout.reconfigure(encoding="utf-8")


def lire(path):
    d = open(path, "rb").read()
    at, out = 0, {}
    while at < len(d):
        (n,) = struct.unpack_from("<I", d, at)
        name = d[at + 4:at + 4 + n].decode()
        at += 4 + n
        (kind,) = struct.unpack_from("<I", d, at)
        ne = struct.unpack_from("<4q", d, at + 4)
        at += 36
        count = ne[0] * ne[1] * ne[2] * ne[3]
        out.setdefault(name, []).extend(struct.unpack_from("<%d%s" % (count, "i" if kind else "f"), d, at))
        at += count * 4
    return out


a, b, q = (lire(p) for p in sys.argv[1:4])
assert a["tokens"] == b["tokens"] == q["tokens"], "les trois relevés ne lisent pas le même texte"
n = len(a["tokens"])
accord = lambda x, y: 100 * sum(u == v for u, v in zip(x["top1"], y["top1"])) / n
perplexite = lambda x: math.exp(-sum(x["logp"][: n - 1]) / (n - 1))
etalon = accord(a, b)
nous = min(accord(a, q), accord(b, q))
ecart = 100 * abs(perplexite(q) / perplexite(a) - 1)
print(f"{n} mots imposés (il en faut au moins 2 000)")
print(f"même mot préféré : llama.cpp contre lui-même {etalon:.2f} % ; qk contre llama.cpp {accord(a, q):.2f} % et {accord(b, q):.2f} %")
print(f"perplexité : llama.cpp {perplexite(a):.4f} et {perplexite(b):.4f} ; qk {perplexite(q):.4f}, soit {ecart:.2f} % d'écart")
passe = n >= 2000 and nous >= etalon - 1.0 and ecart <= 2.0
print("P1.3 passe." if passe else "P1.3 ne passe pas.")
sys.exit(0 if passe else 1)
