"""
Phase 0 — simulateur de cache d'experts.

Rejoue un enregistrement de p0_trace (quels experts le modèle choisit, mot par
mot) dans un cache de taille fixe, et en déduit une vitesse sous 8 Go à partir
des débits mesurés sur la machine. Calcule aussi ce que coûte la vérification
de plusieurs mots d'un coup (MTP).

Usage : python -I gates/p0_sim.py build/p0_trace.bin [Go de cache, défaut 4.0]

Tout ce que ce script affiche comme « mots par seconde » est un CALCUL à partir
de mesures, pas une mesure de vitesse.
"""
import struct
import sys
from collections import OrderedDict, Counter, defaultdict

# --- mesures du 17 décembre 2026 sur la machine de référence -----------------
EXPERT_BYTES = 3 * 589_824          # un expert = 3 blocs de 576 Kio (lu dans le GGUF)
SSD_READS_PER_S = 7_480             # lectures de 576 Kio par seconde, 16 en parallèle (qk_disk)
RAM_BYTES_PER_S = 55e9              # débit mémoire (qk_wall)
DENSE_BYTES = 2.706e9               # couches denses + sortie, lues à chaque mot (table du GGUF)
T_DENSE = DENSE_BYTES / RAM_BYTES_PER_S
T_EXPERT_RAM = EXPERT_BYTES / RAM_BYTES_PER_S
T_EXPERT_SSD = 3 / SSD_READS_PER_S  # 3 lectures par expert


def load(path):
    b = open(path, "rb").read()
    assert b[:4] == b"QKT1", "fichier inattendu"
    n_layer, n_used = struct.unpack_from("<ii", b, 4)
    rec = 8 + n_layer * n_used * 4
    n = (len(b) - 12) // rec
    toks = []
    for i in range(n):
        v = struct.unpack_from("<ii%di" % (n_layer * n_used), b, 12 + i * rec)
        q, gen = v[0], v[1]
        layers = [v[2 + l * n_used: 2 + (l + 1) * n_used] for l in range(n_layer)]
        toks.append((q, gen, layers))
    return n_layer, n_used, toks


def keys_of(layers):
    """Experts demandés par un mot : ensemble de (couche, expert)."""
    return [(l, e) for l, es in enumerate(layers) for e in es if e >= 0]


class LRU:
    def __init__(self, cap):
        self.cap, self.d = cap, OrderedDict()

    def touch(self, k):
        if k in self.d:
            self.d.move_to_end(k)
            return True
        self.d[k] = 1
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
        return False


class Fixe:
    """Cache rempli une fois pour toutes avec une liste d'experts choisie à l'avance, jamais modifié."""

    def __init__(self, keys):
        self.inside = set(keys)

    def touch(self, k):
        return k in self.inside


def speed(hit, experts_per_word, words_per_pass=1.0):
    """Mots par seconde, temps de lecture et de calcul additionnés (plancher)."""
    miss = 1.0 - hit
    t = T_DENSE + experts_per_word * words_per_pass * (hit * T_EXPERT_RAM + miss * T_EXPERT_SSD)
    return words_per_pass / t


def simulate(seqs, cap, policy):
    hits = total = 0
    per_q = defaultdict(lambda: [0, 0])
    cache = policy(cap)
    for q, words in seqs:
        for w in words:
            for k in keys_of(w):
                h = cache.touch(k)
                hits += h
                total += 1
                per_q[q][0] += h
                per_q[q][1] += 1
    return hits / total, per_q


def main():
    path = sys.argv[1]
    cache_gb = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    n_layer, n_used, toks = load(path)
    cats = [l.strip() for l in open("gates/p0_questions.txt", encoding="utf-8").read().split("=====\n")]
    cats = [c.split("\n", 1)[0] for c in cats]

    gen = [(q, layers) for q, g, layers in toks if g == 1]
    seqs = OrderedDict()
    for q, layers in gen:
        seqs.setdefault(q, []).append(layers)
    seqs = list(seqs.items())
    n_words = len(gen)
    per_word = n_layer * n_used
    total_experts = n_layer * 256
    print("mots generes : %d sur %d questions | %d experts demandes par mot" % (n_words, len(seqs), per_word))

    # --- concentration : quelle part des demandes tombe sur les experts les plus demandés
    cnt = Counter(k for _, words in seqs for w in words for k in keys_of(w))
    ranked = sorted(cnt.values(), reverse=True)
    tot = sum(ranked)
    print("experts differents utilises au moins une fois : %d sur %d" % (len(cnt), total_experts))
    for share in (0.05, 0.10, 0.22, 0.50):
        k = int(total_experts * share)
        print("  les %2.0f %% d'experts les plus demandes couvrent %5.1f %% des demandes" % (share * 100, 100 * sum(ranked[:k]) / tot))

    # --- réutilisation immédiate
    same = tot2 = 0
    for _, words in seqs:
        for a, b in zip(words, words[1:]):
            sa = set(keys_of(a))
            kb = keys_of(b)
            same += sum(1 for k in kb if k in sa)
            tot2 += len(kb)
    print("experts d'un mot deja demandes par le mot precedent : %.1f %%" % (100 * same / tot2))

    # --- cache
    def fixed_policy(test_q, cap):
        """Experts les plus demandés sur les AUTRES questions : rien n'est appris sur le texte testé."""
        c = Counter(k for q, words in seqs if q != test_q for w in words for k in keys_of(w))
        return [k for k, _ in c.most_common(cap)]

    print()
    print("cache      experts  regle                      trouves  mots/s (calcul, plancher)")
    for gb in sorted({1.0, 2.0, cache_gb, 6.0, 8.0}):
        cap = int(gb * 1e9 / EXPERT_BYTES)
        mark = "  <- budget du plan" if gb == cache_gb else ""
        hit, per_q = simulate(seqs, cap, LRU)
        print("%4.1f Go   %6d   %-25s  %5.1f %%   %5.1f%s" % (gb, cap, "dernier utilise (LRU)", 100 * hit, speed(hit, per_word), mark))
        if gb == cache_gb:
            keep = per_q
        h = t = 0
        for q, words in seqs:
            fx = Fixe(fixed_policy(q, cap))
            for w in words:
                for k in keys_of(w):
                    h += fx.touch(k)
                    t += 1
        print("%4.1f Go   %6d   %-25s  %5.1f %%   %5.1f%s" % (gb, cap, "liste fixe, autres textes", 100 * h / t, speed(h / t, per_word), mark))
    print()
    print("par type de texte, cache de %.1f Go, regle LRU :" % cache_gb)
    by_cat = defaultdict(lambda: [0, 0])
    for q, (h, t) in keep.items():
        by_cat[cats[q]][0] += h
        by_cat[cats[q]][1] += t
    for c, (h, t) in by_cat.items():
        print("  %-5s trouves %5.1f %%  -> %5.1f mots/s" % (c, 100 * h / t, speed(h / t, per_word)))

    # --- MTP : experts différents par couche sur des fenêtres de 2, 3, 4 mots
    print()
    print("MTP : verifier plusieurs mots en une passe (cache de %.1f Go, LRU)" % cache_gb)
    cap = int(cache_gb * 1e9 / EXPERT_BYTES)
    base_hit, _ = simulate(seqs, cap, LRU)
    base = speed(base_hit, per_word)
    print("fenetre  experts differents par couche  trouves  mots/s si tout est accepte  gain")
    for win in (1, 2, 3, 4):
        cache = LRU(cap)
        hits = total = uniq_sum = n_win = 0
        for _, words in seqs:
            for i in range(0, len(words) - win + 1, win):
                union = set()
                for w in words[i:i + win]:
                    union.update(keys_of(w))
                uniq_sum += len(union)
                n_win += 1
                for k in union:
                    hits += cache.touch(k)
                    total += 1
        hit = hits / total
        uniq_per_pass = uniq_sum / n_win
        miss = 1 - hit
        t = T_DENSE + uniq_per_pass * (hit * T_EXPERT_RAM + miss * T_EXPERT_SSD)
        sp = win / t
        print("%4d     %8.1f                       %5.1f %%  %6.1f                      %.2fx" %
              (win, uniq_per_pass / n_layer, 100 * hit, sp, sp / base))
    print("(le gain reel du MTP est plus bas : tous les mots proposes ne sont pas acceptes,")
    print(" et le module MTP lui-meme coute du temps. Ce tableau donne le plafond.)")


if __name__ == "__main__":
    main()
