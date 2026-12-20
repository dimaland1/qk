"""Phase 1 — corpus de la porte P1.1 : au moins 1 000 textes pour comparer le
découpage en mots de `qk` à celui de llama.cpp.

Tout est fabriqué sur place, avec une graine fixe : extraits des fichiers du
projet (français accentué, code), phrases écrites ici (chinois, japonais,
coréen, arabe, russe…), émojis, et des textes fabriqués pour chercher la faute
(espaces, apostrophes, chiffres, points de code au hasard, octets invalides,
mots spéciaux).

Sortie : enregistrements « longueur sur 4 octets, puis le texte ».
Usage : python -I gates/p1_corpus.py <dossier du projet> <corpus.bin>
"""
import glob
import os
import random
import struct
import sys

root, out_path = sys.argv[1], sys.argv[2]
rnd = random.Random(20261218)
texts = []


def add(kind, t):
    texts.append((kind, t if isinstance(t, bytes) else t.encode("utf-8", "surrogatepass")))


def slices(path, n, lo, hi):
    data = open(path, "rb").read()
    for _ in range(n):
        size = rnd.randint(lo, hi)
        at = rnd.randint(0, max(0, len(data) - size))
        yield data[at:at + size]  # coupe au hasard, y compris au milieu d'un caractère


# 1. Français accentué : le plan et le journal.
prose = [p for p in (os.path.join(root, f) for f in ("PLAN.md", "JOURNAL.md", "gates/p0_questions.txt")) if os.path.exists(p)]
for p in prose:
    for s in slices(p, 70, 40, 1500):
        add("francais", s)

# 2. Code : C, C++, Rust, Python, shell.
code = sorted(glob.glob(os.path.join(root, "gates", "*.c")) + glob.glob(os.path.join(root, "prototypes", "*.c"))
              + glob.glob(os.path.join(root, "gates", "*.cpp")) + glob.glob(os.path.join(root, "prototypes", "*.cpp"))
              + glob.glob(os.path.join(root, "gates", "*.py")) + glob.glob(os.path.join(root, "gates", "*.sh"))
              + glob.glob(os.path.join(root, "engine", "src", "*.rs"))
              + glob.glob(os.path.join(root, "dl_llamacpp", "src_b13435", "*.cpp")))
for _ in range(220):
    add("code", next(slices(rnd.choice(code), 1, 30, 1200)))

# 3. Autres écritures.
lines = """今天天气很好，我们去公园散步吧。
人工智能正在改变我们的生活方式，但它也带来了新的问题。
请问，从这里到火车站怎么走？大约需要二十分钟。
他说：“我明天不能来，因为我要参加一个重要的会议。”
这个模型有35B参数，其中只有3B在每个词上被激活。
東京は日本の首都で、人口は約1400万人です。
プログラミング言語Rustは、メモリ安全性を重視しています。
カタカナとひらがなと漢字が混ざった文章です。
한국어는 한글이라는 고유한 문자를 사용합니다.
서울의 인구는 약 천만 명입니다.
اللغة العربية تُكتب من اليمين إلى اليسار.
مرحبا بالعالم، كيف حالك اليوم؟
Москва — столица России, крупнейший город страны.
Съешь же ещё этих мягких французских булок, да выпей чаю.
Η Αθήνα είναι η πρωτεύουσα της Ελλάδας.
שלום עולם, מה שלומך היום?
हिन्दी भारत की राजभाषा है और देवनागरी लिपि में लिखी जाती है।
ภาษาไทยไม่มีการเว้นวรรคระหว่างคำ
Tiếng Việt có nhiều dấu thanh: à, á, ả, ã, ạ.
Zażółć gęślą jaźń. Příliš žluťoučký kůň úpěl ďábelské ódy.
Größe, Straße, Übermut — und ein ẞ in Großbuchstaben.
L'élève a reçu un œuf, une sœur l'a vu : « Ça alors ! » s'écria-t-il.
İstanbul'da ılık bir akşam; ĞÜŞİÖÇ ğüşiöç.
ქართული ენა, Հայերեն, አማርኛ, தமிழ், ಕನ್ನಡ, 𐍈𐌰𐌹, 𝓗𝓮𝓵𝓵𝓸, ℌ𝔢𝔩𝔩𝔬."""
lines = lines.split("\n")
for _ in range(170):
    add("ecritures", rnd.choice(["", " ", "\n", "  "]).join(rnd.sample(lines, rnd.randint(1, 5))))

# 4. Émojis, signes combinants, séquences liées.
emoji = ["😀", "😂", "🤖", "👍🏽", "👨‍👩‍👧‍👦", "🇫🇷", "🇯🇵", "🏳️‍🌈", "❤️", "✨", "🔥", "©", "™", "→", "≠", "½", "²", "٣", "௫", "Ⅻ", "①",
         "é", "ǟ", "́", "‍", "️", " ", " ", "　", "​", "﻿", "�", "…", "—", "«", "»"]
words = ["bonjour", "le", "monde", "Hello", "world", "été", "naïve", "Qwen4", "35B", "x86_64", "AVX-512", "3.14", "1 000", "don't", "I'LL", "we've", "L'été", "'s", "中文", "テスト"]
for _ in range(170):
    parts = [rnd.choice(emoji + words) for _ in range(rnd.randint(1, 30))]
    add("emojis", rnd.choice(["", " ", "  "]).join(parts))

# 5. Espaces, ponctuation, chiffres, apostrophes : là où les règles se touchent.
atoms = [" ", "  ", "   ", "\t", "\n", "\r\n", "\r", "\n\n", " \n", "\n ", " ", " ", "'", "'s", "'S", "'t", "'re", "'RE", "'Ve", "'ll", "'lL", "'d", "'m", "'x", "''",
         "a", "B", "é", "É", "ß", "0", "7", "12", "2026", "٣", ".", ",", "!", "?", "...", "!!", "(", ")", "[", "]", "{", "}", "<", ">", "/", "\\", "|", "-", "--", "_", "=", "==", "+", "*",
         "#", "@", "$", "%", "^", "&", "~", "`", "\"", ":", ";", "fn", "main", "int", "self", "the", "The", "THE", "à", "où", "ça", "中", "文", "ー", "́"]
for _ in range(180):
    add("limites", "".join(rnd.choice(atoms) for _ in range(rnd.randint(1, 60))))

# 6. Points de code au hasard dans tout Unicode (UTF-8 valide, substituts exclus).
for _ in range(110):
    cps = []
    for _ in range(rnd.randint(1, 80)):
        hi = rnd.choice([0x80, 0x800, 0x3000, 0x10000, 0x20000, 0x110000])
        c = rnd.randrange(hi)
        cps.append(c if not 0xD800 <= c <= 0xDFFF else 0x20)
    add("hasard", "".join(map(chr, cps)))

# 7. Mots spéciaux du modèle, entiers, tronqués ou collés.
special = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start", "im_end|>", "<|", "|>", "<think", "<|vision_start|>",
           "<|fim_prefix|>", "<|box_start|>", "<|file_sep|>", "<tool_response>", "<|im_start|><|im_start|>", "<<|im_end|>>"]
for _ in range(70):
    parts = [rnd.choice(special + words + [" ", "\n", "user", "assistant", "system"]) for _ in range(rnd.randint(1, 20))]
    add("speciaux", "".join(parts))
add("speciaux", "<|im_start|>system\nTu es un assistant.<|im_end|>\n<|im_start|>user\nBonjour, ça va ?<|im_end|>\n<|im_start|>assistant\n<think>\n")

# 8. Octets au hasard : UTF-8 invalide.
for _ in range(60):
    raw = bytes(rnd.randrange(256) for _ in range(rnd.randint(1, 60)))
    add("octets", raw if rnd.random() < 0.5 else b"abc " + raw + " fin".encode())

# 9. Cas fixes.
for t in ["", " ", "\n", "a", "'", "''s", "1", " 1", "a1b2", "été", "́e", " \n \n ", "x" * 300, " " * 50, "\n" * 20, "'" * 9, "😀" * 40]:
    add("fixes", t)

with open(out_path, "wb") as f, open(out_path + ".types", "w", encoding="utf-8", newline="\n") as k:
    for kind, t in texts:
        f.write(struct.pack("<I", len(t)) + t)
        k.write(kind + "\n")
count = {}
for kind, t in texts:
    count[kind] = count.get(kind, 0) + 1
print(len(texts), "textes,", sum(len(t) for _, t in texts), "octets :", ", ".join(f"{k} {v}" for k, v in count.items()))
