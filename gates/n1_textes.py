"""Chantier NemoChonk, porte N1 : les textes que le corpus de la porte P1.1 ne contient pas.

Les mots de contrôle de Mistral, les nombres (coupés par trois chiffres depuis la droite),
les mots à majuscules internes et les barres obliques. Même format que `p1_corpus.py` :
pour chaque texte, sa longueur sur 4 octets puis ses octets.

Usage : python -I gates/n1_textes.py <sortie>
"""
import struct
import sys

TEXTES = [
    "[INST] Bonjour [/INST]",
    "<s>[SYSTEM_PROMPT]Tu es bref.[/SYSTEM_PROMPT][INST]Salut[/INST]",
    "[THINK]a + b[/THINK]La somme.</s>",
    '[TOOL_CALLS]lire[ARGS]{"chemin": "a.txt"}',
    "[AVAILABLE_TOOLS][][/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]ok[/TOOL_RESULTS]",
    '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]',
    "[INST][INST]]",
    "[ INST] [inst] [/INST",
    "<SPECIAL_20><pad><unk>",
    "1 12 123 1234 12345 123456 1234567 12345678 0.5 3,141,592 1e10 2026-12-20 ١٢٣٤٥ a1b22c333d4444",
    "École ÉCOLE éCOLE McDonald's iPhone HTTPServer getHTTPResponseCode XMLHttpRequest aB Ab AB ab ÀB àb",
    "it's IT'S don't I'll we've they're l'été d'accord",
    "a/b/c https://exemple.fr/chemin/fichier.txt // commentaire\n/* bloc */\r\n///",
    "fin de ligne  \n\n  suite\t\tfin   ",
    "日本語のテキスト 한국어 中文 ελληνικά кириллица עברית",
    "🙂 👩‍👩‍👧 🇫🇷 e\u0301 a\u0308\u0301",
    "x = 10000000 + 999; y=0x1F; z = 1_000_000; 3.14159e-10; 127.0.0.1:8080",
    "²³ ½ Ⅷ ① 𝟘𝟙𝟚 ٠١٢٣٤٥٦٧٨٩ १२३४",
]

with open(sys.argv[1], "wb") as f:
    for t in TEXTES:
        b = t.encode("utf-8")
        f.write(struct.pack("<I", len(b)) + b)
print(f"{len(TEXTES)} textes Mistral")
