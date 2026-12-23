# Porte M2 — la référence : le programme officiel de Ming écoute un son et répond.
#
#   python -I gates/m2_reference.py <dossier du modèle> <son> <sortie.bin> <chat|asr> [mots à produire] [options]
#
# Options : attention32, zero, rotation (voir gates/ming_officiel.py) ; oreille32 : l'encodeur du
# son et son projecteur calculent en 32 bits au lieu de 16.
# Les messages sont ceux de l'exemple officiel (examples/transformers_audio.py) : sa consigne
# système par défaut pour « chat », sa consigne de transcription pour « asr ».
# Sortie : l'onde à 16 kHz, le spectre, la sortie de l'encodeur, les états audio placés dans
# le texte, les mots de la question, la réponse et l'avance de chaque mot de la réponse.
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I ôte le dossier du script
from ming_officiel import bloc, charge  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

dossier, son, sortie, tache = sys.argv[1:5]
longueur = int(sys.argv[5]) if len(sys.argv) > 5 else 96
options = sys.argv[6:]

SYSTEME = (
    "You are a helpful assistant.\n"
    "Listen to the user's audio and respond to their question or request.\n"
    "Answer the question or carry out the requested task. For lists, provide "
    "several concrete examples; for why/how questions, explain the main reason "
    "or method. Follow the user's explicit instructions, including any "
    "requirements for format, wording, and length. Answer directly and keep "
    "your response concise but complete. Do not repeat or transcribe the "
    "request unless asked to do so. Before responding, silently check that "
    "your answer satisfies the requested constraints."
)
ASR = (
    "Please recognize the language of this speech and transcribe it, placing a `\\t` "
    "between the identified language and the transcribe."
)
audio = {"type": "audio", "audio": os.path.abspath(son)}
if tache == "asr":
    messages = [{"role": "user", "content": [audio, {"type": "text", "text": ASR}]}]
else:
    messages = [{"role": "system", "content": SYSTEME}, {"role": "user", "content": [audio]}]

processeur = AutoProcessor.from_pretrained(dossier, trust_remote_code=True, use_fast=False)
entrees = processeur(messages)
onde = processeur._load_audio(audio["audio"])
modele = charge(dossier, options)

if "oreille32" in options:
    modele.model.audio.float()
    modele.linear_proj_audio.float()
    entrees["audio_feats"] = entrees["audio_feats"].float()
else:
    entrees["audio_feats"] = entrees["audio_feats"].to(modele.dtype)

etats = {}


def encodeur(_module, _entree, s):
    etats.setdefault("audio-enc", s[0].detach().float()[0])  # ne rien renvoyer : la sortie reste telle quelle


modele.model.audio.register_forward_hook(encodeur)


def bloc_note(i):
    def crochet(_module, _entree, s):
        etats.setdefault(f"audio-bloc-{i}", s.detach().float()[0])
    return crochet


def entree_note(_module, entree):
    etats.setdefault("audio-entree", entree[0].detach().float()[0])


modele.model.audio.blocks[0].register_forward_pre_hook(entree_note)
modele.model.audio.conv1.register_forward_hook(lambda _m, _e, s: etats.setdefault("audio-conv1", s.detach().float()[0].T.contiguous()) is None or None)
for i, bloc_audio in enumerate(modele.model.audio.blocks):
    bloc_audio.register_forward_hook(bloc_note(i))
extrait = modele._get_audio_features


def note(*a, **k):
    e = extrait(*a, **k)
    etats.setdefault("audio-emb", e.detach().float()[0])
    return e


modele._get_audio_features = note
# La réponse, mot après mot, en relisant tout depuis le début à chaque mot (sans mémoire entre
# les mots) : le remplaçant des noyaux pour carte graphique n'est sûr que dans ce mode-là.
# Le son n'est écouté qu'une fois : ses états prennent leurs places dans la question, comme le
# fait le code officiel (forward), puis chaque mot produit ajoute sa ligne de la table.
question = entrees["input_ids"][0]
fins = sorted(set(modele.generation_config.eos_token_id))
mots, marges = question[None], []
with torch.inference_mode():
    table = modele.get_input_embeddings()
    etats_son = modele._get_audio_features(entrees["audio_feats"], entrees["audio_feats_lengths"])
    suite = table(question[None])
    suite[0, question == modele.config.audio_token_id] = etats_son[0].to(suite.dtype)
    for _ in range(longueur):
        scores = modele(inputs_embeds=suite, use_cache=False).logits[0, -1].float()
        deux = scores.topk(2)
        marges.append(float(deux.values[0] - deux.values[1]))
        mots = torch.cat([mots, deux.indices[:1][None]], dim=1)
        suite = torch.cat([suite, table(deux.indices[:1][None])], dim=1)
        if int(deux.indices[0]) in fins:
            break
reponse = mots[0, question.shape[0]:]
marge = torch.tensor(marges)

with open(sortie, "wb") as f:
    f.write(bloc("tokens", 1, [question.shape[0]], question.to(torch.int32).numpy().tobytes()))
    f.write(bloc("reponse", 1, [reponse.shape[0]], reponse.to(torch.int32).numpy().tobytes()))
    f.write(bloc("fins", 1, [len(fins)], torch.tensor(fins, dtype=torch.int32).numpy().tobytes()))
    f.write(bloc("marge", 0, [marge.shape[0]], marge.numpy().tobytes()))
    f.write(bloc("onde", 0, [onde.shape[0]], onde.float().numpy().tobytes()))
    mel = entrees["audio_feats"][0].float()
    f.write(bloc("mel", 0, [mel.shape[1], mel.shape[0]], mel.contiguous().numpy().tobytes()))
    for nom, e in etats.items():
        f.write(bloc(nom, 0, [e.shape[1], e.shape[0]], e.contiguous().numpy().tobytes()))
print(f"{question.shape[0]} mots de question dont {int((question == modele.config.audio_token_id).sum())} de son ; {reponse.shape[0]} mots de réponse ; plus petite avance {marge.min().item():.3f}")
print("question :", repr(processeur.tokenizer.decode(question)))
print("réponse :", repr(processeur.tokenizer.decode(reponse)))
