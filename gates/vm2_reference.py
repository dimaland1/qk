# Chantier Ming, la voix — le relevé du programme officiel, pas à pas, pour les portes V-M2 à V-M4.
#
#   <python isolé de la référence> -I gates/vm2_reference.py <dossier qui contient talker/> <relevé.bin> <sortie.wav> "<texte>" [langue] [voix] [secousse]
#
# secousse (par exemple 1e-6) : chaque nombre de la consigne donnée au modèle de langage est
# déplacé d'environ cette fraction de lui-même, au hasard. Sert à mesurer de combien le programme
# officiel s'écarte de lui-même quand on le bouscule d'un rien (voir gates/vm3_voix.py).
#
# Le programme officiel dit le texte ; à chaque morceau de texte k (il le coupe lui-même) et à
# chaque pas i, le relevé garde :
#   f{k}.tokens            les mots de la consigne donnée au petit modèle de langage
#   f{k}.s{i}.entree       ce que le modèle de langage reçoit (la consigne au pas 0, puis ce que rend l'agrégateur)
#   f{k}.couche{l}         au pas 0, l'état après chaque couche (0 : avant la première)
#   f{k}.s{i}.etat         l'état final du dernier mot, d'où sort la tranche de son
#   f{k}.s{i}.histoire     la tranche précédente, f{k}.s{i}.bruit le bruit de départ
#   f{k}.s{i}.latent       les 64 nombres de la tranche de son
#   f{k}.latents, f{k}.onde    toutes les tranches du morceau, et le son décodé
#   temps                  les instants de la diffusion ; reglages : cfg, sigma, température
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import voix_officielle
from voix_officielle import bloc

dossier, releve, sortie, texte = sys.argv[1:5]
langue = sys.argv[5] if len(sys.argv) > 5 else "fr"
voix = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else voix_officielle.VOIX
secousse = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
modele = voix_officielle.charge(dossier)
import soundfile
import torch

f = open(releve, "wb")
hasard = torch.Generator().manual_seed(7)  # à part : le bruit de la voix, lui, ne change pas
ou = {"k": -1, "i": 0}

officiel_langage = modele.model.forward


def langage(inputs_embeds=None, past_key_values=None, use_cache=None, **reste):
    if past_key_values is None:
        ou["k"], ou["i"] = ou["k"] + 1, 0
        f.write(bloc(f"f{ou['k']}.tokens", ou["tokens"]))
        if secousse:
            inputs_embeds = inputs_embeds * (1 + secousse * torch.randn(inputs_embeds.shape, generator=hasard))
    nom = f"f{ou['k']}.s{ou['i']}"
    f.write(bloc(nom + ".entree", inputs_embeds[0]))
    rendu = officiel_langage(inputs_embeds=inputs_embeds, past_key_values=past_key_values, use_cache=use_cache, output_hidden_states=past_key_values is None, **reste)
    if past_key_values is None:
        for l, etat in enumerate(rendu.hidden_states):
            f.write(bloc(f"f{ou['k']}.couche{l}", etat[0]))
    f.write(bloc(nom + ".etat", rendu.last_hidden_state[0, -1]))
    return rendu


officiel_diffusion = modele.cfm.sample


def diffusion(etat, histoire, bruit, temps, reglages, bruits):
    nom = f"f{ou['k']}.s{ou['i']}"
    if ou["k"] == 0 and ou["i"] == 0:
        f.write(bloc("temps", temps))
        f.write(bloc("reglages", reglages))
    f.write(bloc(nom + ".histoire", histoire[0]))
    f.write(bloc(nom + ".bruit", bruit[0]))
    latent = officiel_diffusion(etat, histoire, bruit, temps, reglages, bruits)
    f.write(bloc(nom + ".latent", latent[0]))
    ou["i"] += 1
    return latent


officiel_decodeur = modele.audio_vae.decode


def decodeur(latents, **reste):
    rendu = officiel_decodeur(latents, **reste)
    f.write(bloc(f"f{ou['k']}.latents", latents[0]))
    f.write(bloc(f"f{ou['k']}.onde", rendu[0].reshape(-1)))
    return rendu


modele.model.forward = langage
modele.cfm.sample = diffusion
modele.audio_vae.decode = decodeur
modele.model.get_input_embeddings().register_forward_hook(lambda module, entrees, sortie_: ou.__setitem__("tokens", entrees[0][0]))
rendu = modele.synthesize(texte, ip_name=voix, language=langue, seed=1)
f.close()
onde = rendu["audio"].float().reshape(-1).numpy()
soundfile.write(sortie, onde, rendu["sr"], subtype="PCM_16")
print(f"{ou['k'] + 1} morceaux de texte, {len(onde) / rendu['sr']:.2f} s de son → {sortie} ; relevé de {os.path.getsize(releve) / 1e6:.1f} Mo → {releve}")
