# Chantier Ming — le programme officiel, chargé sur le processeur (portes M1 et M2).
#
# Le code du modèle est celui du dépôt officiel, inchangé. Il s'appuie sur la bibliothèque
# `fla`, dont les noyaux n'existent que pour carte graphique (triton) et qui ne se charge pas
# sur ce PC. Elle est donc remplacée ici par le strict nécessaire :
#   - la règle delta vient de son propre fichier de contrôle (`fla/ops/kda/naive.py`,
#     chargé tel quel) ;
#   - la norme des clés (1e-6), l'oubli borné, la norme avec porte et la convolution courte
#     sont les formules qu'on lit dans ses noyaux, écrites ci-dessous en quelques lignes.
import importlib.util
import struct
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")  # -I ignore PYTHONIOENCODING ; la console de Windows n'est pas en UTF-8


# le fichier de contrôle de la vraie bibliothèque, chargé seul (il ne dépend que de torch)
vrai = Path(importlib.util.find_spec("einops").origin).parent.parent / "fla" / "ops" / "kda" / "naive.py"
spec = importlib.util.spec_from_file_location("fla_naive", vrai)
naive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(naive)


def kda(q, k, v, g, beta, A_log, dt_bias, initial_state=None, output_final_state=False, lower_bound=None, **reste):
    h = q.shape[-2]
    q, k = q.float(), k.float()
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    oubli = lower_bound * torch.sigmoid(A_log.float().exp().view(h, 1) * (g.float() + dt_bias.float().view(h, -1)))
    return naive.naive_recurrent_kda(q, k, v, oubli, beta, initial_state=initial_state, output_final_state=output_final_state)


class FusedRMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, activation="sigmoid", **reste):
        super().__init__()
        assert activation == "sigmoid"
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x, g, **reste):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return (y * torch.sigmoid(g.float())).to(x.dtype)


class ShortConvolution(nn.Conv1d):
    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu", **reste):
        super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size, padding=kernel_size - 1, bias=bias)
        assert activation == "silu"

    def forward(self, x, residual=None, mask=None, cache=None, output_final_state=False, cu_seqlens=None, **reste):
        t = x.shape[1]
        y = F.conv1d(x.transpose(1, 2), self.weight, self.bias, padding=self.kernel_size[0] - 1, groups=x.shape[-1])
        return F.silu(y[..., :t]).transpose(1, 2), None


def absent(*a, **k):
    raise RuntimeError("fonction de fla non reprise dans la référence")


for nom, contenu in {
    "fla": {},
    "fla.ops": {},
    "fla.ops.simple_gla": {},
    "fla.ops.simple_gla.fused_recurrent": {"fused_recurrent_simple_gla": absent},
    "fla.ops.simple_gla.chunk": {"chunk_simple_gla": absent},
    "fla.modules": {"FusedRMSNormGated": FusedRMSNormGated, "ShortConvolution": ShortConvolution},
    "fla.ops.kda": {"chunk_kda": kda, "fused_recurrent_kda": kda},
    "fla.ops.utils": {},
    "fla.ops.utils.index": {"prepare_cu_seqlens_from_mask": absent, "prepare_lens_from_mask": absent},
    "fla.utils": {"tensor_cache": lambda f: f},
}.items():
    m = types.ModuleType(nom)
    m.__path__ = []
    m.__dict__.update(contenu)
    sys.modules[nom] = m

from transformers import AutoModelForCausalLM


def charge(dossier, options):
    """Le modèle officiel en 16 bits. Options : attention32, zero, rotation (voir plus bas)."""
    modele = AutoModelForCausalLM.from_pretrained(dossier, dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True)
    modele.eval()

    # Les fréquences des positions tournantes ne sont pas dans le fichier des poids. Constat du
    # 21 décembre 2026 : chargé comme dans l'exemple officiel (transformers 5.14.1, accelerate 1.10.1,
    # device_map="auto"), le programme les laisse non initialisées — de la mémoire brute, presque
    # toujours des zéros, donc aucune rotation. « zero » les met à zéro exactement (le comportement
    # réel, rendu répétable) ; « rotation » les recalcule par la formule écrite dans le code.
    tournant = modele.model.rotary_emb
    print("fréquences des positions au chargement :", [round(float(v), 6) for v in tournant.inv_freq[:4]], tournant.inv_freq.dtype, flush=True)
    if "rotation" in options:
        dim = modele.config.text_config.qk_rope_head_dim
        tournant.inv_freq = 1.0 / (modele.config.text_config.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        print("fréquences recalculées :", [round(float(v), 6) for v in tournant.inv_freq[:4]], flush=True)
    if "zero" in options:
        tournant.inv_freq = torch.zeros_like(tournant.inv_freq)

    # « attention32 » : les attentions et les mélangeurs calculent en 32 bits (leurs poids restent
    # ceux du fichier) ; leur sortie revient en 16 bits. Sert à mesurer l'officiel contre lui-même.
    if "attention32" in options:
        def en32(o):
            if torch.is_tensor(o):
                return o.float() if o.is_floating_point() else o
            if isinstance(o, tuple):
                return tuple(en32(x) for x in o)
            return o

        def en16(o):
            if torch.is_tensor(o):
                return o.to(torch.bfloat16) if o.is_floating_point() else o
            if isinstance(o, tuple):
                return tuple(en16(x) for x in o)
            return o

        def enrobe(f):
            return lambda *a, **k: en16(f(*[en32(x) for x in a], **{n: en32(x) for n, x in k.items()}))

        tourne = modele.model.rotary_emb.forward
        modele.model.rotary_emb.forward = lambda x, position_ids: tourne(x.float(), position_ids)
        for couche in modele.model.layers:
            couche.attention.float()
            couche.attention.forward = enrobe(couche.attention.forward)
        return modele


def bloc(nom, genre, tailles, octets_):
    tailles = list(tailles) + [1] * (4 - len(tailles))
    return struct.pack("<I", len(nom)) + nom.encode() + struct.pack("<I", genre) + struct.pack("<4q", *tailles) + octets_
