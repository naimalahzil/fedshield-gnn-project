"""Etape 6 : quantification INT8 du detecteur (T12, IA efficace).

Quantification dynamique post-entrainement (PTQ) : les poids des couches lineaires sont
stockes en entiers 8 bits (au lieu de 32 bits flottants) et les activations sont quantifiees
a la volee, au moment de l'inference. Aucun reentrainement n'est necessaire.

Point technique important : `torch.ao.quantization.quantize_dynamic` ne sait quantifier que
les `torch.nn.Linear`. Or les couches GCNConv / GATConv de PyTorch Geometric utilisent leur
propre classe `Linear`, qui serait silencieusement ignoree (le modele resterait en FP32 et
le gain serait nul). `to_plain_linear` remplace donc ces couches par de vrais `nn.Linear`
(memes poids, memes sorties) AVANT la quantification, et `n_quantized` permet de verifier
que la quantification a bien eu lieu.

La quantification dynamique s'execute uniquement sur CPU.

Les activations etant quantifiees avec UNE echelle par tenseur, des entrees a queues lourdes
la rendent inutilisable : voir `input_clip_value` et `ClippedInput` (ecretage des entrees).
"""
from __future__ import annotations

import copy
import io
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.ao.nn.quantized.dynamic import Linear as QLinear
from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

from . import attacks as A
from . import train as T


# --------------------------------------------------------------------------------------
# Preparation et quantification
# --------------------------------------------------------------------------------------
def set_engine():
    """Choisit un moteur de quantification disponible (fbgemm sur x86, qnnpack sur ARM)."""
    engines = torch.backends.quantized.supported_engines
    for e in ("fbgemm", "x86", "qnnpack"):
        if e in engines:
            torch.backends.quantized.engine = e
            return e
    raise RuntimeError(f"Aucun moteur de quantification disponible : {engines}")


def to_cpu(g):
    """Dictionnaire de tenseurs -> meme dictionnaire sur CPU."""
    return {k: v.detach().cpu() for k, v in g.items()}


def to_plain_linear(model):
    """Copie CPU du modele ou chaque `Linear` de PyG est remplace par un `nn.Linear`.

    Les poids sont copies a l'identique : les sorties du modele ne changent pas
    (a verifier avec `max_logit_diff`). Les couches partagees restent partagees."""
    from torch_geometric.nn.dense.linear import Linear as PygLinear

    m = copy.deepcopy(model).cpu().eval()
    done = {}
    for parent in list(m.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, PygLinear):
                if id(child) not in done:
                    w = child.weight.detach()
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=child.bias is not None)
                    with torch.no_grad():
                        lin.weight.copy_(w)
                        if child.bias is not None:
                            lin.bias.copy_(child.bias.detach())
                    done[id(child)] = lin
                setattr(parent, name, done[id(child)])
    return m


def quantize_int8(model, per_channel=True):
    """Quantification dynamique INT8 des couches lineaires.

    per_channel=True : une echelle par canal de sortie pour les poids (plus precis) ;
    False : une seule echelle par matrice de poids (comportement par defaut de PyTorch).
    Dans les deux cas, les activations sont quantifiees avec UNE echelle par tenseur."""
    set_engine()
    base = to_plain_linear(model)
    spec = {nn.Linear: per_channel_dynamic_qconfig} if per_channel else {nn.Linear}
    return quantize_dynamic(base, spec, dtype=torch.qint8).eval()


def weight_only_int8(model):
    """Variante SIMULEE : poids arrondis sur 255 niveaux (INT8 symetrique, par canal de sortie)
    puis reconvertis en flottants ; les activations restent en FP32.

    Permet d'isoler l'effet de la quantification des POIDS seuls de celui des ACTIVATIONS.
    Le modele garde la taille FP32 en memoire : utiliser `theoretical_size_bytes`."""
    m = to_plain_linear(model)
    with torch.no_grad():
        for lin in (x for x in m.modules() if isinstance(x, nn.Linear)):
            w = lin.weight
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            lin.weight.copy_(torch.round(w / scale).clamp(-127, 127) * scale)
    return m.eval()


# --------------------------------------------------------------------------------------
# Ecretage des entrees
# --------------------------------------------------------------------------------------
def input_clip_value(g, q=0.999):
    """Seuil c tel que |x| <= c pour une part q des valeurs d'entree des noeuds d'ENTRAINEMENT.

    Les features d'Elliptic ont des queues tres lourdes : quelques valeurs extremes (plus de
    1000 ecarts-types) obligent une echelle INT8 unique a couvrir un intervalle immense, ce qui
    arrondit toutes les valeurs ordinaires a 0 ou a un seul niveau. Borner les entrees a
    [-c, c] ramene le pas de quantification a 2c / 255."""
    x = g["x"][g["train"]].abs().flatten()
    if x.numel() > 10_000_000:                       # torch.quantile est limite en taille
        x = x[:: x.numel() // 10_000_000 + 1]
    return float(torch.quantile(x, q))


class ClippedInput(nn.Module):
    """Enveloppe un modele (FP32 ou quantifie) : borne les entrees a [-c, c] avant tout calcul.
    Meme interface que le modele (x, edge_index) -> logits."""

    def __init__(self, model, c):
        super().__init__()
        self.model = model
        self.register_buffer("c", torch.tensor(float(c)))

    def forward(self, x, edge_index):
        x = torch.maximum(torch.minimum(x, self.c), -self.c)
        return self.model(x, edge_index)


def clip_report(g, c):
    """Part des entrees modifiees par l'ecretage : par valeur, par transaction, et parmi les
    illicites du test (si ces derniers sont touches plus que les autres, l'ecretage supprime
    peut-etre du signal)."""
    hit = g["x"].abs() > c
    node = hit.any(1)
    ill = (g["y"] == 1) & g["test"]
    lic = (g["y"] == 0) & g["test"]
    return dict(c=c, pas_int8=2 * c / 255.0, valeurs=float(hit.float().mean()), transactions=float(node.float().mean()),
                illicites_test=float(node[ill].float().mean()), licites_test=float(node[lic].float().mean()))


# --------------------------------------------------------------------------------------
# Taille
# --------------------------------------------------------------------------------------
def n_quantized(model):
    """Nombre de couches lineaires effectivement quantifiees (doit etre > 0)."""
    return sum(isinstance(x, QLinear) for x in model.modules())


def size_bytes(model):
    """Taille reelle du modele sauvegarde (state_dict serialise)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def theoretical_size_bytes(model):
    """Taille attendue si les poids des nn.Linear etaient stockes en INT8 :
    1 octet par poids + 4 octets par echelle (une par canal) ; le reste reste en FP32."""
    total, in_lin = 0, set()
    for lin in (x for x in model.modules() if isinstance(x, nn.Linear)):
        total += lin.weight.numel() + 4 * lin.weight.shape[0]
        in_lin.add(id(lin.weight))
    for p in model.parameters():
        if id(p) not in in_lin:
            total += 4 * p.numel()
    return total


def param_breakdown(model):
    """Parametres quantifiables (poids des couches lineaires) vs conserves en FP32 (biais...)."""
    q = sum(m.weight().numel() for m in model.modules() if isinstance(m, QLinear))
    lin = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    other = sum(p.numel() for p in model.parameters())
    other += sum(m.bias().numel() for m in model.modules()
                 if isinstance(m, QLinear) and m.bias() is not None)
    return dict(int8_weights=q or lin, other_params=other - (0 if q else lin))


# --------------------------------------------------------------------------------------
# Latence
# --------------------------------------------------------------------------------------
def time_step_graph(p, t, cols=slice(None)):
    """Sous-graphe d'UN SEUL pas de temps t (un bloc de transactions ~ un lot en production)."""
    keep = p.t == t
    new = -np.ones(len(p.t), dtype=np.int64)
    new[keep] = np.arange(int(keep.sum()))
    e = p.edge_index
    m = keep[e[0]] & keep[e[1]]
    g = dict(x=np.ascontiguousarray(p.x[keep][:, cols]), ei=new[e[:, m]], y=p.y[keep],
             train=p.train[keep], val=p.val[keep], test=p.test[keep])
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in g.items()}


@torch.no_grad()
def latency(model, g, n_runs=30, warmup=5, threads=1):
    """Temps d'une passe avant sur CPU (ms) : mediane et quartiles sur n_runs mesures.

    threads=1 par defaut : mesure reproductible, independante du nombre de coeurs de la
    machine (Colab en offre peu). La mediane est plus robuste aux pics que la moyenne."""
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model.eval()
        for _ in range(warmup):
            model(g["x"], g["ei"])
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(g["x"], g["ei"])
            ts.append((time.perf_counter() - t0) * 1e3)
    finally:
        torch.set_num_threads(old)
    ts = np.asarray(ts)
    n = g["x"].shape[0]
    return dict(median_ms=float(np.median(ts)), p25_ms=float(np.percentile(ts, 25)),
                p75_ms=float(np.percentile(ts, 75)), n_nodes=int(n),
                us_per_node=float(np.median(ts) / n * 1e3))


@torch.no_grad()
def linear_time_share(model, g, n_runs=10, warmup=2, threads=1):
    """Part du temps de la passe avant passee dans les couches lineaires (nn.Linear ou
    quantifiees). La quantification n'accelere QUE ces couches : si leur part est faible, le
    reste (propagation des messages le long des aretes) limite le gain de latence."""
    from torch_geometric.nn.dense.linear import Linear as PygLinear

    lins = [m for m in model.modules() if isinstance(m, (nn.Linear, QLinear, PygLinear))]
    acc, t0 = [0.0], [0.0]

    def pre(_m, _i):
        t0[0] = time.perf_counter()

    def post(_m, _i, _o):
        acc[0] += time.perf_counter() - t0[0]

    hooks = [m.register_forward_pre_hook(pre) for m in lins]
    hooks += [m.register_forward_hook(post) for m in lins]
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model.eval()
        for _ in range(warmup):
            model(g["x"], g["ei"])
        tot, lin = [], []
        for _ in range(n_runs):
            acc[0] = 0.0
            t = time.perf_counter()
            model(g["x"], g["ei"])
            tot.append(time.perf_counter() - t)
            lin.append(acc[0])
    finally:
        for h in hooks:
            h.remove()
        torch.set_num_threads(old)
    tot_ms, lin_ms = float(np.median(tot) * 1e3), float(np.median(lin) * 1e3)
    return dict(total_ms=tot_ms, linear_ms=lin_ms, share=lin_ms / tot_ms)


# --------------------------------------------------------------------------------------
# Qualite des predictions
# --------------------------------------------------------------------------------------
@torch.no_grad()
def max_logit_diff(a, b, g):
    """Plus grand ecart absolu entre les logits de deux modeles (verification de equivalence)."""
    a.eval(), b.eval()
    return float((a(g["x"], g["ei"]) - b(g["x"], g["ei"])).abs().max())


def evaluate(model, g, thr):
    """Probabilites sur tous les noeuds + metriques du TEST au seuil `thr`
    (le seuil est choisi sur la validation, jamais sur le test)."""
    prob = T.proba(model, g)
    y, mt = g["y"].numpy(), g["test"].numpy()
    return prob, T.scores(y[mt], prob[mt], thr)


def agreement(prob_ref, prob_q, g, thr):
    """Ecart entre le modele FP32 (reference) et le modele quantifie, sur le test."""
    mt, y = g["test"].numpy(), g["y"].numpy()
    a, b = prob_ref[mt], prob_q[mt]
    da, db = a >= thr, b >= thr
    ill = y[mt] == 1
    return dict(decision_agree=float((da == db).mean()),
                flips=int((da != db).sum()),
                flips_on_illicit=int(((da != db) & ill).sum()),
                mean_abs_prob_diff=float(np.abs(a - b).mean()),
                max_abs_prob_diff=float(np.abs(a - b).max()))


def activation_stats(g):
    """Etendue des entrees : une echelle INT8 unique doit couvrir [min, max] de tout le tenseur.
    pas_int8 / ecart_type grand => les valeurs 'normales' sont arrondies tres grossierement."""
    x = g["x"].float()
    lo, hi = float(x.min()), float(x.max())
    step = (hi - lo) / 255.0
    return dict(min=lo, max=hi, std=float(x.std()), q999=float(x.abs().flatten()[::17].quantile(0.999)),
                pas_int8=step, pas_sur_std=step / float(x.std()))


# --------------------------------------------------------------------------------------
# Robustesse apres quantification (lien avec T11)
# --------------------------------------------------------------------------------------
def robustness_transfer(model_fp, models, g_full, eps_list, fmask, lo, hi, w_pos, thr):
    """Le fraudeur attaque le modele FP32 (FGSM, boite blanche) ; on rejoue les exemples
    adverses sur chaque variante quantifiee ('transfert').

    Le gradient d'un modele quantifie dynamiquement n'est pas defini : on ne peut donc pas
    l'attaquer directement. C'est une evaluation de transfert, pas une borne de robustesse.
    `models` : dict nom -> modele ; tout est sur CPU."""
    mt = g_full["test"]
    mt_np, y = mt.numpy(), g_full["y"].numpy()
    idx = (mt & (g_full["y"] == 1)).nonzero().squeeze(1)
    W = torch.tensor([1.0, float(w_pos)])
    rows = []
    for eps in eps_list:
        xa = A.fgsm(model_fp, g_full, idx, eps, fmask, lo, hi, W)
        ga = dict(g_full, x=xa)
        for name, m in models.items():
            prob = T.proba(m, ga)
            s = T.scores(y[mt_np], prob[mt_np], thr)
            rows.append(dict(model=name, eps=eps, recall=s["recall"], evasion=1 - s["recall"],
                             prauc=s["prauc"], f1=s["f1"]))
    return pd.DataFrame(rows)
