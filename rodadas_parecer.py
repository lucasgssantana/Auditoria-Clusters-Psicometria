# -*- coding: utf-8 -*-
"""
rodadas_parecer.py
==================

Rodadas pedidas no 3º parecer (M1, M6, M9, M10, C4). Código NOVO e separado:
importa as funções da release 1.0.1 (auditoria_clusterizacao_psicometrica.py e
auditoria_extensoes.py) sem alterá-las e usa as MESMAS sementes do código
publicado. Nenhum número já publicado muda.

Blocos (--blocos):
  m1     Estabilidade bootstrap (ARI in-bag e OOB, K = 2) e associação externa
         (r_rb, Mann-Whitney) nas 100 réplicas ADEMP de A, B, C e D
         (sementes 42 + 1000·(cenário) + r, as mesmas da Tabela 2).
  m6     Estágio 2 (MAR + MICE-PMM e erro de recodificação reversa) replicado
         nas 100 réplicas ADEMP de B, com a função run_perturbations original.
  m9     Tabela 7 com K = 3 no banco ilustrativo de B (semente 42).
  m10    Análogo do CCFI refeito com as sementes da Tabela S7 + separação dos
         4 indicadores do MAMBAC (d de Cohen e correlação intragrupo).
  c4     Grade de separação (Tabela 10, mesmas sementes) + Δ = 0 (R = 500),
         com p-valores salvos: poder ajustado ao tamanho e curvas poder × Erro Tipo I.
  forma  Forma das marginais (assimetria e curtose das 22 dimensões) nos bancos
         dos blocos tipo1 e multifator, nos dois geradores.

Saídas em --out-dir: brutos_<bloco>.json (um registro por réplica),
resumo_<bloco>.json, manifesto.json (versões, CPU, hashes de código e saídas).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import platform
import sys
import time

_AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("AUDITORIA_REPO") or (_AQUI if os.path.exists(os.path.join(_AQUI, "auditoria_extensoes.py"))
                                             else "/mnt/project-files/repositorio")
sys.path.insert(0, REPO)

import numpy as np
from scipy import stats

import auditoria_clusterizacao_psicometrica as M
import auditoria_extensoes as X

_SELF = os.path.abspath(__file__)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resumo(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if x.size == 0:
        return None
    return {"R": int(x.size), "media": float(x.mean()), "dp": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "mcse_media": float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0,
            "mediana": float(np.median(x)), "q05": float(np.percentile(x, 5)),
            "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)),
            "q95": float(np.percentile(x, 95)), "min": float(x.min()), "max": float(x.max())}


def prop(x):
    x = np.asarray(x, dtype=float)
    p = float(x.mean())
    return {"R": int(x.size), "taxa": p, "mcse": float(np.sqrt(p * (1 - p) / x.size))}


def auc(pos, neg):
    """P(valor em pos > valor em neg) + 0,5·empates (AUC de Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (pos.size * neg.size))


# ---------------------------------------------------------------------------
# M1: estabilidade e associação externa nas réplicas ADEMP
# ---------------------------------------------------------------------------
def tarefa_m1(args):
    scen, seed = args
    im, cm = M.build_item_metadata()
    data = M.generate_scenario_data(scen, im, cm, n=M.N_SAMPLES, seed=seed)
    _, dims_raw = M.recode_and_aggregate(data["df_raw"], im)
    Z, _, _ = M.zscore_fit_transform(dims_raw.to_numpy(dtype=np.float64))
    lab, _, _ = M.kmeans_pp(Z, k=2, n_init=M.N_INIT_UNIFIED, seed=seed)
    boot = M.bootstrap_stability_inbag_oob(dims_raw, lab, k=2, n_boot=M.N_BOOT,
                                           n_init=M.N_INIT_UNIFIED, seed=seed + 40000)
    y = M.compute_dass_dims(data["df_crit"], cm)["DASS_Total"].to_numpy(dtype=np.float64)
    g0, g1 = y[lab == 0], y[lab == 1]
    u, p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
    rrb = float(2.0 * u / (len(g0) * len(g1)) - 1.0)
    tl = data["true_labels"]
    ari_gt = M.adjusted_rand_score_exact(tl, lab) if len(np.unique(tl)) > 1 else None
    return {"cenario": scen, "seed": seed,
            "ari_inbag_mean": boot["ari_inbag_mean"], "ari_oob_mean": boot["ari_oob_mean"],
            "ari_inbag_median": boot["ari_inbag_median"], "ari_oob_median": boot["ari_oob_median"],
            "r_rb": rrb, "abs_r_rb": abs(rrb), "p_mw": float(p), "n_menor": int(min(len(g0), len(g1))),
            "ari_k2_vs_gt": None if ari_gt is None else float(ari_gt)}


def bloco_m1(cfg, W):
    tarefas = []
    for s_idx, scen in enumerate(("A", "B", "C", "D")):
        tarefas += [(scen, M.RANDOM_STATE + 1000 * (s_idx + 1) + r) for r in range(cfg["R"])]
    brutos = X.executar(tarefa_m1, tarefas, W, "M1")
    res = {}
    por = {s: [b for b in brutos if b["cenario"] == s] for s in "ABCD"}
    for s, bs in por.items():
        res[s] = {k: resumo([b[k] for b in bs]) for k in ("ari_inbag_mean", "ari_oob_mean", "r_rb", "abs_r_rb", "ari_k2_vs_gt")}
        res[s]["prop_p_mw_lt_05"] = prop([b["p_mw"] < 0.05 for b in bs])
        for lim in (0.75, 0.85, 0.90):
            res[s][f"prop_oob_ge_{lim:g}"] = prop([b["ari_oob_mean"] >= lim for b in bs])
    disc = {}
    for alvo in ("B", "C"):
        for ref in ("A", "D"):
            for k in ("ari_oob_mean", "ari_inbag_mean", "abs_r_rb"):
                disc[f"{alvo}_vs_{ref}_{k}"] = auc([b[k] for b in por[alvo]], [b[k] for b in por[ref]])
    res["auc_discriminacao"] = disc
    return brutos, res


# ---------------------------------------------------------------------------
# M6: Estágio 2 replicado (função original run_perturbations)
# ---------------------------------------------------------------------------
def _res_minimo(scen, seed, im, cm):
    data = M.generate_scenario_data(scen, im, cm, n=M.N_SAMPLES, seed=seed)
    df_rec, dims_raw = M.recode_and_aggregate(data["df_raw"], im)
    Z, mu, sd = M.zscore_fit_transform(dims_raw.to_numpy(dtype=np.float64))
    lab2, cen2, _ = M.kmeans_pp(Z, k=2, n_init=M.N_INIT_UNIFIED, seed=seed)
    return {"df_raw": data["df_raw"], "df_rec": df_rec, "dims_raw": dims_raw,
            "dass": M.compute_dass_dims(data["df_crit"], cm), "true_labels": data["true_labels"],
            "Z": Z, "sd_z": sd, "labels_km2": lab2, "centers_km2": cen2}


def tarefa_m6(args):
    seed, = args
    im, cm = M.build_item_metadata()
    original = M.RANDOM_STATE
    M.RANDOM_STATE = seed       # run_perturbations deriva todas as suas sementes de RANDOM_STATE
    try:
        res_b = _res_minimo("B", seed, im, cm)
        out = M.run_perturbations(None, res_b, im)
    finally:
        M.RANDOM_STATE = original
    mar = out["mar"]
    rev = out["reverse_coding_error"]
    reg = {"seed": seed, **{"mar_" + k: v for k, v in mar.items()},
           "rev_ari_clean_vs_buggy_k2": rev["ari_clean_vs_buggy_k2"]}
    for it, v in rev["items"].items():
        for k, val in v.items():
            if k != "dim":
                reg[f"rev_{it}_{k}"] = val
    return reg


def bloco_m6(cfg, W):
    seeds = [M.RANDOM_STATE] + [M.RANDOM_STATE + 2000 + r for r in range(cfg["R"])]
    brutos = X.executar(tarefa_m6, [(s,) for s in seeds], W, "M6")
    ilustr, reps = brutos[0], brutos[1:]
    res = {"ilustrativo_semente_42": ilustr}
    for k in reps[0]:
        if k != "seed" and isinstance(reps[0][k], (int, float)):
            res[k] = resumo([b[k] for b in reps])
    m = lambda k: np.array([b[k] for b in reps])
    res["vies_erq_sup_listwise"] = resumo(m("mar_erq_sup_listwise_mean") - m("mar_erq_sup_true_mean"))
    res["vies_erq_sup_mice"] = resumo(m("mar_erq_sup_mice_mean") - m("mar_erq_sup_true_mean"))
    res["vies_erq_rea_listwise"] = resumo(m("mar_erq_rea_listwise_mean") - m("mar_erq_rea_true_mean"))
    res["vies_erq_rea_mice"] = resumo(m("mar_erq_rea_mice_mean") - m("mar_erq_rea_true_mean"))
    res["prop_mice_reduz_vies_sup"] = prop(np.abs(m("mar_erq_sup_mice_mean") - m("mar_erq_sup_true_mean"))
                                           < np.abs(m("mar_erq_sup_listwise_mean") - m("mar_erq_sup_true_mean")))
    res["prop_mice_reduz_vies_rea"] = prop(np.abs(m("mar_erq_rea_mice_mean") - m("mar_erq_rea_true_mean"))
                                           < np.abs(m("mar_erq_rea_listwise_mean") - m("mar_erq_rea_true_mean")))
    for it in ("LESS_3", "DERS_7"):
        res[f"prop_item_rest_negativo_{it}"] = prop(m(f"rev_{it}_r_item_rest_buggy") < 0)
        res[f"prop_shap_inverte_sinal_{it}"] = prop(np.sign(m(f"rev_{it}_r_raw_shap_buggy"))
                                                    != np.sign(m(f"rev_{it}_r_raw_shap_clean")))
    return brutos, res


# ---------------------------------------------------------------------------
# M9: Tabela 7 com K = 3 (banco ilustrativo de B)
# ---------------------------------------------------------------------------
def bloco_m9(cfg, W):
    im, cm = M.build_item_metadata()
    res = M.run_scenario_audit("B", im, cm)
    Z, ids = res["Z"], res["df_raw"]["id_registro"].to_numpy()
    dass = res["dass"]["DASS_Total"].to_numpy()
    tl = res["true_labels"]
    # K = 2: reproduz a Tabela 7 publicada (paridade)
    ex = M.exact_kmeans_margin_decomposition(Z, res["centers_km2"], res["df_rec"], im, res["sd_z"])
    casos_k2 = M.extract_edge_cases(res, {"_arrays": {"m_x": ex["m_x"]}})
    # K = 3
    lab3, cen3 = res["labels_km3"], res["centers_km3"]
    s3 = M.silhouette_samples_exact(Z, lab3)
    d2 = ((Z[:, None, :] - cen3[None, :, :]) ** 2).sum(-1)
    d2s = np.sort(d2, axis=1)
    m3 = d2s[:, 1] - d2s[:, 0]          # margem até o 2º centro mais próximo (≥ 0)
    segundo = np.argsort(d2, axis=1)[:, 1]
    boot3 = M.bootstrap_stability_inbag_oob(res["dims_raw"], lab3, k=3, n_boot=M.N_BOOT,
                                            n_init=M.N_INIT_UNIFIED, seed=M.RANDOM_STATE)
    flip3 = boot3["oob_flip_rate"]
    media_cl = {c: float(dass[lab3 == c].mean()) for c in range(3)}
    alto, baixo = max(media_cl, key=media_cl.get), min(media_cl, key=media_cl.get)
    n = len(lab3)
    taken = np.zeros(n, bool)

    def pick(score, mask, modo):
        cand = np.where(mask & ~taken)[0]
        j = cand[np.argmin(score[cand])] if modo == "min" else cand[np.argmax(score[cand])]
        taken[j] = True
        return int(j)

    i_front = pick(m3, np.ones(n, bool), "min")
    i_hi = pick(dass, lab3 == alto, "min")
    i_lo = pick(dass, lab3 == baixo, "max")
    i_inst = pick(flip3, np.ones(n, bool), "max")

    def ficha(j, perfil):
        return {"perfil": perfil, "id_registro": int(ids[j]), "classe_verdadeira": int(tl[j]),
                "cluster_km2": int(res["labels_km2"][j]), "cluster_km3": int(lab3[j]),
                "segundo_centro_km3": int(segundo[j]), "dass_total": float(dass[j]),
                "silhueta_k3": float(s3[j]), "margem_k3": float(m3[j]), "troca_oob_k3": float(flip3[j])}

    casos_k3 = [ficha(i_hi, f"Discordância (cluster de DASS mais alta / critério baixo)"),
                ficha(i_lo, f"Discordância (cluster de DASS mais baixa / critério alto)"),
                ficha(i_front, "Fronteira geométrica (menor margem K = 3)"),
                ficha(i_inst, "Instável em bootstrap OOB (K = 3)")]
    pos = {int(v): i for i, v in enumerate(ids)}
    k2_em_k3 = [{**ficha(pos[c["id_registro"]], c["profile"]),
                 "silhueta_k2": c["silhouette_i"], "margem_k2": c["margin_m_x"], "troca_oob_k2": c["oob_flip_rate"]}
                for c in casos_k2]
    tab = {f"verdadeira_{t}": {f"km2_{a}": int(np.sum((tl == t) & (res["labels_km2"] == a))) for a in range(2)}
           for t in range(3)}
    tab3 = {f"verdadeira_{t}": {f"km3_{a}": int(np.sum((tl == t) & (lab3 == a))) for a in range(3)} for t in range(3)}
    dass_cl = {f"verdadeira_{t}": float(dass[tl == t].mean()) for t in range(3)}
    resumo_m9 = {"casos_k2_reproduzidos": casos_k2, "casos_k3": casos_k3, "casos_k2_vistos_em_k3": k2_em_k3,
                 "media_dass_por_cluster_k3": media_cl, "media_dass_por_classe_verdadeira": dass_cl,
                 "tabela_classe_x_km2": tab, "tabela_classe_x_km3": tab3,
                 "ari_k3_vs_gt": float(M.adjusted_rand_score_exact(tl, lab3)),
                 "ari_k2_vs_gt": float(M.adjusted_rand_score_exact(tl, res["labels_km2"])),
                 "boot_k3": {k: v for k, v in boot3.items() if k != "oob_flip_rate"}}
    return [], resumo_m9


# ---------------------------------------------------------------------------
# M10: CCFI refeito + separação dos indicadores do MAMBAC
# ---------------------------------------------------------------------------
def _d_cohen(a, b):
    sp = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return float((a.mean() - b.mean()) / sp)


def _r_intra(Xg):
    R = np.corrcoef(Xg, rowvar=False)
    return float(R[np.triu_indices_from(R, 1)].mean())


def tarefa_m10(args):
    cen, n, seed, n_comp = args
    r = X.tarefa_ccfi(args)                       # mesma função e semente da Tabela S7
    d = X.gerar(cen, n, np.random.default_rng(seed))   # mesmo banco (o gerador é o primeiro a usar o rng)
    Xc = X.compostos(d["dims"])
    Zx, _, _ = X.zscore_fit_transform(Xc)
    lab = X.KMeans(2, n_init=X.N_INIT, random_state=seed).fit(Zx).labels_
    tot = Zx.sum(axis=1)
    alto = int(np.argmax([tot[lab == c].mean() for c in (0, 1)]))
    tax = lab == alto
    out = {"cenario": cen, "seed": seed, **r,
           "d_km": [_d_cohen(Xc[tax, j], Xc[~tax, j]) for j in range(4)],
           "r_intra_km_taxon": _r_intra(Xc[tax]), "r_intra_km_complemento": _r_intra(Xc[~tax]),
           "r_total": _r_intra(Xc)}
    if d["classes"] is not None:
        cl = d["classes"]
        medias = [tot[cl == c].mean() for c in np.unique(cl)]
        t_true = cl == np.unique(cl)[int(np.argmax(medias))]
        out["d_verdadeiro"] = [_d_cohen(Xc[t_true, j], Xc[~t_true, j]) for j in range(4)]
        out["r_intra_verd_taxon"] = _r_intra(Xc[t_true])
        out["r_intra_verd_complemento"] = _r_intra(Xc[~t_true])
    return out


def bloco_m10(cfg, W):
    tarefas = []
    for i, cen in enumerate(("A", "B", "D", "E")):
        tarefas += [(cen, 300, 830000 + 10000 * i + r, cfg["n_comp_ccfi"]) for r in range(cfg["R_ccfi"])]
    brutos = X.executar(tarefa_m10, tarefas, W, "M10")
    nomes = ["LESS", "DERS", "ERQ_Sup", "ERQ_Rea_inv"]
    res = {}
    for cen in ("A", "B", "D", "E"):
        bs = [b for b in brutos if b["cenario"] == cen]
        cc = [b["ccfi"] for b in bs]
        o = {"ccfi": resumo(cc), "prop_categorico": prop([c > 0.55 for c in cc]),
             "prop_ambiguo": prop([0.45 <= c <= 0.55 for c in cc]),
             "prop_dimensional": prop([c < 0.45 for c in cc]), "taxa_base": resumo([b["P"] for b in bs])}
        o["d_km"] = {nm: resumo([b["d_km"][j] for b in bs]) for j, nm in enumerate(nomes)}
        o["prop_todos_d_km_ge_1_25"] = prop([min(b["d_km"]) >= 1.25 for b in bs])
        for k in ("r_intra_km_taxon", "r_intra_km_complemento", "r_total"):
            o[k] = resumo([b[k] for b in bs])
        if "d_verdadeiro" in bs[0]:
            o["d_verdadeiro"] = {nm: resumo([b["d_verdadeiro"][j] for b in bs]) for j, nm in enumerate(nomes)}
            o["prop_todos_d_verd_ge_1_25"] = prop([min(b["d_verdadeiro"]) >= 1.25 for b in bs])
            o["r_intra_verd_taxon"] = resumo([b["r_intra_verd_taxon"] for b in bs])
            o["r_intra_verd_complemento"] = resumo([b["r_intra_verd_complemento"] for b in bs])
        res[cen] = o
    return brutos, res


# ---------------------------------------------------------------------------
# C4: poder ajustado ao tamanho na grade de separação
# ---------------------------------------------------------------------------
NULOS = ("gauss", "copula_spearman", "copula_rk")


def tarefa_c4(args):
    r = X.tarefa_nulos(args)
    return {"sep": args[4], "seed": args[2], **{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                                for k, v in r.items()}}


def bloco_c4(cfg, W):
    grupos = [(0.0, [("SEP", 300, 900000 + r, cfg["B"], 0.0) for r in range(cfg["R_nulo"])])]
    for i, s in enumerate(cfg["grade_delta"]):           # mesmas sementes de bloco_separacao (Tabela 10)
        grupos.append((s, [("SEP", 300, 750000 + 10000 * i + r, cfg["B"], s) for r in range(cfg["R_sep"])]))
    brutos = []
    for s, tarefas in grupos:                             # checkpoint por Δ (retomável)
        ck = os.path.join(cfg["_out"], f"c4_parcial_delta_{s:g}.json")
        if os.path.exists(ck):
            parte = json.load(open(ck, encoding="utf-8"))
            print(f"  [C4 Δ={s:g}] retomado do checkpoint", flush=True)
        else:
            parte = X.executar(tarefa_c4, tarefas, W, f"C4 Δ={s:g}")
            with open(ck, "w", encoding="utf-8") as f:
                json.dump(parte, f, default=float)
        brutos += parte
    deltas = [0.0] + list(cfg["grade_delta"])
    por = {s: [b for b in brutos if b["sep"] == s] for s in deltas}
    res = {"nominal": {}, "ajustado": {}, "curvas": {}}
    alfas = [0.01, 0.025, 0.05, 0.10, 0.20]
    for nulo in NULOS:
        p0 = np.array([b["p_" + nulo] for b in por[0.0]])
        # maior limiar t (entre os p-valores possíveis) com P(p ≤ t | Δ = 0) ≤ 5%
        grade_p = np.unique(np.concatenate([p0, [(1 + c) / (cfg["B"] + 1) for c in range(cfg["B"] + 1)]]))
        ok = [t for t in grade_p if np.mean(p0 <= t) <= 0.05]
        t_adj = float(max(ok)) if ok else 0.0
        res["ajustado"][nulo] = {"limiar_p": t_adj, "tamanho_obtido": float(np.mean(p0 <= t_adj))}
        for s in deltas:
            p = np.array([b["p_" + nulo] for b in por[s]])
            res["nominal"].setdefault(f"delta_{s:g}", {})[nulo] = prop(p < 0.05)
            res["ajustado"].setdefault(f"delta_{s:g}", {})[nulo] = prop(p <= t_adj)
        # curva poder × Erro Tipo I: para cada α nominal, (tamanho empírico em Δ = 0, poder em cada Δ)
        res["curvas"][nulo] = {f"alfa_{a:g}": {"tipo1_delta0": float(np.mean(p0 < a)),
                                                **{f"poder_delta_{s:g}": float(np.mean(np.array([b["p_" + nulo] for b in por[s]]) < a))
                                                   for s in cfg["grade_delta"]}} for a in alfas}
    for s in deltas:
        bs = por[s]
        res["nominal"][f"delta_{s:g}"]["gmm_tied_k_maior_1"] = prop([b["gmm_tied_k"] > 1 for b in bs])
        res["nominal"][f"delta_{s:g}"]["ari_kmeans"] = resumo([b["ari_kmeans"] for b in bs])
        res["nominal"][f"delta_{s:g}"]["mahalanobis_22d"] = resumo([b["mahalanobis_22d"] for b in bs])
    return brutos, res


# ---------------------------------------------------------------------------
# Forma das marginais (subsídio para o critério de escolha do nulo)
# ---------------------------------------------------------------------------
def tarefa_forma(args):
    gerador, cen, seed = args
    X.GERADOR = gerador
    d = X.gerar(cen, 300, np.random.default_rng(seed))
    D = d["dims"]
    sk = stats.skew(D, axis=0)
    ku = stats.kurtosis(D, axis=0)     # excesso de curtose (normal = 0)
    return {"gerador": gerador, "cenario": cen, "seed": seed,
            "skew_med_abs": float(np.mean(np.abs(sk))), "skew_max_abs": float(np.max(np.abs(sk))),
            "kurt_media": float(np.mean(ku)), "kurt_min": float(np.min(ku)), "kurt_max": float(np.max(ku))}


def bloco_forma(cfg, W):
    tarefas = []
    for i, cen in enumerate(("A", "D")):
        for g in ("extensao", "principal"):
            tarefas += [(g, cen, 710000 + 10000 * i + r) for r in range(cfg["R_forma"])]
    for i, cen in enumerate(("A2", "D2")):
        tarefas += [("extensao", cen, 730000 + 10000 * i + r) for r in range(cfg["R_forma"])]
    tarefas += [("extensao", "SEP", 750000 + 10000 * 4 + r) for r in range(cfg["R_forma"])]   # Δ = 3
    brutos = X.executar(tarefa_forma, tarefas, W, "forma")
    res = {}
    for b in brutos:
        res.setdefault(f"{b['gerador']}_{b['cenario']}", []).append(b)
    return brutos, {k: {m: resumo([b[m] for b in v]) for m in ("skew_med_abs", "skew_max_abs", "kurt_media", "kurt_min", "kurt_max")}
                    for k, v in res.items()}


# ---------------------------------------------------------------------------
# M4: RF classificador sobre rótulos rígidos; decomposição exata para GMM tied e full
# ---------------------------------------------------------------------------
def _shapley_quadratica(X, Q, b, ref):
    """Shapley intervencional exato de f(x) = x'Qx + b'x + c (Q simétrica), referência = linhas de `ref`.
    Linear: b_i(x_i - m_i). Quadrático: Q_ii(x_i^2 - E x_i^2). Interação 2Q_ij x_i x_j (jogo de 2 jogadores):
    cada variável recebe Q_ij[x_i x_j - m_i x_j + x_i m_j - E(x_i x_j)]."""
    m = ref.mean(0)
    m2 = (ref ** 2).mean(0)
    Exx = ref.T @ ref / ref.shape[0]
    Qo = Q - np.diag(np.diag(Q))
    Qx = X @ Qo
    return (b[None, :] * (X - m[None, :]) + np.diag(Q)[None, :] * (X ** 2 - m2[None, :])
            + (X - m[None, :]) * Qx + X * (Qo @ m)[None, :] - (Qo * Exx).sum(1)[None, :])


def _quad(X, Q, b):
    return np.einsum("ij,jk,ik->i", X, Q, X) + X @ b


def _gmm_logodds(Z, cov, seed):
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(2, covariance_type=cov, n_init=M.N_INIT_UNIFIED, max_iter=300, tol=1e-4,
                         reg_covar=1e-5, random_state=seed).fit(Z)
    p = Z.shape[1]
    covs = [gm.covariances_] * 2 if cov == "tied" else list(gm.covariances_)
    P = [np.linalg.inv(c) for c in covs]
    mu = gm.means_
    ld = [np.linalg.slogdet(c)[1] for c in covs]
    Q = -0.5 * (P[1] - P[0])
    b = P[1] @ mu[1] - P[0] @ mu[0]
    c = (-0.5 * mu[1] @ P[1] @ mu[1] + 0.5 * mu[0] @ P[0] @ mu[0] - 0.5 * ld[1] + 0.5 * ld[0]
         + np.log(gm.weights_[1]) - np.log(gm.weights_[0]))
    f = np.einsum("ij,jk,ik->i", Z, Q, Z) + Z @ b + c
    lp = gm.predict_proba(Z)
    ref_f = np.log(lp[:, 1] + 1e-300) - np.log(lp[:, 0] + 1e-300)
    ok = np.abs(f - ref_f)[np.abs(ref_f) < 30]
    return f, Q, b, float(ok.max()) if ok.size else 0.0


def _avaliar_substitutos(Z, alvo, rotulo, phi_full, phi_bg, bg_idx, seed, regressor=True):
    """RF (n=80, prof. 5, folha 5) sobre `alvo` contínuo (regressor) ou sobre o rótulo 0/1 (classificador
    probabilístico: árvore de regressão em 0/1 = critério de Gini; folha = proporção)."""
    y = alvo if regressor else rotulo.astype(float)
    n = Z.shape[0]
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(perm, 5)
    oof = np.zeros(n)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        rf_f = M.ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5, seed=seed + fi)
        rf_f.fit(Z[tr], y[tr])
        oof[te] = rf_f.predict(Z[te])
    rf = M.ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5, seed=seed)
    rf.fit(Z, y)
    phi_pd, _, _ = M.compute_treeshap(rf, Z, mode="tree_path_dependent")
    phi_iv, _, _ = M.compute_treeshap(rf, Z, X_bg=Z[bg_idx], mode="interventional")
    out = {}
    if regressor:
        out["fidelidade_r2_cv5"] = float(1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
    else:
        out["fidelidade_acuracia_cv5"] = float(np.mean((oof >= 0.5) == rotulo))
        out["fidelidade_auc_cv5"] = float(M.auc_roc_exact(rotulo, oof))
    for nome, ph, ref in (("path_dependent", phi_pd, phi_full), ("interventional_bg60", phi_iv, phi_bg)):
        for k, v in M._alignment_metrics(ref, ph).items():
            if k != "mae" or regressor:          # MAE só é comparável na mesma escala (regressor)
                out[f"{nome}.{k}"] = v
    return out


def tarefa_m4(args):
    scen, seed = args
    im, cm = M.build_item_metadata()
    d = M.generate_scenario_data(scen, im, cm, n=M.N_SAMPLES, seed=seed)
    df_rec, dims_raw = M.recode_and_aggregate(d["df_raw"], im)
    Z, _, sd = M.zscore_fit_transform(dims_raw.to_numpy(dtype=np.float64))
    _, centers, _ = M.kmeans_pp(Z, k=2, n_init=M.N_INIT_UNIFIED, seed=seed + 20000)   # = Estágio 5 publicado
    n = Z.shape[0]
    bg_idx = np.sort(np.random.default_rng(M.RANDOM_STATE).choice(n, size=60, replace=False))
    out = {"cenario": scen, "seed": seed}
    # K-Means: margem exata; substituto = RF classificador sobre o rótulo rígido
    ex_f = M.exact_kmeans_margin_decomposition(Z, centers, df_rec, im, sd, ref_idx=None)
    ex_b = M.exact_kmeans_margin_decomposition(Z, centers, df_rec, im, sd, ref_idx=bg_idx)
    lab = (ex_f["m_x"] > 0).astype(int)
    for k, v in _avaliar_substitutos(Z, ex_f["m_x"], lab, ex_f["phi_dim"], ex_b["phi_dim"], bg_idx,
                                     M.RANDOM_STATE + 40, regressor=False).items():
        out[f"km_classificador.{k}"] = v
    # GMM tied e full: log-razão das posteriores, decomposição exata (Shapley intervencional da quadrática)
    for cov in ("tied", "full"):
        f, Q, b, err_f = _gmm_logodds(Z, cov, seed + 30002)
        phi_f = _shapley_quadratica(Z, Q, b, Z)
        phi_b = _shapley_quadratica(Z, Q, b, Z[bg_idx])
        g = _quad(Z, Q, b)                     # f sem a constante
        err_add = float(max(np.max(np.abs(phi_f.sum(1) - (g - g.mean()))),
                            np.max(np.abs(phi_b.sum(1) - (g - _quad(Z[bg_idx], Q, b).mean())))))
        out[f"gmm_{cov}.erro_logodds_vs_sklearn"] = err_f
        out[f"gmm_{cov}.erro_aditividade_exata"] = err_add
        lab_g = (f > 0).astype(int)
        out[f"gmm_{cov}.prop_classe1"] = float(lab_g.mean())
        out[f"gmm_{cov}.ari_vs_kmeans"] = float(M.adjusted_rand_score_exact(lab, lab_g))
        if 0 < lab_g.sum() < n:
            for tipo, reg in (("regressor", True), ("classificador", False)):
                for k, v in _avaliar_substitutos(Z, f, lab_g, phi_f, phi_b, bg_idx,
                                                 M.RANDOM_STATE + (50 if cov == "tied" else 60) + (0 if reg else 5),
                                                 regressor=reg).items():
                    out[f"gmm_{cov}_{tipo}.{k}"] = v
    return out


def bloco_m4(cfg, W):
    tarefas = []
    for s_idx, scen in enumerate(("A", "B", "C", "D")):     # mesmas sementes do Estágio 5 multi-réplica
        tarefas += [(scen, 300000 + 1000 * s_idx + r) for r in range(cfg["R"])]
    brutos = X.executar(tarefa_m4, tarefas, W, "M4")
    res = {}
    for scen in "ABCD":
        bs = [b for b in brutos if b["cenario"] == scen]
        chaves = sorted({k for b in bs for k in b if k not in ("cenario", "seed")})
        res[scen] = {k: resumo([b.get(k) for b in bs]) for k in chaves}
    return brutos, res


# ---------------------------------------------------------------------------
# C2: características operacionais da regra de decisão integrada (Seção 4.1)
# Operacionalização aprovada pelo autor em 06/12/2026:
#  (1) Estágio 1 tido como atendido (sem triagem automática; F_A/F_B entram sem triagem);
#  (2) nulo escolhido pela forma: |assimetria| média > 0,5 ou excesso de curtose médio < −0,5 → cópula R&K;
#      senão, nulo gaussiano; rejeição se p < 0,05;
#  (3) outra família: GMM-BIC tied com K > 1 OU CCFI > 0,55 (mistura fatorial não implementada).
# Gabarito: A, A2, D, D2, F_A e Δ = 0 dimensionais; B, C, E e F_B categóricos; grade de Δ como curva.
# Gerador da extensão em todos os cenários (A e D usam as sementes do bloco tipo1; A2 e D2, as do multifator).
# ---------------------------------------------------------------------------
LIM_SKEW, LIM_KURT = 0.5, -0.5


def _forma(D):
    return float(np.mean(np.abs(stats.skew(D, axis=0)))), float(np.mean(stats.kurtosis(D, axis=0)))


def _ccfi_dados(dims, rng, seed, n_comp):
    """Mesmo cálculo de auditoria_extensoes.tarefa_ccfi, a partir de um banco já gerado."""
    Xc = X.compostos(dims)
    n = Xc.shape[0]
    curva_obs = X.mambac(Xc, rng)
    R_dim = X.rk_correlacao_intermediaria(Xc, rng, n_pop=10000)[0]
    Zx, _, _ = X.zscore_fit_transform(Xc)
    lab = X.KMeans(2, n_init=X.N_INIT, random_state=seed).fit(Zx).labels_
    tot = Zx.sum(axis=1)
    alto = int(np.argmax([tot[lab == c].mean() for c in (0, 1)]))
    n_tax = int(round(float(np.mean(lab == alto)) * n))
    ordem = np.argsort(-tot)
    tax, comp = Xc[ordem[:n_tax]], Xc[ordem[n_tax:]]
    if min(n_tax, n - n_tax) < 10:
        return 0.0
    R_t = X.rk_correlacao_intermediaria(tax, rng, n_pop=5000)[0]
    R_c = X.rk_correlacao_intermediaria(comp, rng, n_pop=5000)[0]
    c_dim, c_cat = [], []
    for _ in range(n_comp):
        c_dim.append(X.mambac(X._gerar_rk(Xc, n, rng, R_dim), rng, n_rep=2))
        Xk = np.vstack([X._gerar_rk(tax, n_tax, rng, R_t), X._gerar_rk(comp, n - n_tax, rng, R_c)])
        c_cat.append(X.mambac(Xk, rng, n_rep=2))
    rd = float(np.sqrt(np.mean((curva_obs - np.mean(c_dim, 0)) ** 2)))
    rc = float(np.sqrt(np.mean((curva_obs - np.mean(c_cat, 0)) ** 2)))
    return rd / (rd + rc)


def _contaminar(X_items, seed, frac=0.05):
    rng_c = np.random.default_rng(seed + 99991)
    n = X_items.shape[0]
    idx = rng_c.choice(n, size=max(1, int(round(frac * n))), replace=False)
    Xi = X_items.copy()
    Xi[idx] = X.ITEM_LO[None, :] + rng_c.integers(0, X.ITEM_K[None, :], size=(idx.size, X.N_ITEM))
    return Xi


def _regra(r):
    usa_rk = (r["skew_med_abs"] > LIM_SKEW) or (r["kurt_media"] < LIM_KURT)
    p = r["p_copula_rk"] if usa_rk else r["p_gauss"]
    c2 = p < 0.05
    c3 = (r["gmm_tied_k"] > 1) or (r["ccfi"] > 0.55)
    return {"nulo_rk": int(usa_rk), "cond2": int(c2), "cond3": int(c3), "categorico": int(c2 and c3),
            "so_cond2": int(c2), "rk_sempre": int((r["p_copula_rk"] < 0.05) and c3),
            "gauss_sempre": int((r["p_gauss"] < 0.05) and c3)}


def tarefa_c2(args):
    cen, seed, B, n_comp = args
    rng = np.random.default_rng(seed)
    base = {"F_A": "A", "F_B": "B"}.get(cen, cen)
    d = X.gerar(base, 300, rng)
    dims = d["dims"] if cen == base else X.dims_de_itens(_contaminar(d["X_items"], seed))
    r = {"cenario": cen, "seed": seed}
    r.update(X.testes_nulos(dims, B, seed))
    Z, _, _ = X.zscore_fit_transform(dims)
    r["gmm_tied_k"] = X.gmm_bic_k(Z, "tied", seed)
    r["skew_med_abs"], r["kurt_media"] = _forma(dims)
    r["ccfi"] = _ccfi_dados(dims, np.random.default_rng(seed + 123457), seed, n_comp)
    r.update(_regra(r))
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}


def tarefa_c2_grade(args):
    """Bancos da grade de separação (mesmas sementes do C4): forma e CCFI; p-valores e GMM vêm do C4."""
    sep, seed, n_comp = args
    d = X.gerar("SEP", 300, np.random.default_rng(seed), sep=sep)
    sk, ku = _forma(d["dims"])
    return {"sep": sep, "seed": seed, "skew_med_abs": sk, "kurt_media": ku,
            "ccfi": _ccfi_dados(d["dims"], np.random.default_rng(seed + 123457), seed, n_comp)}


CATEGORICOS = {"B", "C", "E", "F_B"}
SEMENTES_C2 = {"A": 710000, "D": 720000, "A2": 730000, "D2": 740000,
               "B": 1020000, "C": 1030000, "E": 1040000, "F_A": 1050000, "F_B": 1060000}


def bloco_c2(cfg, W):
    tarefas = [(c, b + r, cfg["B"], cfg["n_comp_ccfi"]) for c, b in SEMENTES_C2.items() for r in range(cfg["R_c2"])]
    brutos = X.executar(tarefa_c2, tarefas, W, "C2")
    res = {"operacionalizacao": {"lim_skew": LIM_SKEW, "lim_kurt": LIM_KURT, "alfa": 0.05, "ccfi": 0.55,
                                 "outra_familia": "GMM-BIC tied K>1 ou CCFI>0,55", "categoricos": sorted(CATEGORICOS)},
           "por_cenario": {}}
    for c in SEMENTES_C2:
        bs = [b for b in brutos if b["cenario"] == c]
        o = {k: prop([b[k] for b in bs]) for k in ("categorico", "cond2", "cond3", "nulo_rk", "rk_sempre", "gauss_sempre")}
        o["ccfi_gt_055"] = prop([b["ccfi"] > 0.55 for b in bs])
        o["gmm_tied_k_maior_1"] = prop([b["gmm_tied_k"] > 1 for b in bs])
        o["skew_med_abs"] = resumo([b["skew_med_abs"] for b in bs])
        o["kurt_media"] = resumo([b["kurt_media"] for b in bs])
        o["verdade"] = "categorico" if c in CATEGORICOS else "dimensional"
        res["por_cenario"][c] = o
    cat = [b for b in brutos if b["cenario"] in CATEGORICOS]
    dim = [b for b in brutos if b["cenario"] not in CATEGORICOS]
    for nome in ("categorico", "so_cond2", "rk_sempre", "gauss_sempre"):
        res[f"sensibilidade_{nome}"] = prop([b[nome] for b in cat])
        res[f"especificidade_{nome}"] = prop([1 - b[nome] for b in dim])
    # grade de separação: p-valores e GMM do C4 + forma e CCFI calculados aqui
    c4 = json.load(open(os.path.join(cfg["_out"], "brutos_c4.json"), encoding="utf-8"))
    tg = [(b["sep"], b["seed"], cfg["n_comp_ccfi"]) for b in c4]
    extra = X.executar(tarefa_c2_grade, tg, W, "C2 grade")
    grade = {}
    for b, e in zip(c4, extra):
        assert b["seed"] == e["seed"]
        r = {**b, **e}
        r.update(_regra(r))
        grade.setdefault(f"delta_{b['sep']:g}", []).append(r)
    res["grade_delta"] = {k: {"categorico": prop([r["categorico"] for r in v]), "cond2": prop([r["cond2"] for r in v]),
                              "cond3": prop([r["cond3"] for r in v]), "nulo_rk": prop([r["nulo_rk"] for r in v]),
                              "ccfi_gt_055": prop([r["ccfi"] > 0.55 for r in v])} for k, v in grade.items()}
    return brutos + [r for v in grade.values() for r in v], res


# ---------------------------------------------------------------------------
# M3: HistGradientBoosting sintonizado por CV aninhada (Estágio 4 multi-réplica, mesmas sementes)
# Substitui só _hgb_predict (hiperparâmetros fixos) por uma busca aleatória com orçamento fixo:
# 12 combinações sorteadas uma única vez (semente 2026), CV interna de 3 folds no treino do fold externo,
# critério EQM (regressão) ou log-loss (classificação); depois reajusta no treino inteiro.
# Os demais comparadores são os da release; servem de checagem de paridade com stage4_multireplica.
# ---------------------------------------------------------------------------
def _grade_hgb():
    import itertools
    todas = list(itertools.product([0.03, 0.1], [2, 3, None], [10, 20, 40], [0.0, 1.0], [100, 300]))
    idx = np.random.default_rng(2026).choice(len(todas), 12, replace=False)
    return [dict(learning_rate=a, max_depth=b, min_samples_leaf=c, l2_regularization=d, max_iter=e,
                 early_stopping=False) for a, b, c, d, e in (todas[i] for i in sorted(idx))]


GRADE_HGB = _grade_hgb()


def _hgb_sintonizado(Xtr, ytr, Xte, task, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor as HR, HistGradientBoostingClassifier as HC
    n = Xtr.shape[0]
    folds = np.array_split(np.random.default_rng(seed).permutation(n), 3)
    melhor, escolha = np.inf, GRADE_HGB[0]
    for prm in GRADE_HGB:
        perda = 0.0
        for fi in range(3):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(3) if j != fi])
            if task == "reg":
                m = HR(random_state=seed, **prm).fit(Xtr[tr], ytr[tr])
                perda += float(np.mean((m.predict(Xtr[te]) - ytr[te]) ** 2))
            else:
                yt = ytr.astype(int)
                if len(np.unique(yt[tr])) < 2:
                    continue
                m = HC(random_state=seed, **prm).fit(Xtr[tr], yt[tr])
                pr = np.clip(m.predict_proba(Xtr[te])[:, 1], 1e-6, 1 - 1e-6)
                perda += float(-np.mean(yt[te] * np.log(pr) + (1 - yt[te]) * np.log(1 - pr)))
        if perda < melhor:
            melhor, escolha = perda, prm
    if task == "reg":
        return HR(random_state=seed, **escolha).fit(Xtr, ytr).predict(Xte).astype(np.float64)
    return HC(random_state=seed, **escolha).fit(Xtr, ytr.astype(int)).predict_proba(Xte)[:, 1].astype(np.float64)


def tarefa_m3(args):
    seed, = args
    M._hgb_predict = _hgb_sintonizado          # só o comparador HGB muda
    return {"seed": seed, **M._stage4_single_rep((seed, True))}


def bloco_m3(cfg, W):
    brutos = X.executar(tarefa_m3, [(200000 + r,) for r in range(cfg["R_m3"])], W, "M3")
    res = {"grade_hgb": GRADE_HGB, "configs": {}}
    for c in M.S4_CONFIGS:
        res["configs"][c] = {}
        for comp in M.IV_COMPARATORS:
            if comp in brutos[0][c]:
                res["configs"][c][comp] = {m: resumo([b[c][comp][m] for b in brutos]) for m in M.S4_METRICS}
                res["configs"][c][comp]["prop_delta_r2_gt0"] = prop([b[c][comp]["delta_r2"] > 0 for b in brutos])
                res["configs"][c][comp]["prop_delta_auc_gt0"] = prop([b[c][comp]["delta_auc"] > 0 for b in brutos])
    return brutos, res


# ---------------------------------------------------------------------------
# Forma da marginal como fator do desenho: Erro Tipo I dos três nulos em contínuos (A unifatorial e A2
# multifatorial, gerador da extensão) com limiares Likert linspace(c − w, c + w, k − 1):
# w (abertura) controla o achatamento (w ≈ 1,0 ≈ categorias equiprováveis; 1,8 = sino atual) e
# c (deslocamento) controla a assimetria (c > 0 = efeito piso).
# ---------------------------------------------------------------------------
GRADE_FORMA = [(w, c) for w in (1.0, 1.4, 1.8, 2.2) for c in (0.0, 0.5, 1.0, 1.5)]


def tarefa_forma_fator(args):
    cen, w, c, seed, B = args
    X.limiares = lambda k, assimetrico, _w=w, _c=c: np.linspace(_c - _w, _c + _w, k - 1)
    rng = np.random.default_rng(seed)
    d = X.gerar(cen, 300, rng)
    r = X.testes_nulos(d["dims"], B, seed)
    sk, ku = _forma(d["dims"])
    return {"cenario": cen, "w": w, "c": c, "seed": seed, "skew_med_abs": sk, "kurt_media": ku,
            **{k: float(v) for k, v in r.items()}}


def bloco_forma_fator(cfg, W):
    tarefas = []
    for ci, cen in enumerate(("A", "A2")):
        for gi, (w, c) in enumerate(GRADE_FORMA):
            base = 1100000 + 200000 * ci + 10000 * gi
            tarefas += [(cen, w, c, base + r, cfg["B"]) for r in range(cfg["R_forma_fator"])]
    brutos = X.executar(tarefa_forma_fator, tarefas, W, "forma_fator")
    res = {}
    for cen in ("A", "A2"):
        for (w, c) in GRADE_FORMA:
            bs = [b for b in brutos if b["cenario"] == cen and b["w"] == w and b["c"] == c]
            res[f"{cen}_w{w:g}_c{c:g}"] = {
                "skew_med_abs": resumo([b["skew_med_abs"] for b in bs]), "kurt_media": resumo([b["kurt_media"] for b in bs]),
                **{f"tipo1_{k}": prop([b["p_" + k] < 0.05 for b in bs]) for k in ("gauss", "copula_spearman", "copula_rk")}}
    return brutos, res


BLOCOS = {"m9": bloco_m9, "m1": bloco_m1, "m6": bloco_m6, "m10": bloco_m10, "forma": bloco_forma, "c4": bloco_c4, "m4": bloco_m4, "c2": bloco_c2, "m3": bloco_m3, "forma_fator": bloco_forma_fator}


def manifesto(out_dir, tempos, cfg, comando):
    import sklearn, scipy, pandas
    try:
        from threadpoolctl import threadpool_info
        blas = threadpool_info()
    except Exception as e:
        blas = str(e)
    cpu = ""
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        cpu = platform.processor()
    arquivos = {}
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".json") and f != "manifesto.json":
            arquivos[f] = _sha(os.path.join(out_dir, f))
    return {"comando": comando, "parametros": cfg, "tempo_s": tempos,
            "python": sys.version, "plataforma": platform.platform(), "cpu": cpu, "nucleos": os.cpu_count(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__,
            "blas": blas,
            "codigo_sha256": {"auditoria_clusterizacao_psicometrica.py": _sha(os.path.join(REPO, "auditoria_clusterizacao_psicometrica.py")),
                              "auditoria_extensoes.py": _sha(os.path.join(REPO, "auditoria_extensoes.py")),
                              "rodadas_parecer.py": _sha(_SELF)},
            "saidas_sha256": arquivos}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="saida_rodadas_parecer")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--blocos", default=",".join(BLOCOS))
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    cfg = {"R": 100, "R_ccfi": 100, "n_comp_ccfi": 25, "B": 200, "R_sep": 200, "R_nulo": 500,
           "grade_delta": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0], "R_forma": 100, "R_c2": 200, "R_m3": 100, "R_forma_fator": 200}
    if a.smoke_test:
        cfg.update(R=3, R_ccfi=2, n_comp_ccfi=3, B=19, R_sep=3, R_nulo=6, grade_delta=[1.0, 4.0], R_forma=3, R_c2=2, R_m3=2, R_forma_fator=2)
    os.makedirs(a.out_dir, exist_ok=True)
    cfg["_out"] = a.out_dir
    mpath = os.path.join(a.out_dir, "manifesto.json")
    tempos = json.load(open(mpath))["tempo_s"] if os.path.exists(mpath) else {}
    for nome in [b.strip() for b in a.blocos.split(",") if b.strip()]:
        print(f"\n== Bloco {nome} ==", flush=True)
        t0 = time.time()
        brutos, res = BLOCOS[nome](cfg, a.workers)
        tempos[nome] = round(time.time() - t0, 1)
        with open(os.path.join(a.out_dir, f"brutos_{nome}.json"), "w", encoding="utf-8") as f:
            json.dump(brutos, f, ensure_ascii=False, default=float)
        with open(os.path.join(a.out_dir, f"resumo_{nome}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(manifesto(a.out_dir, tempos, cfg, " ".join(sys.argv)), f, ensure_ascii=False, indent=1, default=str)
        print(f"   bloco {nome}: {tempos[nome]:.0f} s", flush=True)


if __name__ == "__main__":
    main()
