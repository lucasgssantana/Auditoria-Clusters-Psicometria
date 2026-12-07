# -*- coding: utf-8 -*-
"""
rodadas_parecer_2.py
====================

Segunda rodada de blocos complementares (versão 1.1.0 do repositório). Código NOVO e
separado: importa as funções da release 1.0.1 (auditoria_clusterizacao_psicometrica.py)
sem alterá-las, usa as MESMAS sementes do código publicado e não toca em nenhum arquivo
de resultado já arquivado. Nenhum número já publicado muda.

Blocos (--blocos):
  m11  Estágio 5 com o K verdadeiro de B (K = 3). Para K centróides, cada margem par a par
       m_ab(x) = ||z - mu_a||^2 - ||z - mu_b||^2 é linear e se decompõe exatamente, como
       no caso K = 2. Compara a decomposição exata das 3 margens (22 dimensões e 74 itens)
       com Ridge e RF + TreeSHAP (path-dependent e interventional), no banco ilustrativo
       (semente 42) e nos MESMOS 100 bancos de B do Estágio 5 multi-réplica
       (sementes 301000 + r; K-Means com semente + 20000).
       Responde à 2ª limitação do artigo ("decomposição de m(x) restrita a K = 2").
  m12  Regra r item-resto < 0 (Estágio 1): falsos alarmes em itens CORRETAMENTE
       recodificados (controles com lambda = 0,05 e itens substantivos) e poder para detectar
       a omissão da inversão (identidade exata: r_sem_inversão = -r_correto). Regras:
       r < 0; r < 0,10; r < 0,20; r significativamente negativo (z de Fisher, unilateral,
       alfa = 0,05). n = 300 nos 100 bancos ADEMP de A-D (sementes da Tabela 2) e
       n = 1000 nos 50 bancos da Tabela S1 (sementes 95000/96000/97000/98000 + r).
       Responde à Seção 3.5 ("a regra r < 0 não foi avaliada quanto a falsos alarmes").
  m13  Estágio 2 com agregação formal: nos MESMOS 100 bancos de B do bloco m6
       (sementes 42 + 2000 + r; mesmo mecanismo MAR, mesmas imputações MICE-PMM),
       aplica as regras de Rubin às médias da ERQ (Q-barra, U-barra, B, T, fração de
       informação ausente, cobertura do IC 95%) e uma partição de consenso (voto
       majoritário após alinhamento húngaro; cf. Audigier & Niang, 2023) aos rótulos.
       O campo reproduz_m6 confere que o ARI médio é idêntico ao do bloco m6.

Saídas em --out-dir: brutos_<bloco>.json, resumo_<bloco>.json e manifesto.json
(comando, versões, CPU, BLAS e SHA-256 do código e das saídas), no mesmo formato de
rodadas_parecer.py.

Uso (o bloco m6 publicado rodou com OPENBLAS_CORETYPE=Prescott; o m13 usa a mesma
variável para reproduzir o m6 exatamente):
  python rodadas_parecer_2.py --workers 8 --blocos m11,m12 --out-dir saida_rodadas_2
  OPENBLAS_CORETYPE=Prescott python rodadas_parecer_2.py --workers 8 --blocos m13 --out-dir saida_rodadas_2_m13_prescott
  python rodadas_parecer_2.py --smoke-test --workers 4 --out-dir teste_rapido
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
REPO = os.environ.get("AUDITORIA_REPO") or _AQUI
sys.path.insert(0, REPO)

import numpy as np
import pandas as pd
from scipy import special, stats
from scipy.spatial.distance import cdist

import auditoria_clusterizacao_psicometrica as M
import auditoria_extensoes as X

_SELF = os.path.abspath(__file__)
CONTROLES = ("LESS_04_Visao_Simplista", "LESS_08_Racionalidade")
PARES_K3 = ((0, 1), (0, 2), (1, 2))
LIMIARES = (0.0, 0.10, 0.20)
ALFA_FISHER = 0.05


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


# ---------------------------------------------------------------------------
# M11: margens par a par do K-Means com K = 3 (Cenário B)
# ---------------------------------------------------------------------------
def margens_par_a_par(Z, centros):
    d2 = cdist(Z, centros, "sqeuclidean")
    ordem = np.argsort(d2, axis=1)
    atrib, segundo = ordem[:, 0], ordem[:, 1]
    linhas = np.arange(len(Z))
    m_op = d2[linhas, segundo] - d2[linhas, atrib]
    for a in range(centros.shape[0]):
        for b in range(centros.shape[0]):
            if a != b:
                assert np.all((d2[:, a] - d2[:, b])[atrib == a] <= 1e-10), "margem par a par inconsistente"
    par_do_caso = [tuple(sorted((int(a), int(b)))) for a, b in zip(atrib, segundo)]
    return atrib, m_op, par_do_caso


def _achatar(surr):
    out = {"erro_exato_dim": surr["exact_margin_max_err_dim"], "erro_exato_item": surr["exact_margin_max_err_item"]}
    for nivel in ("dims_22", "items_74"):
        for met in M.S5_METHODS:
            blk = surr[nivel][met]
            k = f"{nivel}.{met}"
            out[f"{k}.r2_cv5_fidelity"] = blk["r2_cv5_fidelity"]
            out[f"{k}.erro_aditividade"] = blk["additivity"]["max_err"]
            for a in M.S5_ALIGN:
                out[f"{k}.full_ref.{a}"] = blk["alignment_full_ref"][a]
            if met == "rf_interventional":
                for a in M.S5_ALIGN:
                    out[f"{k}.bg60_ref.{a}"] = blk["alignment_bg60_ref"][a]
    return out


_MAIOR_MELHOR = ("rho_magnitude", "r_signed", "sign_agreement", "r2_cv5_fidelity")


def tarefa_m11(args):
    seed, km_seed, completo = args
    im, cm = M.build_item_metadata()
    d = M.generate_scenario_data("B", im, cm, n=M.N_SAMPLES, seed=seed)
    df_rec, dims = M.recode_and_aggregate(d["df_raw"], im)
    Z, _, sd = M.zscore_fit_transform(dims.to_numpy(dtype=np.float64))
    lab3, cen3, _ = M.kmeans_pp(Z, k=3, n_init=M.N_INIT_UNIFIED, seed=km_seed)
    atrib, m_op, par_caso = margens_par_a_par(Z, cen3)
    assert np.array_equal(atrib, lab3), "argmin das distâncias difere do K-Means"
    pares = {}
    for a, b in PARES_K3:
        surr = M.run_surrogate_and_geometry_audit(
            {"Z": Z, "centers_km2": cen3[[a, b]], "df_rec": df_rec, "sd_z": sd}, im)
        pares[f"{a}-{b}"] = _achatar(surr)
    chaves = list(next(iter(pares.values())).keys())
    reg = {"seed": seed, "ari_k3_vs_gt": M.adjusted_rand_score_exact(d["true_labels"], lab3),
           "margem_operativa_mediana": float(np.median(m_op)),
           "margem_operativa_q20": float(np.percentile(m_op, 20))}
    for k in chaves:
        vals = [pares[p][k] for p in pares]
        if k.startswith("erro_") or k.endswith("erro_aditividade"):
            reg[k] = float(max(vals))
        else:
            reg[f"{k}.media_pares"] = float(np.mean(vals))
            reg[f"{k}.pior_par"] = float(min(vals) if k.endswith(_MAIOR_MELHOR) else max(vals))
    cont = {f"{a}-{b}": 0 for a, b in PARES_K3}
    for pc in par_caso:
        cont[f"{pc[0]}-{pc[1]}"] += 1
    reg["casos_por_par_operativo"] = cont
    if completo:  # banco ilustrativo: guarda o detalhe de cada par e a correspondência com as classes
        verd = d["true_labels"]
        reg["tamanhos_clusters"] = [int(np.sum(lab3 == c)) for c in range(3)]
        reg["cluster_para_classe_majoritaria"] = {str(c): int(np.bincount(verd[lab3 == c], minlength=3).argmax())
                                                  for c in range(3)}
        reg["pares"] = pares
    return reg


def bloco_m11(cfg, W):
    tarefas = [(M.RANDOM_STATE, M.RANDOM_STATE, True)]  # = labels_km3 do banco ilustrativo
    tarefas += [(301000 + r, 301000 + r + 20000, False) for r in range(cfg["R_m11"])]
    brutos = X.executar(tarefa_m11, tarefas, W, "M11")
    ilustr, reps = brutos[0], brutos[1:]
    res = {"ilustrativo_semente_42": ilustr,
           "nota": "réplicas = mesmos bancos de B do Estágio 5 multi-réplica (sementes 301000 + r)"}
    for k in reps[0]:
        if k in ("seed", "casos_por_par_operativo") or k.startswith("erro_") or k.endswith("erro_aditividade"):
            continue
        res[k] = resumo([b[k] for b in reps])
    res["max_erro_aditividade"] = float(max(max(v for k, v in b.items() if k.endswith("erro_aditividade"))
                                            for b in brutos))
    res["max_erro_decomposicao_exata"] = float(max(max(b["erro_exato_dim"], b["erro_exato_item"]) for b in brutos))
    assert res["max_erro_aditividade"] < 1e-9 and res["max_erro_decomposicao_exata"] < 1e-12
    return brutos, res


# ---------------------------------------------------------------------------
# M12: falsos alarmes e poder da regra r item-resto
# ---------------------------------------------------------------------------
def r_item_resto(df_rec, im):
    Xi = df_rec[im["item"].tolist()].to_numpy(dtype=np.float64)
    r = np.full(Xi.shape[1], np.nan)
    for _, grp in im.groupby("dim", sort=False):
        idx = grp.index.to_numpy()
        for j in idx:
            resto = Xi[:, [i for i in idx if i != j]].mean(axis=1)
            if np.std(Xi[:, j]) > 0 and np.std(resto) > 0:
                r[j] = float(np.corrcoef(Xi[:, j], resto)[0, 1])
    return r


def r_critico_fisher(n, alfa=ALFA_FISHER):
    return float(np.tanh(stats.norm.ppf(1.0 - alfa) / np.sqrt(n - 3)))


def tarefa_m12(args):
    scen, n, seed = args
    im, cm = M.build_item_metadata()
    d = M.generate_scenario_data(scen, im, cm, n=n, seed=seed)
    df_rec, _ = M.recode_and_aggregate(d["df_raw"], im)
    return {"cenario": scen, "n": n, "seed": seed, "r": r_item_resto(df_rec, im).tolist()}


def bloco_m12(cfg, W):
    im, _ = M.build_item_metadata()
    ctrl = im["dim"].isin(CONTROLES).to_numpy()
    rev = im["is_reverse"].to_numpy(dtype=bool)
    grupos = {"controles_lambda_005": ctrl, "substantivos": ~ctrl}
    tarefas = []
    for i, scen in enumerate(("A", "B", "C", "D")):
        tarefas += [(scen, 300, M.RANDOM_STATE + 1000 * (i + 1) + r) for r in range(cfg["R"])]
        tarefas += [(scen, 1000, M.N1000_SEED_BASE[scen] + r) for r in range(cfg["R_n1000"])]
    brutos = X.executar(tarefa_m12, tarefas, W, "M12")
    res = {"config": {"limiares": list(LIMIARES), "alfa_fisher_unilateral": ALFA_FISHER,
                      "itens_controle": im.loc[ctrl, "item"].tolist(),
                      "n_itens": {"controles": int(ctrl.sum()), "substantivos": int((~ctrl).sum()),
                                  "reversos_substantivos": int((rev & ~ctrl).sum()),
                                  "reversos_controle": int((rev & ctrl).sum())},
                      "sementes": "n = 300: 42 + 1000·(cenário) + r (Tabela 2); n = 1000: 95000/96000/97000/98000 + r (Tabela S1)",
                      "identidade": "r item-resto do item sem inversão = -r do item corretamente invertido"}}
    for scen in ("A", "B", "C", "D"):
        for n in (300, 1000):
            Rm = np.array([b["r"] for b in brutos if b["cenario"] == scen and b["n"] == n], dtype=np.float64)
            crit = r_critico_fisher(n)
            regras = {f"r_menor_{t:.2f}": (lambda A, t=t: A < t) for t in LIMIARES}
            regras["r_signif_negativo"] = lambda A: A < -crit
            blk = {"R": int(Rm.shape[0]), "r_critico_fisher": crit, "itens_nan": int(np.isnan(Rm).sum()),
                   "r_mediano": {g: float(np.nanmedian(Rm[:, m])) for g, m in grupos.items()},
                   "r_q05": {g: float(np.nanpercentile(Rm[:, m], 5)) for g, m in grupos.items()},
                   "regras": {}}
            R0 = np.nan_to_num(Rm, nan=0.0)
            for nome, f in regras.items():
                F, D = f(R0), f(-R0)
                rb = {}
                for g, m in grupos.items():
                    rb[f"falso_alarme_{g}"] = prop(F[:, m].ravel())
                    rb[f"bancos_com_algum_falso_alarme_{g}"] = prop(F[:, m].any(axis=1))
                rb["bancos_com_algum_falso_alarme_74_itens"] = prop(F.any(axis=1))
                rb["deteccao_omissao_inversao_substantivos"] = prop(D[:, rev & ~ctrl].ravel())
                rb["deteccao_omissao_inversao_controles"] = prop(D[:, rev & ctrl].ravel())
                blk["regras"][nome] = rb
            res[f"{scen}_n{n}"] = blk
    return brutos, res


# ---------------------------------------------------------------------------
# M13: MAR + MICE-PMM com regras de Rubin e partição de consenso (bancos do m6)
# ---------------------------------------------------------------------------
def particao_consenso(rotulos):
    ref = np.asarray(rotulos[0], dtype=int)
    alin = np.vstack([ref] + [M.align_labels(ref, l) for l in rotulos[1:]])
    k = int(alin.max()) + 1
    votos = np.stack([(alin == c).sum(axis=0) for c in range(k)], axis=1)
    cons = votos.argmax(axis=1)
    empate = (votos == votos.max(axis=1, keepdims=True)).sum(axis=1) > 1
    cons[empate] = ref[empate]
    return cons


def rubin(estimativas, var_intra):
    m = len(estimativas)
    qbar, ubar = float(np.mean(estimativas)), float(np.mean(var_intra))
    b = float(np.var(estimativas, ddof=1)) if m > 1 else 0.0
    t = ubar + (1.0 + 1.0 / m) * b
    lam = float((1.0 + 1.0 / m) * b / t) if t > 0 else 0.0
    gl = float((m - 1) / lam ** 2) if lam > 0 else float("inf")
    return {"qbar": qbar, "ubar": ubar, "b": b, "t": t, "ep": float(np.sqrt(t)), "fmi": lam, "gl": gl}


def tarefa_m13(args):
    seed, = args
    im, cm = M.build_item_metadata()
    d = M.generate_scenario_data("B", im, cm, n=M.N_SAMPLES, seed=seed)
    df_rec, dims = M.recode_and_aggregate(d["df_raw"], im)
    verd = d["true_labels"]
    n = len(df_rec)
    # Mesmo mecanismo e mesmas sementes de run_perturbations com RANDOM_STATE = seed (bloco m6)
    rng = np.random.default_rng(seed + 99)
    ders = dims[[dn for dn, _, _ in M.DERS_DIMS]].mean(axis=1).to_numpy()
    z = (ders - ders.mean()) / ders.std()
    falta = rng.random(n) < special.expit(-2.45 + 1.55 * z)
    erq = im.loc[im["block"] == "ERQ", "item"].tolist()
    df_m = df_rec.copy()
    df_m.loc[falta, erq] = np.nan
    lim = [(float(r["scale_min"]), float(r["scale_max"])) for _, r in im.iterrows()]
    imps, fora = M.mice_pmm_impute(df_m.to_numpy(dtype=np.float64), lim, m=5, n_iter=6, donors=5, seed=seed + 11)
    nomes_dim = [dn for dn, _ in M.LESS_DIMS] + [dn for dn, _, _ in M.DERS_DIMS] + [dn for dn, _, _ in M.ERQ_DIMS]
    itens = im["item"].tolist()

    def para_dims(mat):
        t = pd.DataFrame(mat, columns=itens)
        return pd.DataFrame({dn: t[im.loc[im["dim"] == dn, "item"].tolist()].mean(axis=1) for dn in nomes_dim})

    Zf, _, _ = M.zscore_fit_transform(dims.to_numpy(dtype=np.float64))
    lab_full, _, _ = M.kmeans_pp(Zf, k=3, n_init=M.N_INIT_UNIFIED, seed=seed)
    rot, est, vin = [], {"sup": [], "rea": []}, {"sup": [], "rea": []}
    for mat in imps:
        di = para_dims(mat)
        for tag, dn in (("sup", "ERQ_02_Supressao"), ("rea", "ERQ_01_Reavaliacao")):
            est[tag].append(float(di[dn].mean()))
            vin[tag].append(float(di[dn].var(ddof=1) / n))
        Zi, _, _ = M.zscore_fit_transform(di.to_numpy(dtype=np.float64))
        li, _, _ = M.kmeans_pp(Zi, k=3, n_init=M.N_INIT_UNIFIED, seed=seed)
        rot.append(li)
    cons = particao_consenso(rot)
    aris = [M.adjusted_rand_score_exact(verd, l) for l in rot]
    reg = {"seed": seed, "n_ausentes": int(falta.sum()), "pct_fora_escala": float(fora),
           "ari_sem_ausencia_vs_gt": M.adjusted_rand_score_exact(verd, lab_full),
           "ari_mice_media_m_vs_gt": float(np.mean(aris)),
           "ari_mice_dp_entre_imputacoes": float(np.std(aris, ddof=1)),
           "ari_consenso_vs_gt": M.adjusted_rand_score_exact(verd, cons),
           "ari_consenso_vs_gt_ausentes": (M.adjusted_rand_score_exact(verd[falta], cons[falta])
                                           if falta.sum() > 2 else None),
           "ari_consenso_vs_sem_ausencia": M.adjusted_rand_score_exact(lab_full, cons)}
    for tag, dn in (("sup", "ERQ_02_Supressao"), ("rea", "ERQ_01_Reavaliacao")):
        completo = float(dims[dn].mean())
        rp = rubin(np.array(est[tag]), np.array(vin[tag]))
        meia = (stats.t.ppf(0.975, rp["gl"]) if np.isfinite(rp["gl"]) else 1.959964) * rp["ep"]
        reg[f"erq_{tag}_vies_listwise"] = float(dims.loc[~falta, dn].mean()) - completo
        reg[f"erq_{tag}_vies_rubin"] = rp["qbar"] - completo
        reg[f"erq_{tag}_fmi"] = rp["fmi"]
        reg[f"erq_{tag}_ep_rubin"] = rp["ep"]
        reg[f"erq_{tag}_ic95_cobre_media_completa"] = float(abs(rp["qbar"] - completo) <= meia)
    return reg


def bloco_m13(cfg, W):
    seeds = [M.RANDOM_STATE] + [M.RANDOM_STATE + 2000 + r for r in range(cfg["R"])]   # = bloco m6
    brutos = X.executar(tarefa_m13, [(s,) for s in seeds], W, "M13")
    ilustr, reps = brutos[0], brutos[1:]
    res = {"ilustrativo_semente_42": ilustr,
           "nota": "mesmos bancos, mecanismo MAR e imputações do bloco m6; Rubin aplicado às médias e "
                   "consenso por voto majoritário após alinhamento húngaro aos rótulos"}
    for k in reps[0]:
        if k != "seed" and isinstance(reps[0][k], (int, float)):
            res[k] = resumo([b[k] for b in reps])
    res["max_pct_fora_escala"] = float(max(b["pct_fora_escala"] for b in brutos))
    assert res["max_pct_fora_escala"] == 0.0
    res["prop_consenso_maior_ou_igual_media"] = prop([b["ari_consenso_vs_gt"] >= b["ari_mice_media_m_vs_gt"] - 1e-12
                                                      for b in reps])
    # Conferência cruzada com o bloco m6 já publicado (se o arquivo estiver no repositório)
    m6 = os.path.join(REPO, "resultados", "rodadas_parecer", "saida_m6_prescott", "brutos_m6.json")
    if os.path.exists(m6):
        ref = {b["seed"]: b["mar_ari_mice_vs_gt_all_mean"] for b in json.load(open(m6, encoding="utf-8"))}
        dif = [abs(b["ari_mice_media_m_vs_gt"] - ref[b["seed"]]) for b in brutos if b["seed"] in ref]
        res["reproduz_m6"] = {"bancos_comparados": len(dif), "max_dif_ari_medio": float(max(dif)) if dif else None,
                              "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE"),
                              "nota": "o m6 publicado rodou com OPENBLAS_CORETYPE=Prescott; sem essa variável o "
                                      "arredondamento do MICE-PMM muda doadores e o ARI pode diferir (ver README)"}
    return brutos, res


BLOCOS = {"m11": bloco_m11, "m12": bloco_m12, "m13": bloco_m13}


def manifesto(out_dir, tempos, cfg, comando):
    import sklearn, scipy
    try:
        from threadpoolctl import threadpool_info
        blas = threadpool_info()
    except Exception as e:
        blas = str(e)
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        cpu = platform.processor()
    arquivos = {f: _sha(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir))
                if f.endswith(".json") and f != "manifesto.json"}
    return {"comando": comando, "parametros": cfg, "tempo_s": tempos,
            "python": sys.version, "plataforma": platform.platform(), "cpu": cpu, "nucleos": os.cpu_count(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "blas": blas,
            "codigo_sha256": {"auditoria_clusterizacao_psicometrica.py": _sha(os.path.join(REPO, "auditoria_clusterizacao_psicometrica.py")),
                              "auditoria_extensoes.py": _sha(os.path.join(REPO, "auditoria_extensoes.py")),
                              "rodadas_parecer_2.py": _sha(_SELF)},
            "saidas_sha256": arquivos}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="saida_rodadas_parecer_2")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--blocos", default=",".join(BLOCOS))
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    cfg = {"R": 100, "R_n1000": 50, "R_m11": 100}
    if a.smoke_test:
        cfg.update(R=3, R_n1000=2, R_m11=2)
    os.makedirs(a.out_dir, exist_ok=True)
    mpath = os.path.join(a.out_dir, "manifesto.json")
    tempos = json.load(open(mpath, encoding="utf-8"))["tempo_s"] if os.path.exists(mpath) else {}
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
