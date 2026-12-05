# -*- coding: utf-8 -*-
"""
validar_implementacoes.py
=========================

Compara as implementações próprias do script principal com software de referência
(parecer, DB1 item 3):

  1. kmeans_pp            vs. sklearn.cluster.KMeans (inércia e ARI entre partições)
  2. silhouette_score_exact vs. sklearn.metrics.silhouette_score
  3. fit_logistic_l2 / predict_logistic_proba vs. sklearn LogisticRegression
  4. BLRT da LPA `tied` (K = 1 vs. 2): exporta os bancos em CSV e os p-valores do
     BLRT em Python (sklearn) para comparar com o mclust no R
     (script validar_lpa_mclust.R, na mesma pasta).

Uso (PowerShell, na pasta do repositório):
  python validacao\\validar_implementacoes.py --script auditoria_clusterizacao_psicometrica.py

Saída: validacao\\resultado_validacao.json, validacao\\resultado_validacao.md e
validacao\\dados_mclust\\*.csv
"""
import argparse
import importlib.util
import inspect
import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, RAIZ)
import auditoria_extensoes as ext  # noqa: E402


def carregar(caminho):
    spec = importlib.util.spec_from_file_location("principal", caminho)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inercia(Z, lab):
    return float(sum(np.sum((Z[lab == c] - Z[lab == c].mean(0)) ** 2) for c in np.unique(lab)))


def bancos(n_rep):
    for cen in ("A", "B", "C", "D"):
        for r in range(n_rep):
            d = ext.gerar(cen, 300, np.random.default_rng(900000 + 1000 * ord(cen) + r))
            Z, _, _ = ext.zscore_fit_transform(d["dims"])
            yield cen, r, Z, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=os.path.join(RAIZ, "auditoria_clusterizacao_psicometrica.py"))
    ap.add_argument("--rep", type=int, default=10, help="bancos por cenário")
    ap.add_argument("--B-blrt", type=int, default=100)
    a = ap.parse_args()
    if not os.path.exists(a.script):
        sys.exit(f"Script principal não encontrado: {a.script}")
    P = carregar(a.script)
    out = {"script": os.path.basename(a.script), "kmeans": [], "silhueta": [], "logistica": [], "blrt": []}

    nomes = {n for n, _ in inspect.getmembers(P, callable)}
    out["funcoes_lpa_encontradas"] = sorted(n for n in nomes if "blrt" in n.lower() or "lmr" in n.lower())

    for cen, r, Z, d in bancos(a.rep):
        for k in (2, 3):
            # 1. K-Means
            if "kmeans_pp" in nomes:
                lab_p = np.asarray(P.kmeans_pp(Z, k=k, n_init=10, seed=42 + r)[0])
                sk = KMeans(n_clusters=k, n_init=10, random_state=42 + r).fit(Z)
                ref = KMeans(n_clusters=k, n_init=100, random_state=0).fit(Z)   # melhor ótimo conhecido
                out["kmeans"].append({"cen": cen, "rep": r, "k": k,
                                      "inercia_propria": inercia(Z, lab_p), "inercia_sklearn": float(sk.inertia_),
                                      "inercia_ref_n100": float(ref.inertia_),
                                      "ari_proprio_vs_sklearn": float(adjusted_rand_score(lab_p, sk.labels_))})
                # 2. silhueta
                if "silhouette_score_exact" in nomes:
                    s_p = float(P.silhouette_score_exact(Z, lab_p))
                    s_s = float(silhouette_score(Z, lab_p))
                    out["silhueta"].append({"cen": cen, "rep": r, "k": k, "propria": s_p, "sklearn": s_s,
                                            "dif_abs": abs(s_p - s_s)})
        # 3. regressão logística L2
        if "fit_logistic_l2" in nomes and "predict_logistic_proba" in nomes:
            yb = (d["y"] >= np.percentile(d["y"], 67)).astype(int)
            for l2 in (0.01, 1.0, 5.0, 50.0):
                w = P.fit_logistic_l2(Z, yb, l2=l2)
                p_p = np.asarray(P.predict_logistic_proba(Z, w))
                melhor = None
                for C in (1.0 / l2, 2.0 / l2, 0.5 / l2):   # convenções usuais da penalização
                    sk = LogisticRegression(C=C, max_iter=10000, tol=1e-10).fit(Z, yb)
                    dif = float(np.max(np.abs(sk.predict_proba(Z)[:, 1] - p_p)))
                    if melhor is None or dif < melhor[1]:
                        melhor = (C * l2, dif)
                out["logistica"].append({"cen": cen, "rep": r, "l2": l2, "C_vezes_l2": melhor[0],
                                         "max_dif_prob": melhor[1]})

    # 4. BLRT: exporta bancos para o R e calcula o BLRT em Python (sklearn)
    pasta = os.path.join(AQUI, "dados_mclust")
    os.makedirs(pasta, exist_ok=True)
    for cen in ("A", "D", "B"):
        for r in range(a.rep):
            d = ext.gerar(cen, 300, np.random.default_rng(950000 + 1000 * ord(cen) + r))
            Z, _, _ = ext.zscore_fit_transform(d["dims"])
            nome = f"{cen}_{r:02d}.csv"
            np.savetxt(os.path.join(pasta, nome), Z, delimiter=",", fmt="%.10f",
                       header=",".join(f"d{j + 1}" for j in range(Z.shape[1])), comments="")
            b = ext.blrt_tied_1v2(Z, a.B_blrt, 42 + r)
            out["blrt"].append({"arquivo": nome, "cen": cen, "p_blrt_python": b["p_blrt"], "lr_obs_python": b["lr_obs"]})
    with open(os.path.join(pasta, "blrt_python.csv"), "w", encoding="utf-8") as f:
        f.write("arquivo,p_blrt_python,lr_obs_python\n")
        for x in out["blrt"]:
            f.write(f"{x['arquivo']},{x['p_blrt_python']},{x['lr_obs_python']}\n")

    # resumo
    L = ["# Validação das implementações próprias", "", f"Script avaliado: `{out['script']}`", ""]
    if out["kmeans"]:
        km = out["kmeans"]
        rel = [(x["inercia_propria"] - x["inercia_ref_n100"]) / x["inercia_ref_n100"] for x in km]
        ari = [x["ari_proprio_vs_sklearn"] for x in km]
        L += [f"- K-Means ({len(km)} ajustes): excesso relativo de inércia frente ao melhor ótimo do sklearn "
              f"(n_init = 100): mediana {np.median(rel):.2e}, máximo {np.max(rel):.2e}; ARI com o sklearn "
              f"(n_init = 10): mediana {np.median(ari):.4f}, mínimo {np.min(ari):.4f}."]
    if out["silhueta"]:
        L += [f"- Silhueta ({len(out['silhueta'])} partições): diferença absoluta máxima frente ao sklearn = "
              f"{max(x['dif_abs'] for x in out['silhueta']):.2e}."]
    if out["logistica"]:
        L += [f"- Logística L2 ({len(out['logistica'])} ajustes): diferença máxima de probabilidade frente ao "
              f"sklearn = {max(x['max_dif_prob'] for x in out['logistica']):.2e} "
              f"(convenção C·l2 = {sorted({x['C_vezes_l2'] for x in out['logistica']})})."]
    L += [f"- BLRT: {len(out['blrt'])} bancos exportados para `dados_mclust/`; rode `validar_lpa_mclust.R` para comparar.",
          f"- Funções de LPA encontradas no script principal: {out['funcoes_lpa_encontradas'] or 'nenhuma com blrt/lmr no nome'}."]
    faltam = [f for f in ("kmeans_pp", "silhouette_score_exact", "fit_logistic_l2", "predict_logistic_proba") if f not in nomes]
    if faltam:
        L += [f"- ATENÇÃO: funções não encontradas no script principal: {', '.join(faltam)}."]
    json.dump(out, open(os.path.join(AQUI, "resultado_validacao.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(AQUI, "resultado_validacao.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
