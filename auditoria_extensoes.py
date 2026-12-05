# -*- coding: utf-8 -*-
"""
auditoria_extensoes.py
======================

Simulações complementares da auditoria de clusterização psicométrica, pedidas
no parecer da 1ª rodada. Cada bloco grava seus resultados em
<out-dir>/resultados_extensoes.json e as tabelas prontas em
<out-dir>/tabelas_extensoes.md.

Blocos (use --blocos para escolher; padrão = todos):
  tipo1      Erro Tipo I com R = 500 nos contínuos A e D: nulo gaussiano,
             cópula por Spearman e cópula de Ruscio & Kaczetow (R&K).
  multifator Contínuos multifatoriais A2/D2 (4 fatores correlacionados,
             r = 0,30–0,60; cargas heterogêneas λ ~ U(0,40; 0,80)), R = 500.
  separacao  Curva de poder por separação de Mahalanobis entre duas classes
             (Δ latente ∈ {1; 1,5; 2; 2,5; 3; 4}), mesma estrutura de A2, R = 200.
             Também informa o Δ amostral observado nas 22 dimensões.
  lpa_cont   BLRT da LPA `tied` (K = 1 vs. 2) em A e D com as 22 dimensões
             Likert e com as mesmas dimensões antes da discretização, R = 200.
  perda      Tabela 5 replicada em R = 100 bancos (B e D), com a regra de
             decisão do K-Means explícita e um comparador justo.
  g_cortes   Cenário G: corte de y_bin nos percentis 50, 67, 80 e 90, R = 100.
  ccfi       Análogo do CCFI (MAMBAC com dados de comparação R&K) em A, B, D, E.

O gerador segue a especificação da Seção 2.1 do manuscrito (74 itens em 22
dimensões, 21 itens externos, cargas e limiares descritos no texto). Ele não é
uma cópia bit a bit do gerador do script principal; por isso cada bloco traz
suas próprias referências (por exemplo, o bloco `multifator` roda junto o
contínuo unifatorial, e o bloco `lpa_cont` compara Likert e contínuo nos mesmos
bancos).

Uso (PowerShell, na pasta do script):
  python auditoria_extensoes.py --run-tests
  python auditoria_extensoes.py --smoke-test --out-dir saida_teste
  python auditoria_extensoes.py --workers 8 --out-dir saida_extensoes
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

VERSAO_ESQUEMA = "extensoes-1"
RIDGE_ALPHA_GRID = list(np.logspace(-4, 4, 17))
LOGIT_C_GRID = list(np.logspace(-3, 3, 13))
N_INIT = 10

# ---------------------------------------------------------------------------
# 1. Especificação da bateria (Seção 2.1)
# ---------------------------------------------------------------------------
# (nome, bloco, n_itens, mínimo, máximo, papel)
# papel: "mal" (λ = 0,68), "ada" (λ = −0,50), "rea" (λ = −0,58), "ctl" (λ = 0,05)
DIMS = (
    [("LESS_01_Invalidacao", "LESS", 2, 1, 6, "mal"),
     ("LESS_02_Compreensibilidade", "LESS", 2, 1, 6, "mal"),
     ("LESS_03_Culpa", "LESS", 2, 1, 6, "mal"),
     ("LESS_04_Visao_Simplista", "LESS", 2, 1, 6, "ctl"),
     ("LESS_05_Valores_Superiores", "LESS", 2, 1, 6, "ada"),
     ("LESS_06_Controle", "LESS", 2, 1, 6, "mal"),
     ("LESS_07_Entorpecimento", "LESS", 2, 1, 6, "mal"),
     ("LESS_08_Racionalidade", "LESS", 2, 1, 6, "ctl"),
     ("LESS_09_Duracao", "LESS", 2, 1, 6, "mal"),
     ("LESS_10_Consenso", "LESS", 2, 1, 6, "mal"),
     ("LESS_11_Aceitacao", "LESS", 2, 1, 6, "ada"),
     ("LESS_12_Ruminacao", "LESS", 2, 1, 6, "mal"),
     ("LESS_13_Expressao", "LESS", 2, 1, 6, "ada"),
     ("LESS_14_Culpabilizacao", "LESS", 2, 1, 6, "mal")]
    + [("DERS_01_Nao_Aceitacao", "DERS", 6, 1, 5, "mal"),
       ("DERS_02_Metas", "DERS", 5, 1, 5, "mal"),
       ("DERS_03_Impulsos", "DERS", 6, 1, 5, "mal"),
       ("DERS_04_Consciencia", "DERS", 6, 1, 5, "mal"),
       ("DERS_05_Estrategias", "DERS", 8, 1, 5, "mal"),
       ("DERS_06_Clareza", "DERS", 5, 1, 5, "mal")]
    + [("ERQ_01_Reavaliacao", "ERQ", 6, 1, 7, "rea"),
       ("ERQ_02_Supressao", "ERQ", 4, 1, 7, "mal")]
)
LAMBDA = {"mal": 0.68, "ada": -0.50, "rea": -0.58, "ctl": 0.05}
N_DIM = len(DIMS)                              # 22
ITEM_DIM = np.concatenate([[d] * DIMS[d][2] for d in range(N_DIM)])
N_ITEM = len(ITEM_DIM)                         # 74
ITEM_K = np.array([DIMS[d][4] - DIMS[d][3] + 1 for d in ITEM_DIM])
ITEM_LO = np.array([DIMS[d][3] for d in ITEM_DIM])
ITEM_ROLE = np.array([DIMS[d][5] for d in ITEM_DIM])
assert N_DIM == 22 and N_ITEM == 74

# Fator de cada dimensão nos cenários multifatoriais (A2, D2 e grade de separação)
#   F1 = LESS; F2 = DERS (aceitação, impulsos, estratégias); F3 = DERS (metas,
#   consciência, clareza); F4 = ERQ
_F_OF_DIM = np.array([0] * 14 + [1, 2, 1, 2, 1, 2] + [3, 3])
PHI_MF = np.array([[1.00, 0.45, 0.30, 0.35],
                   [0.45, 1.00, 0.60, 0.40],
                   [0.30, 0.60, 1.00, 0.30],
                   [0.35, 0.40, 0.30, 1.00]])
_B_CRIT_MF = np.array([0.40, 0.35, 0.25, 0.20])      # pesos do critério nos 4 fatores
_rng_struct = np.random.default_rng(20261205)        # constante estrutural (não muda por réplica)
LAMBDA_MF = _rng_struct.uniform(0.40, 0.80, N_ITEM)  # cargas heterogêneas
LAMBDA_MF = np.where(np.isin(ITEM_ROLE, ["ada", "rea"]), -LAMBDA_MF, LAMBDA_MF)
LAMBDA_MF = np.where(ITEM_ROLE == "ctl", 0.05, LAMBDA_MF)

# Fator de cada dimensão nos cenários de táxons (B, G: 3D; C: 2D)
_F3_OF_DIM = np.array([0] * 14 + [1] * 6 + [2] * 2)
_F2_OF_DIM = np.array([0] * 14 + [1] * 6 + [0] * 2)
MU_B = np.array([[-1.35, -0.40, 0.95], [1.45, 1.25, -1.05], [0.25, -1.25, 0.15]])
SD_B = 0.52
MU_C = np.array([[-0.45, 0.20], [0.45, -0.20]])
COV_C = [np.array([[0.55, 0.15], [0.15, 0.45]]), np.array([[0.40, -0.10], [-0.10, 0.60]])]


def limiares(k, assimetrico):
    """Limiares no traço latente N(0,1). Simétrico: categorias extremas com ~3,6%.
    Assimétrico (efeito piso, Cenário D): ~40% na categoria mínima e ~1,4% na máxima."""
    if assimetrico:
        return np.linspace(-0.25, 2.20, k - 1)
    return np.linspace(-1.80, 1.80, k - 1)


def discretizar(X_cont, assimetrico):
    X = np.empty(X_cont.shape, dtype=float)
    for j in range(X_cont.shape[1]):
        t = limiares(ITEM_K[j], assimetrico)
        X[:, j] = ITEM_LO[j] + np.searchsorted(t, X_cont[:, j])
    return X


def dims_de_itens(X_items):
    return np.column_stack([X_items[:, ITEM_DIM == d].mean(axis=1) for d in range(N_DIM)])


def dass_de_criterio(g_crit, rng):
    """21 itens DASS-21 (0–3) carregando no critério; escore total × 2 (0–126)."""
    n = g_crit.shape[0]
    lat = 0.80 * g_crit[:, None] + 0.60 * rng.standard_normal((n, 21))
    itens = np.searchsorted(np.array([-0.40, 0.60, 1.50]), lat).astype(float)
    return 2.0 * itens.sum(axis=1)


def _z(v):
    return (v - v.mean()) / v.std()


# ---------------------------------------------------------------------------
# Gerador do script principal (opcional: --gerador principal)
# ---------------------------------------------------------------------------
_PRINCIPAL = None


def _principal():
    """Carrega auditoria_clusterizacao_psicometrica.py (mesma pasta) uma vez por processo."""
    global _PRINCIPAL
    if _PRINCIPAL is None:
        import importlib.util
        caminho = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auditoria_clusterizacao_psicometrica.py")
        spec = importlib.util.spec_from_file_location("principal", caminho)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["principal"] = mod
        spec.loader.exec_module(mod)
        im, cm = mod.build_item_metadata()
        _PRINCIPAL = (mod, im, cm)
    return _PRINCIPAL


def gerar_principal(cen, n, seed, delta=2.0):
    """Mesmo banco do script principal (generate_scenario_data), com as dimensões
    calculadas também a partir dos itens contínuos antes da discretização."""
    P, im, cm = _principal()
    d = P.generate_scenario_data(cen, im, cm, n=n, seed=seed, g_delta=delta)
    _, dims = P.recode_and_aggregate(d["df_raw"], im)
    z = d["z_items"].copy()
    rev = im["is_reverse"].to_numpy(dtype=bool)
    z[:, rev] = -z[:, rev]                       # volta ao sentido recodificado
    dims_cont = np.column_stack([z[:, (im["dim"] == c).to_numpy()].mean(axis=1) for c in dims.columns])
    y = P.compute_dass_dims(d["df_crit"], cm)["DASS_Total"].to_numpy(dtype=float)
    cl = d["true_labels"] if cen in ("B", "C", "G", "E") else None
    return {"dims": dims.to_numpy(dtype=float), "dims_cont": dims_cont, "y": y, "classes": cl}


GERADOR = os.environ.get("AUDITORIA_GERADOR", "extensao")


def gerar(cen, n, rng, delta=2.0, sep=0.0):
    if GERADOR == "principal" and cen in ("A", "B", "C", "D", "E", "G"):
        return gerar_principal(cen, n, int(rng.integers(0, 2**31 - 1)), delta)
    return gerar_extensao(cen, n, rng, delta, sep)


def gerar_extensao(cen, n, rng, delta=2.0, sep=0.0):
    """Gera um banco. cen ∈ {A, D, A2, D2, SEP, B, C, G, E}.
    Devolve dict com itens Likert, itens contínuos (antes da discretização),
    as 22 dimensões em cada versão, o critério y (DASS × 2) e as classes."""
    classes = None
    if cen in ("A", "D", "E"):
        if cen == "E":
            classes = rng.integers(0, 2, n)
            g = np.where(classes == 1, 1.45, -1.45) + 0.55 * rng.standard_normal(n)
        else:
            g = rng.standard_normal(n)
        lam = np.array([LAMBDA[r] for r in ITEM_ROLE])
        X_cont = lam * g[:, None] + np.sqrt(1 - lam ** 2) * rng.standard_normal((n, N_ITEM))
        g_crit = 0.72 * _z(g) + np.sqrt(1 - 0.72 ** 2) * rng.standard_normal(n)
    elif cen in ("A2", "D2", "SEP"):
        L = np.linalg.cholesky(PHI_MF)
        F = rng.standard_normal((n, 4)) @ L.T
        if cen == "SEP":
            classes = (rng.random(n) < 0.5).astype(int)
            v = np.array([1.0, 1.0, -0.5, 0.5])
            u = v / np.sqrt(v @ np.linalg.solve(PHI_MF, v))   # u' Φ⁻¹ u = 1
            F = F + np.where(classes[:, None] == 1, 0.5, -0.5) * sep * u
        f_item = F[:, _F_OF_DIM[ITEM_DIM]]
        X_cont = LAMBDA_MF * f_item + np.sqrt(1 - LAMBDA_MF ** 2) * rng.standard_normal((n, N_ITEM))
        s = F @ _B_CRIT_MF
        g_crit = 0.72 * _z(s) + np.sqrt(1 - 0.72 ** 2) * rng.standard_normal(n)
    elif cen in ("B", "G"):
        classes = rng.permutation(np.arange(n) % 3)
        lat = MU_B[classes] + SD_B * rng.standard_normal((n, 3))
        sign = np.array([np.sign(LAMBDA[r]) if r != "ctl" else 1.0 for r in ITEM_ROLE])
        lam = np.where(ITEM_ROLE == "ctl", 0.05, 0.68)
        f_item = lat[:, _F3_OF_DIM[ITEM_DIM]]
        X_cont = sign * lam * f_item + np.sqrt(1 - lam ** 2) * rng.standard_normal((n, N_ITEM))
        g_crit = 0.72 * _z(lat[:, 0]) + np.sqrt(1 - 0.72 ** 2) * rng.standard_normal(n)
        if cen == "G":   # salto categórico na classe intermediária em lat0 (classe 2)
            g_crit = g_crit + 0.5 * delta * (classes == 2)
    elif cen == "C":
        classes = rng.integers(0, 2, n)
        lat = np.empty((n, 2))
        for c in (0, 1):
            m = classes == c
            lat[m] = rng.multivariate_normal(MU_C[c], COV_C[c], m.sum())
        sign = np.array([np.sign(LAMBDA[r]) if r != "ctl" else 1.0 for r in ITEM_ROLE])
        lam = np.where(ITEM_ROLE == "ctl", 0.05, 0.68)
        X_cont = sign * lam * lat[:, _F2_OF_DIM[ITEM_DIM]] + np.sqrt(1 - lam ** 2) * rng.standard_normal((n, N_ITEM))
        g_crit = 0.72 * _z(lat[:, 0]) + np.sqrt(1 - 0.72 ** 2) * rng.standard_normal(n)
    else:
        raise ValueError(cen)
    assim = cen in ("D", "D2")
    X_items = discretizar(X_cont, assim)
    return {"X_items": X_items, "X_cont": X_cont,
            "dims": dims_de_itens(X_items), "dims_cont": dims_de_itens(X_cont),
            "y": dass_de_criterio(g_crit, rng), "classes": classes}


# ---------------------------------------------------------------------------
# 2. Ferramentas comuns
# ---------------------------------------------------------------------------
def zscore_fit_transform(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (X - mu) / sd, mu, sd


def zscore_transform(X, mu, sd):
    return (X - mu) / sd


def kmeans_sil(Z, k, seed):
    km = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(Z)
    return km.labels_, silhouette_score(Z, km.labels_)


def onehot(lab, k):
    if k == 2:
        return lab.reshape(-1, 1).astype(float)
    return np.eye(k)[lab][:, 1:]


def make_folds(n, k, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return [np.sort(perm[i::k]) for i in range(k)]


def corr_rmsr(A, B):
    iu = np.triu_indices_from(A, 1)
    return float(np.sqrt(np.mean((A[iu] - B[iu]) ** 2)))


def psd(R):
    ev, evec = np.linalg.eigh(R)
    R2 = evec @ np.diag(np.maximum(ev, 1e-5)) @ evec.T
    d = np.sqrt(np.diag(R2))
    return R2 / np.outer(d, d)


def reordenar(Gc, sorted_marg):
    Xc = np.empty_like(Gc)
    Xc[np.argsort(Gc, axis=0), np.arange(Gc.shape[1])] = sorted_marg
    return Xc


def rk_correlacao_intermediaria(raw, rng, n_pop=20000, max_trials=5, max_iter=60):
    """Ruscio & Kaczetow (2008): ajusta a correlação intermediária até que os dados
    gerados, reordenados nas marginais observadas, reproduzam a correlação observada."""
    n, p = raw.shape
    R_alvo = np.corrcoef(raw, rowvar=False)
    Zpop = rng.standard_normal((n_pop, p))                         # números aleatórios comuns
    marg_pop = np.sort(raw[rng.integers(0, n, (n_pop, p)), np.arange(p)], axis=0)
    R_int = R_alvo.copy()
    best_R, best_rmsr = R_int.copy(), np.inf
    rmsr_inicial = None
    mult, trials, it = 1.0, 0, 0
    while trials < max_trials and it < max_iter:
        it += 1
        L = np.linalg.cholesky(psd(R_int) + 1e-10 * np.eye(p))
        Xp = reordenar(Zpop @ L.T, marg_pop)
        R_rep = np.corrcoef(Xp, rowvar=False)
        rmsr = corr_rmsr(R_alvo, R_rep)
        if rmsr_inicial is None:
            rmsr_inicial = rmsr
        if rmsr < best_rmsr:
            best_rmsr, best_R = rmsr, R_int.copy()
            trials = 0
        else:
            mult *= 0.5
            trials += 1
        R_int = best_R + mult * (R_alvo - R_rep)
        np.fill_diagonal(R_int, 1.0)
    return psd(best_R), best_rmsr, rmsr_inicial, it


def l_cop_spearman(raw):
    """Cópula aproximada por Spearman (Micro-bloco 1)."""
    p = raw.shape[1]
    rho_s, _ = stats.spearmanr(raw, axis=0)
    R_lat = 2.0 * np.sin(np.pi * np.nan_to_num(rho_s) / 6.0)
    np.fill_diagonal(R_lat, 1.0)
    ev, evec = np.linalg.eigh(R_lat)
    R_psd = evec @ np.diag(np.maximum(ev, 1e-5)) @ evec.T
    return np.linalg.cholesky(R_psd + 1e-8 * np.eye(p))


def testes_nulos(raw, B, seed, com_rk=True):
    """Silhueta observada (K = 2) contra três nulos de Monte Carlo.
    Devolve p-valores (1 + #{sil_b ≥ sil_obs}) / (B + 1)."""
    rng = np.random.default_rng(seed)
    n, p = raw.shape
    Z, _, _ = zscore_fit_transform(raw)
    _, sil_obs = kmeans_sil(Z, 2, seed)
    sorted_marg = np.sort(raw, axis=0)
    mu, cov = raw.mean(axis=0), np.cov(raw, rowvar=False)
    L_sp = l_cop_spearman(raw)
    out = {"sil_obs": sil_obs}
    if com_rk:
        R_rk, rmsr_rk, rmsr_sp, n_it = rk_correlacao_intermediaria(raw, rng)
        L_rk = np.linalg.cholesky(R_rk + 1e-10 * np.eye(p))
        out.update(rk_rmsr_final=rmsr_rk, rk_rmsr_inicial=rmsr_sp, rk_n_iter=n_it)
    cont = {"gauss": 0, "copula_spearman": 0, "copula_rk": 0}
    for b in range(B):
        Xg = rng.multivariate_normal(mu, cov, n)
        Zg, _, _ = zscore_fit_transform(Xg)
        cont["gauss"] += kmeans_sil(Zg, 2, seed + b)[1] >= sil_obs
        Xc = reordenar(rng.standard_normal((n, p)) @ L_sp.T, sorted_marg)
        Zc, _, _ = zscore_fit_transform(Xc)
        cont["copula_spearman"] += kmeans_sil(Zc, 2, seed + b)[1] >= sil_obs
        if com_rk:
            Xr = reordenar(rng.standard_normal((n, p)) @ L_rk.T, sorted_marg)
            Zr, _, _ = zscore_fit_transform(Xr)
            cont["copula_rk"] += kmeans_sil(Zr, 2, seed + b)[1] >= sil_obs
    for k, v in cont.items():
        if k == "copula_rk" and not com_rk:
            continue
        out["p_" + k] = (1 + int(v)) / (B + 1)
    return out


def gmm_bic_k(Z, cov_type, seed, kmax=3):
    bics = [GaussianMixture(k, covariance_type=cov_type, n_init=N_INIT, random_state=seed,
                            max_iter=500).fit(Z).bic(Z) for k in range(1, kmax + 1)]
    return int(np.argmin(bics) + 1)


def blrt_tied_1v2(Z, B, seed):
    """BLRT paramétrico (McLachlan & Peel, 2000; Nylund et al., 2007) para K = 1 vs. 2, LPA `tied`."""
    rng = np.random.default_rng(seed)
    n = Z.shape[0]

    def lr(X, s):
        g1 = GaussianMixture(1, covariance_type="tied", random_state=s).fit(X)
        g2 = GaussianMixture(2, covariance_type="tied", n_init=N_INIT, random_state=s, max_iter=500).fit(X)
        return 2.0 * n * (g2.score(X) - g1.score(X)), g1

    lr_obs, g1 = lr(Z, seed)
    mu, cov = g1.means_[0], g1.covariances_
    cont = 0
    for b in range(B):
        Xb = rng.multivariate_normal(mu, cov, n)
        cont += lr(Xb, seed + 1 + b)[0] >= lr_obs
    return {"lr_obs": float(lr_obs), "p_blrt": (1 + cont) / (B + 1)}


def resumo_prop(x):
    x = np.asarray(x, dtype=float)
    p = float(x.mean())
    return {"R": int(x.size), "taxa": p, "mcse": float(np.sqrt(p * (1 - p) / x.size))}


def resumo_cont(x):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(1)
    meds = [np.median(rng.choice(x, x.size)) for _ in range(1000)]
    return {"R": int(x.size), "mediana": float(np.median(x)), "q25": float(np.percentile(x, 25)),
            "q75": float(np.percentile(x, 75)), "media": float(x.mean()), "dp": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "mcse_media": float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0,
            "mcse_mediana": float(np.std(meds)), "prop_positivo": float(np.mean(x > 0)),
            "prop_negativo": float(np.mean(x < 0))}


# ---------------------------------------------------------------------------
# 3. Tarefas de cada bloco (uma réplica por chamada; funções de topo para o Windows)
# ---------------------------------------------------------------------------
def tarefa_nulos(args):
    """Blocos tipo1, multifator e separacao: uma réplica de teste de nulos + GMM-BIC."""
    cen, n, seed, B, sep = args
    rng = np.random.default_rng(seed)
    d = gerar(cen, n, rng, sep=sep)
    raw = d["dims"]
    r = testes_nulos(raw, B, seed)
    Z, _, _ = zscore_fit_transform(raw)
    r["gmm_tied_k"] = gmm_bic_k(Z, "tied", seed)
    r["gmm_full_k"] = gmm_bic_k(Z, "full", seed)
    if d["classes"] is not None:
        lab, _ = kmeans_sil(Z, 2, seed)
        r["ari_kmeans"] = float(adjusted_rand_score(d["classes"], lab))
        c = d["classes"]
        dm = Z[c == 1].mean(0) - Z[c == 0].mean(0)
        Sw = (np.cov(Z[c == 0], rowvar=False) * (np.sum(c == 0) - 1)
              + np.cov(Z[c == 1], rowvar=False) * (np.sum(c == 1) - 1)) / (len(c) - 2)
        r["mahalanobis_22d"] = float(np.sqrt(dm @ np.linalg.solve(Sw, dm)))
    r["pc1_var"] = float(np.linalg.eigvalsh(np.corrcoef(raw, rowvar=False))[-1] / raw.shape[1])
    return r


def tarefa_lpa(args):
    cen, versao, n, seed, B = args
    d = gerar(cen, n, np.random.default_rng(seed))
    raw = d["dims"] if versao == "likert" else d["dims_cont"]
    Z, _, _ = zscore_fit_transform(raw)
    r = blrt_tied_1v2(Z, B, seed)
    r["gmm_tied_k"] = gmm_bic_k(Z, "tied", seed)
    r["max_abs_skew"] = float(np.max(np.abs(stats.skew(raw, axis=0))))
    return r


def oof_22d_e_km(X_raw, y, k, seed, corte_y=67, n_folds=5):
    """Estágio 4 sem vazamento (Micro-bloco 2): K-Means, corte de y_bin, padronização e
    penalização estimados só no treino de cada fold. Devolve predições OOF."""
    n = X_raw.shape[0]
    folds = make_folds(n, n_folds, seed)
    prob_base = np.zeros(n)
    prob_plus = np.zeros(n)
    yhat_base = np.zeros(n)
    yhat_plus = np.zeros(n)
    yb = np.zeros(n, dtype=int)
    lab_oof = np.zeros(n, dtype=int)
    p_cluster = np.zeros(n)          # prevalência de y_bin no cluster, estimada no treino
    km_maior = np.zeros(n, dtype=int)  # 1 se o caso caiu no cluster de maior prevalência no treino
    m_oof = np.zeros(n)
    for f_idx, te in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != f_idx])
        Z_tr, mu_tr, sd_tr = zscore_fit_transform(X_raw[tr])
        Z_te = zscore_transform(X_raw[te], mu_tr, sd_tr)
        km = KMeans(n_clusters=k, n_init=10, random_state=seed + f_idx).fit(Z_tr)
        lab_tr, lab_te = km.labels_, km.predict(Z_te)
        thr_y = float(np.percentile(y[tr], corte_y))  # limiar estritamente no treino
        yb_tr = (y[tr] >= thr_y).astype(int)
        yb_te = (y[te] >= thr_y).astype(int)
        # penalização escolhida por CV interna (5 folds) só no treino
        base = LogisticRegressionCV(Cs=LOGIT_C_GRID, cv=5, scoring="neg_log_loss", max_iter=5000)
        plus = clone(base)
        base.fit(Z_tr, yb_tr)
        plus.fit(np.column_stack([Z_tr, onehot(lab_tr, k)]), yb_tr)
        prob_base[te] = base.predict_proba(Z_te)[:, 1]
        prob_plus[te] = plus.predict_proba(np.column_stack([Z_te, onehot(lab_te, k)]))[:, 1]
        # desfecho contínuo: RidgeCV com a mesma lógica
        rb = RidgeCV(alphas=RIDGE_ALPHA_GRID).fit(Z_tr, y[tr])
        rp = RidgeCV(alphas=RIDGE_ALPHA_GRID).fit(np.column_stack([Z_tr, onehot(lab_tr, k)]), y[tr])
        yhat_base[te] = rb.predict(Z_te)
        yhat_plus[te] = rp.predict(np.column_stack([Z_te, onehot(lab_te, k)]))
        yb[te] = yb_te
        lab_oof[te] = lab_te
        prev = np.array([yb_tr[lab_tr == c].mean() if np.any(lab_tr == c) else 0.0 for c in range(k)])
        p_cluster[te] = prev[lab_te]
        km_maior[te] = (lab_te == int(np.argmax(prev))).astype(int)
        if k == 2:
            c0, c1 = km.cluster_centers_
            m_oof[te] = np.sum((Z_te - c0) ** 2, axis=1) - np.sum((Z_te - c1) ** 2, axis=1)
    return {"prob_base": prob_base, "prob_plus": prob_plus, "yhat_base": yhat_base,
            "yhat_plus": yhat_plus, "yb": yb, "lab": lab_oof, "p_cluster": p_cluster,
            "km_maior": km_maior, "m": m_oof}


def r2(y, yhat):
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def perda(yb, pred, w_fn, w_fp=1.0):
    fn = np.sum((yb == 1) & (pred == 0))
    fp = np.sum((yb == 0) & (pred == 1))
    return float((w_fn * fn + w_fp * fp) / yb.size)


def tarefa_perda(args):
    cen, n, seed = args
    d = gerar(cen, n, np.random.default_rng(seed))
    o = oof_22d_e_km(d["dims"], d["y"], 2, seed)
    yb = o["yb"]
    fronteira = np.abs(o["m"]) <= np.percentile(np.abs(o["m"]), 20)
    res = {}
    for w_fn in (2.0, 3.0, 5.0):
        p_star = 1.0 / (1.0 + w_fn)
        regras = {
            # Regra 1: partição rígida; o cluster com maior prevalência de y_bin no treino é "positivo"
            "km_rigido": o["km_maior"],
            # Regra 2 (comparador justo): prevalência do cluster no treino com o limiar de Bayes
            "km_bayes": (o["p_cluster"] >= p_star).astype(int),
            "modelo_22d": (o["prob_base"] >= p_star).astype(int),
        }
        r = {}
        for regiao, m in (("oof", np.ones(n, bool)), ("fronteira_q20", fronteira)):
            L = {k: perda(yb[m], v[m], w_fn) for k, v in regras.items()}
            r[regiao] = {"perda": L,
                         "delta_22d_menos_km_rigido": L["modelo_22d"] - L["km_rigido"],
                         "delta_22d_menos_km_bayes": L["modelo_22d"] - L["km_bayes"]}
        res[f"{int(w_fn)}:1"] = r
    return res


def tarefa_g(args):
    delta, n, seed, cortes = args
    d = gerar("G", n, np.random.default_rng(seed), delta=delta)
    res = {}
    for c in cortes:
        o = oof_22d_e_km(d["dims"], d["y"], 3, seed, corte_y=c)
        yb = o["yb"]
        thr = np.percentile(d["y"], c)
        acima = {int(k): float(np.mean(d["y"][d["classes"] == k] >= thr)) for k in range(3)}
        if 0 < yb.sum() < yb.size:
            dauc = roc_auc_score(yb, o["prob_plus"]) - roc_auc_score(yb, o["prob_base"])
        else:
            dauc = float("nan")
        res[f"p{c}"] = {"delta_auc": float(dauc),
                        "delta_r2": float(r2(d["y"], o["yhat_plus"]) - r2(d["y"], o["yhat_base"])),
                        "prop_acima_por_classe": acima}
    return res


# --------- análogo do CCFI (Ruscio et al., 2010) ---------
def compostos(dims):
    """Quatro indicadores: LESS (sem controles), DERS, ERQ-Supressão e ERQ-Reavaliação invertida."""
    less = [i for i in range(14) if DIMS[i][5] != "ctl"]
    less_v = dims[:, less] * np.array([np.sign(LAMBDA[DIMS[i][5]]) for i in less])
    return np.column_stack([less_v.mean(axis=1), dims[:, 14:20].mean(axis=1), dims[:, 21], -dims[:, 20]])


def mambac(X, rng, n_cortes=50, n_rep=10):
    """MAMBAC com entrada somada: cada indicador como saída, a soma dos demais como entrada."""
    n, p = X.shape
    Zs = (X - X.mean(0)) / X.std(0)
    cortes = np.linspace(25, n - 25, n_cortes).astype(int)
    curvas = []
    for j in range(p):
        entrada = Zs[:, [i for i in range(p) if i != j]].sum(axis=1)
        for _ in range(n_rep):   # desempate aleatório
            ordem = np.lexsort((rng.random(n), entrada))
            saida = Zs[ordem, j]
            cs = np.cumsum(saida)
            tot = cs[-1]
            curvas.append([(tot - cs[c - 1]) / (n - c) - cs[c - 1] / c for c in cortes])
    return np.mean(curvas, axis=0)


def _gerar_rk(raw, n, rng, R_int):
    p = raw.shape[1]
    L = np.linalg.cholesky(R_int + 1e-10 * np.eye(p))
    marg = np.sort(raw[rng.integers(0, raw.shape[0], (n, p)), np.arange(p)], axis=0)
    return reordenar(rng.standard_normal((n, p)) @ L.T, marg)


def tarefa_ccfi(args):
    cen, n, seed, n_comp = args
    rng = np.random.default_rng(seed)
    d = gerar(cen, n, rng)
    X = compostos(d["dims"])
    curva_obs = mambac(X, rng)
    # dados de comparação dimensionais
    R_dim = rk_correlacao_intermediaria(X, rng, n_pop=10000)[0]
    # dados de comparação categóricos: taxa-base pelo K-Means (K = 2) e grupos pelo escore total
    Zx, _, _ = zscore_fit_transform(X)
    lab = KMeans(2, n_init=N_INIT, random_state=seed).fit(Zx).labels_
    tot = Zx.sum(axis=1)
    alto = int(np.argmax([tot[lab == c].mean() for c in (0, 1)]))
    P = float(np.mean(lab == alto))
    n_tax = int(round(P * n))
    ordem = np.argsort(-tot)
    tax, comp = X[ordem[:n_tax]], X[ordem[n_tax:]]
    ok = min(n_tax, n - n_tax) >= 10
    if ok:
        R_t = rk_correlacao_intermediaria(tax, rng, n_pop=5000)[0]
        R_c = rk_correlacao_intermediaria(comp, rng, n_pop=5000)[0]
    c_dim, c_cat = [], []
    for _ in range(n_comp):
        c_dim.append(mambac(_gerar_rk(X, n, rng, R_dim), rng, n_rep=2))
        if ok:
            Xc = np.vstack([_gerar_rk(tax, n_tax, rng, R_t), _gerar_rk(comp, n - n_tax, rng, R_c)])
            c_cat.append(mambac(Xc, rng, n_rep=2))
    rmsr_d = float(np.sqrt(np.mean((curva_obs - np.mean(c_dim, 0)) ** 2)))
    if not ok:
        return {"ccfi": 0.0, "P": P, "rmsr_dim": rmsr_d, "rmsr_cat": float("nan")}
    rmsr_c = float(np.sqrt(np.mean((curva_obs - np.mean(c_cat, 0)) ** 2)))
    return {"ccfi": rmsr_d / (rmsr_d + rmsr_c), "P": P, "rmsr_dim": rmsr_d, "rmsr_cat": rmsr_c}


# ---------------------------------------------------------------------------
# 4. Orquestração
# ---------------------------------------------------------------------------
def executar(func, tarefas, workers, rotulo):
    t0 = time.time()
    print(f"  [{rotulo}] {len(tarefas)} réplicas...", flush=True)
    if workers <= 1:
        res = [func(t) for t in tarefas]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(func, tarefas, chunksize=1))
    print(f"  [{rotulo}] ok em {time.time() - t0:.0f} s", flush=True)
    return res


def resumir_nulos(res):
    out = {}
    for k in ("gauss", "copula_spearman", "copula_rk"):
        if "p_" + k in res[0]:
            out["rejeicao_" + k] = resumo_prop([r["p_" + k] < 0.05 for r in res])
    out["gmm_tied_k1"] = resumo_prop([r["gmm_tied_k"] == 1 for r in res])
    out["gmm_full_k1"] = resumo_prop([r["gmm_full_k"] == 1 for r in res])
    if "ari_kmeans" in res[0]:
        out["ari_kmeans"] = resumo_cont([r["ari_kmeans"] for r in res])
        out["mahalanobis_22d"] = resumo_cont([r["mahalanobis_22d"] for r in res])
    out["pc1_var"] = resumo_cont([r["pc1_var"] for r in res])
    if "rk_rmsr_final" in res[0]:
        out["rk_rmsr_final"] = resumo_cont([r["rk_rmsr_final"] for r in res])
        out["rk_rmsr_inicial"] = resumo_cont([r["rk_rmsr_inicial"] for r in res])
    return out


def bloco_tipo1(cfg, W):
    out = {}
    for i, cen in enumerate(("A", "D")):
        t = [(cen, 300, 710000 + 10000 * i + r, cfg["B"], 0.0) for r in range(cfg["R_tipo1"])]
        out[cen] = resumir_nulos(executar(tarefa_nulos, t, W, f"tipo1 {cen}"))
    return out


def bloco_multifator(cfg, W):
    out = {}
    for i, cen in enumerate(("A2", "D2")):
        t = [(cen, 300, 730000 + 10000 * i + r, cfg["B"], 0.0) for r in range(cfg["R_multi"])]
        out[cen] = resumir_nulos(executar(tarefa_nulos, t, W, f"multifator {cen}"))
    return out


def bloco_separacao(cfg, W):
    out = {}
    for i, s in enumerate(cfg["grade_delta"]):
        t = [("SEP", 300, 750000 + 10000 * i + r, cfg["B"], s) for r in range(cfg["R_sep"])]
        out[f"delta_{s:g}"] = resumir_nulos(executar(tarefa_nulos, t, W, f"separacao Δ={s:g}"))
    return out


def bloco_lpa(cfg, W):
    out = {}
    for i, cen in enumerate(("A", "D")):
        out[cen] = {}
        for versao in ("likert", "continuo"):
            # mesmas sementes nas duas versões: o mesmo banco, antes e depois da discretização
            t = [(cen, versao, 300, 770000 + 10000 * i + r, cfg["B_blrt"]) for r in range(cfg["R_lpa"])]
            res = executar(tarefa_lpa, t, W, f"lpa {cen} {versao}")
            out[cen][versao] = {"rejeicao_blrt": resumo_prop([r["p_blrt"] < 0.05 for r in res]),
                                "bic_tied_k1": resumo_prop([r["gmm_tied_k"] == 1 for r in res]),
                                "max_abs_skew": resumo_cont([r["max_abs_skew"] for r in res])}
    return out


def tarefa_lpa_principal(args):
    """Uma réplica da Tabela 3 com o código do script principal (BLRT com ajuste igual no observado e nas reamostras)."""
    P = _principal()[0]
    return P._lpa_blrt_lmr_single_rep(args)


def bloco_lpa_principal(cfg, W):
    """Refaz a Tabela 3 (LPA diag e tied, BLRT 1 vs 2 e 2 vs 3) sempre com o gerador principal."""
    P = _principal()[0]
    out = {}
    for s_idx, cen in enumerate(("A", "B", "C", "D")):
        t = [(cen, P.RANDOM_STATE + 80000 + 1000 * s_idx + r, 300, cfg["B_blrt"], P.N_INIT_UNIFIED)
             for r in range(cfg["R_lpa_principal"])]
        out[cen] = P.agregar_lpa_blrt(executar(tarefa_lpa_principal, t, W, f"lpa_principal {cen}"),
                                      cfg["R_lpa_principal"])
    return out


def bloco_perda(cfg, W):
    out = {}
    for i, cen in enumerate(("B", "D")):
        t = [(cen, 300, 790000 + 10000 * i + r) for r in range(cfg["R_perda"])]
        res = executar(tarefa_perda, t, W, f"perda {cen}")
        out[cen] = {}
        for razao in res[0]:
            out[cen][razao] = {}
            for regiao in ("oof", "fronteira_q20"):
                rr = [x[razao][regiao] for x in res]
                out[cen][razao][regiao] = {
                    "perda_km_rigido": resumo_cont([x["perda"]["km_rigido"] for x in rr]),
                    "perda_km_bayes": resumo_cont([x["perda"]["km_bayes"] for x in rr]),
                    "perda_22d": resumo_cont([x["perda"]["modelo_22d"] for x in rr]),
                    "delta_22d_menos_km_rigido": resumo_cont([x["delta_22d_menos_km_rigido"] for x in rr]),
                    "delta_22d_menos_km_bayes": resumo_cont([x["delta_22d_menos_km_bayes"] for x in rr]),
                }
    return out


def bloco_g(cfg, W):
    out = {}
    cortes = cfg["cortes_g"]
    for i, delta in enumerate((0.0, 2.0)):
        t = [(delta, 300, 810000 + 10000 * i + r, cortes) for r in range(cfg["R_g"])]
        res = executar(tarefa_g, t, W, f"G δ={delta:g}")
        out[f"delta_{delta:g}"] = {}
        for c in cortes:
            k = f"p{c}"
            out[f"delta_{delta:g}"][k] = {
                "delta_auc": resumo_cont([r[k]["delta_auc"] for r in res if np.isfinite(r[k]["delta_auc"])]),
                "delta_r2": resumo_cont([r[k]["delta_r2"] for r in res]),
                "prop_acima_por_classe": {str(cl): float(np.mean([r[k]["prop_acima_por_classe"][cl] for r in res]))
                                          for cl in range(3)},
            }
    return out


def bloco_ccfi(cfg, W):
    out = {}
    for i, cen in enumerate(("A", "B", "D", "E")):
        t = [(cen, 300, 830000 + 10000 * i + r, cfg["n_comp_ccfi"]) for r in range(cfg["R_ccfi"])]
        res = executar(tarefa_ccfi, t, W, f"ccfi {cen}")
        cc = [r["ccfi"] for r in res]
        out[cen] = {"ccfi": resumo_cont(cc),
                    "prop_categorico": resumo_prop([c > 0.55 for c in cc]),
                    "prop_dimensional": resumo_prop([c < 0.45 for c in cc]),
                    "prop_ambiguo": resumo_prop([0.45 <= c <= 0.55 for c in cc]),
                    "taxa_base": resumo_cont([r["P"] for r in res])}
    return out


BLOCOS = {"tipo1": bloco_tipo1, "multifator": bloco_multifator, "separacao": bloco_separacao,
          "lpa_cont": bloco_lpa, "lpa_principal": bloco_lpa_principal, "perda": bloco_perda, "g_cortes": bloco_g, "ccfi": bloco_ccfi}


# ---------------------------------------------------------------------------
# 5. Tabelas em Markdown (formato brasileiro)
# ---------------------------------------------------------------------------
def br(x, k=1, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    v = 100 * x if pct else x
    s = f"{v:.{k}f}".replace(".", ",").replace("-", "−")
    return s + ("%" if pct else "")


def tp(r):
    return f"{br(r['taxa'], 1, True)} ({br(r['mcse'], 1, True)})"


def md(res, cfg):
    L = ["# Tabelas das simulações complementares", "",
         "Formato: taxa (MCSE). Mediana [IIQ] para quantidades contínuas.", ""]
    if "tipo1" in res:
        L += [f"## Erro Tipo I nos contínuos A e D (R = {cfg['R_tipo1']}; B = {cfg['B']})", "",
              "| Cenário | Nulo gaussiano | Cópula Spearman | Cópula R&K | GMM tied K = 1 | GMM full K = 1 | RMSR R&K (mediana) |",
              "|---|---|---|---|---|---|---|"]
        for c, r in res["tipo1"].items():
            L.append(f"| {c} | {tp(r['rejeicao_gauss'])} | {tp(r['rejeicao_copula_spearman'])} | "
                     f"{tp(r['rejeicao_copula_rk'])} | {tp(r['gmm_tied_k1'])} | {tp(r['gmm_full_k1'])} | "
                     f"{br(r['rk_rmsr_final']['mediana'], 4)} |")
        L.append("")
    if "multifator" in res:
        L += [f"## Contínuos multifatoriais A2 e D2 (R = {cfg['R_multi']}; B = {cfg['B']})", "",
              "| Cenário | Var. PC1 | Nulo gaussiano | Cópula Spearman | Cópula R&K | GMM tied K = 1 | GMM full K = 1 |",
              "|---|---|---|---|---|---|---|"]
        for c, r in res["multifator"].items():
            L.append(f"| {c} | {br(r['pc1_var']['mediana'], 1, True)} | {tp(r['rejeicao_gauss'])} | "
                     f"{tp(r['rejeicao_copula_spearman'])} | {tp(r['rejeicao_copula_rk'])} | "
                     f"{tp(r['gmm_tied_k1'])} | {tp(r['gmm_full_k1'])} |")
        L.append("")
    if "separacao" in res:
        L += [f"## Poder por separação de Mahalanobis (R = {cfg['R_sep']}; B = {cfg['B']})", "",
              "| Δ latente | Δ nas 22 dimensões (mediana) | Cópula Spearman | Cópula R&K | Nulo gaussiano | GMM tied K > 1 | ARI K-Means |",
              "|---|---|---|---|---|---|---|"]
        for c, r in res["separacao"].items():
            a = r.get("ari_kmeans")
            k1 = r["gmm_tied_k1"]
            L.append(f"| {c.split('_')[1].replace('.', ',')} | {br(r['mahalanobis_22d']['mediana'], 2)} | {tp(r['rejeicao_copula_spearman'])} | "
                     f"{tp(r['rejeicao_copula_rk'])} | {tp(r['rejeicao_gauss'])} | "
                     f"{br(1 - k1['taxa'], 1, True)} | "
                     f"{br(a['mediana'], 3) + ' [' + br(a['q25'], 3) + '; ' + br(a['q75'], 3) + ']' if a else '—'} |")
        L.append("")
    if "lpa_cont" in res:
        L += [f"## LPA tied, BLRT K = 1 vs. 2: Likert vs. contínuo (R = {cfg['R_lpa']}; B = {cfg['B_blrt']})", "",
              "| Cenário | Versão | Rejeição BLRT | BIC tied K = 1 | Assimetria absoluta máx. (mediana) |", "|---|---|---|---|---|"]
        for c, rv in res["lpa_cont"].items():
            for v, r in rv.items():
                L.append(f"| {c} | {v} | {tp(r['rejeicao_blrt'])} | {tp(r['bic_tied_k1'])} | "
                         f"{br(r['max_abs_skew']['mediana'], 2)} |")
        L.append("")
    if "lpa_principal" in res:
        L += [f"## LPA no gerador principal, BLRT com ajuste igual no observado e nas reamostras (R = {cfg['R_lpa_principal']}; B = {cfg['B_blrt']})", "",
              "| Cenário | Especificação | BLRT 1 vs. 2 | BLRT 2 vs. 3 | K escolhido pelo BLRT (1 / 2 / 3) |",
              "|---|---|---|---|---|"]
        for c, rc in res["lpa_principal"].items():
            for cov_t, r in rc.items():
                kp = r["selected_k_blrt_prop"]
                f = lambda x: f"{br(x['reject_rate_blrt'], 1, True)} ({br(x['mcse_blrt'], 1, True)})"
                L.append(f"| {c} | {cov_t} | {f(r['1_vs_2'])} | {f(r['2_vs_3'])} | "
                         f"{br(kp['1'], 0, True)} / {br(kp['2'], 0, True)} / {br(kp['3'], 0, True)} |")
        L.append("")
    if "perda" in res:
        L += [f"## Perda decisória em {cfg['R_perda']} bancos (Δ = 22D − K-Means; negativo favorece o 22D)", "",
              "| Cenário | Razão | Região | Perda KM rígido | Perda KM Bayes | Perda 22D | Δ vs. KM rígido: mediana [IIQ]; % < 0 | Δ vs. KM Bayes: mediana [IIQ]; % < 0 |",
              "|---|---|---|---|---|---|---|---|"]
        for c, rr in res["perda"].items():
            for razao, rg in rr.items():
                for regiao, r in rg.items():
                    f = lambda s: f"{br(s['mediana'], 3)} [{br(s['q25'], 3)}; {br(s['q75'], 3)}]; {br(s['prop_negativo'], 0, True)}"
                    L.append(f"| {c} | {razao} | {regiao} | {br(r['perda_km_rigido']['mediana'], 3)} | "
                             f"{br(r['perda_km_bayes']['mediana'], 3)} | {br(r['perda_22d']['mediana'], 3)} | "
                             f"{f(r['delta_22d_menos_km_rigido'])} | {f(r['delta_22d_menos_km_bayes'])} |")
        L.append("")
    if "g_cortes" in res:
        L += [f"## Cenário G: corte de y_bin (R = {cfg['R_g']}; K = 3 sobre o 22D)", "",
              "| δ | Corte | ΔAUC mediano [IIQ]; % > 0 | ΔR² mediano [IIQ] | % acima do corte: classe baixa / alta / intermediária |",
              "|---|---|---|---|---|"]
        for dl, rc in res["g_cortes"].items():
            for c, r in rc.items():
                a, q = r["delta_auc"], r["delta_r2"]
                pa = r["prop_acima_por_classe"]
                L.append(f"| {dl.split('_')[1]} | {c} | {br(a['mediana'], 4)} [{br(a['q25'], 4)}; {br(a['q75'], 4)}]; "
                         f"{br(a['prop_positivo'], 0, True)} | {br(q['mediana'], 4)} [{br(q['q25'], 4)}; {br(q['q75'], 4)}] | "
                         f"{br(pa['0'], 0, True)} / {br(pa['1'], 0, True)} / {br(pa['2'], 0, True)} |")
        L.append("")
    if "ccfi" in res:
        L += [f"## Análogo do CCFI (MAMBAC; R = {cfg['R_ccfi']}; {cfg['n_comp_ccfi']} bancos de comparação de cada tipo)", "",
              "| Cenário | CCFI mediano [IIQ] | % categórico (> 0,55) | % ambíguo | % dimensional (< 0,45) |",
              "|---|---|---|---|---|"]
        for c, r in res["ccfi"].items():
            q = r["ccfi"]
            L.append(f"| {c} | {br(q['mediana'], 3)} [{br(q['q25'], 3)}; {br(q['q75'], 3)}] | "
                     f"{tp(r['prop_categorico'])} | {tp(r['prop_ambiguo'])} | {tp(r['prop_dimensional'])} |")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# 6. Testes unitários
# ---------------------------------------------------------------------------
def run_tests():
    ok = True

    def check(nome, cond, det=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {nome} {det}", flush=True)

    rng = np.random.default_rng(0)
    d = gerar_extensao("D", 3000, rng)
    mal = ITEM_ROLE == "mal"
    piso = np.mean(d["X_items"][:, mal] == ITEM_LO[mal])
    teto = np.mean(d["X_items"][:, mal] == (ITEM_LO + ITEM_K - 1)[mal])
    check("efeito piso em D (≈ 40% na mínima, ≈ 1,5% na máxima)", 0.35 < piso < 0.45 and teto < 0.03,
          f"piso = {piso:.3f}, teto = {teto:.3f}")
    a = gerar_extensao("A", 300, rng)
    check("faixas Likert respeitadas", np.all(a["X_items"] >= ITEM_LO) and np.all(a["X_items"] <= ITEM_LO + ITEM_K - 1))
    v = np.array([1.0, 1.0, -0.5, 0.5])
    u = v / np.sqrt(v @ np.linalg.solve(PHI_MF, v))
    check("Δ de Mahalanobis = 2,0 no espaço latente", abs(np.sqrt((2 * u) @ np.linalg.solve(PHI_MF, 2 * u)) - 2.0) < 1e-12)
    raw = a["dims"]
    R_rk, rm, rm0, _ = rk_correlacao_intermediaria(raw, np.random.default_rng(1), n_pop=20000)
    check("R&K reduz o RMSR da correlação reproduzida", rm < rm0 and rm < 0.01, f"{rm0:.4f} → {rm:.4f}")
    Xc = reordenar(np.random.default_rng(2).standard_normal(raw.shape) @ l_cop_spearman(raw).T, np.sort(raw, 0))
    check("cópula preserva as marginais exatamente", np.allclose(np.sort(Xc, 0), np.sort(raw, 0)))
    m1 = gerar_extensao("A2", 300, np.random.default_rng(5))
    m2 = gerar_extensao("A2", 300, np.random.default_rng(5))
    check("gerador determinístico por semente", np.array_equal(m1["X_items"], m2["X_items"]))
    lam_rng = (np.abs(LAMBDA_MF[ITEM_ROLE != "ctl"]).min(), np.abs(LAMBDA_MF[ITEM_ROLE != "ctl"]).max())
    check("cargas heterogêneas em A2 entre 0,40 e 0,80", 0.40 <= lam_rng[0] and lam_rng[1] <= 0.80,
          f"[{lam_rng[0]:.2f}; {lam_rng[1]:.2f}]")
    g2 = gerar_extensao("G", 3000, np.random.default_rng(3), delta=2.0)
    mg = [g2["y"][g2["classes"] == c].mean() for c in range(3)]
    check("G com δ = 2 é não monotônico (intermediária > alta)", mg[2] > mg[1], f"médias = {np.round(mg, 1)}")
    g1 = gerar_extensao("G", 3000, np.random.default_rng(3), delta=1.0)
    mg1 = [g1["y"][g1["classes"] == c].mean() for c in range(3)]
    check("G com δ = 1 continua monotônico", mg1[0] < mg1[2] < mg1[1], f"médias = {np.round(mg1, 1)}")
    o = oof_22d_e_km(a["dims"], a["y"], 2, 7)
    check("predições OOF em [0, 1]", np.all((o["prob_base"] >= 0) & (o["prob_base"] <= 1)))
    r = blrt_tied_1v2(zscore_fit_transform(a["dims"])[0], 9, 11)
    check("BLRT devolve p em (0, 1]", 0 < r["p_blrt"] <= 1, f"p = {r['p_blrt']:.3f}")
    print("Todos os testes passaram." if ok else "HÁ FALHAS NOS TESTES.", flush=True)
    return ok


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="saida_extensoes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--blocos", default=",".join(BLOCOS))
    ap.add_argument("--smoke-test", action="store_true", help="roda tudo com R e B mínimos (minutos)")
    ap.add_argument("--run-tests", action="store_true", help="só os testes unitários")
    ap.add_argument("--gerador", choices=["extensao", "principal"], default="extensao",
                    help="principal = usa generate_scenario_data() do script principal nos cenários A–G "
                         "(A2, D2 e a grade de separação existem só no gerador da extensão)")
    a = ap.parse_args()
    global GERADOR
    GERADOR = a.gerador
    os.environ["AUDITORIA_GERADOR"] = a.gerador   # herdado pelos processos filhos
    if a.run_tests:
        sys.exit(0 if run_tests() else 1)
    cfg = {"B": 200, "B_blrt": 100, "R_tipo1": 500, "R_multi": 500, "R_sep": 200,
           "grade_delta": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0], "R_lpa": 200, "R_perda": 100,
           "R_g": 100, "cortes_g": [50, 67, 80, 90], "R_ccfi": 100, "n_comp_ccfi": 25,
           "R_lpa_principal": 100}
    if a.smoke_test:
        cfg.update(B=19, B_blrt=9, R_tipo1=4, R_multi=4, R_sep=4, R_lpa=4, R_perda=4, R_g=4,
                   R_ccfi=4, n_comp_ccfi=3, grade_delta=[1.0, 3.0], R_lpa_principal=2)
    os.makedirs(a.out_dir, exist_ok=True)
    caminho = os.path.join(a.out_dir, "resultados_extensoes.json")
    res = json.load(open(caminho, encoding="utf-8")) if os.path.exists(caminho) else {}
    res.setdefault("metadata", {})
    res["metadata"].update({"esquema": VERSAO_ESQUEMA, "gerador": a.gerador, "smoke_test": a.smoke_test, "parametros": cfg,
                            "python": sys.version.split()[0], "plataforma": platform.platform(),
                            "workers": a.workers})
    res["metadata"].setdefault("tempo_s", {})
    print(f"Gerador: {a.gerador}", flush=True)
    print("Testes unitários:", flush=True)
    if not run_tests():
        sys.exit("Testes falharam; nada foi rodado.")
    for nome in [b.strip() for b in a.blocos.split(",") if b.strip()]:
        if nome not in BLOCOS:
            sys.exit(f"Bloco desconhecido: {nome}. Opções: {', '.join(BLOCOS)}")
        print(f"\n== Bloco {nome} ==", flush=True)
        t0 = time.time()
        res[nome] = BLOCOS[nome](cfg, a.workers)
        res["metadata"]["tempo_s"][nome] = round(time.time() - t0, 1)
        with open(caminho, "w", encoding="utf-8") as f:        # grava a cada bloco
            json.dump(res, f, ensure_ascii=False, indent=1)
        with open(os.path.join(a.out_dir, "tabelas_extensoes.md"), "w", encoding="utf-8") as f:
            f.write(md(res, cfg))
    print(f"\nConcluído. Resultados em {caminho}", flush=True)


if __name__ == "__main__":
    main()
