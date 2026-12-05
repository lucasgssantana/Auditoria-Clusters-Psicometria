#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auditoria Reproduzível da Clusterização em Dados Psicométricos (v1.0.1)
===================================================================
"Quando os clusters enganam: um protocolo reproduzível de auditoria da
clusterização em dados psicométricos avaliado por simulação".

Pipeline autocontido de simulação e auditoria metodológica em 5 estágios.
Núcleo validado preservado sem alteração desde a v4:
 - random_state = 42 e n_init = 10 unificado;
 - TreeSHAP com alinhamento IEEE-754 float32->float64 e refinamento float64
   (assert max_err < 1e-9);
 - MICE-PMM com 0,0% de valores fora da escala;
 - decomposição analítica exata de m(x) (< 1e-12);
 - LPA com BLRT (R=100, B_BLRT=100; mesmas configurações de ajuste no observado e nas reamostras);
 - Cenários E, F_A, F_B e benchmark Top-5.

Novidades da v5 (correções cirúrgicas de alto ganho):
 1. Cenário G (controle positivo): mesma topologia de 3 táxons de B (matriz de
    entrada idêntica bit a bit) + salto categórico não monotônico no critério
    (classe intermediária com efeito delta; grade delta em {0; 1,0; 2,0}).
    Pipeline unificado de validade incremental: A-D (K=2), B (K=3) e G (K=3)
    com as MESMAS partições de folds e o MESMO y_bin intrafold; rótulo de
    cluster em codificação one-hot (K-1 colunas); assert de invariância do
    Brier-base entre K=2 e K=3. Quarto comparador não linear 22D
    (HistGradientBoostingRegressor/Classifier).
 2. Regularização por CV aninhada (RidgeCV / LogisticRegressionCV com grade
    logarítmica dentro de cada fold de treino) no modelo 22D e na perda
    assimétrica (2:1, 3:1, 5:1 em B e D), mantendo o l2=5,0 fixo da v4 como
    referência rastreável. Experimento multi-réplica dos Estágios 4 e 5 com
    mediana [IIQ] e MCSE.
 3. Calibração da cópula: Cenário A incluído no bloco n=1000, p=22; nulo
    iterativo de Ruscio & Kaczetow (2008) ao lado da cópula de Spearman
    2*sin(pi*rho_s/6) no Cenário D em n = 300, 600 e 1000 (mesmas réplicas).
 4. Oráculo de Bayes em três níveis (latente; itens contínuos pré-Likert;
    QDA plug-in nos dados Likert observados treinada em amostra independente)
    para B e C, na amostra observada e nas réplicas ADEMP.
 5. Ômega total de McDonald (Zinbarg et al., 2005) via fatoração de eixos
    principais iterada (PAF) na matriz de correlações (nunca PCA) para DERS,
    ERQ e DASS-21; casos-limite com IDs únicos (fronteira escolhida primeiro).
 6. Engenharia: --run-tests, sanitize_psychometric_dataframe() (vírgula
    decimal brasileira), progresso por bloco/cenário com tempo decorrido,
    audit_results.json, SCHEMA.md e requirements.txt.

Semente fixa: random_state = 42.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import linalg, optimize, special, stats
from scipy.spatial.distance import cdist

# Detecção opcional de scikit-learn e shap (com registro explícito de backend)
try:
    import sklearn
    from sklearn.ensemble import RandomForestRegressor as SklearnRFRegressor
    from sklearn.linear_model import Ridge as SklearnRidge
    from sklearn.mixture import GaussianMixture as SklearnGMM
    from sklearn.linear_model import RidgeCV as SklearnRidgeCV
    from sklearn.linear_model import LogisticRegressionCV as SklearnLogitCV
    from sklearn.model_selection import StratifiedKFold as SklearnSKFold
    from sklearn.ensemble import HistGradientBoostingRegressor as SklearnHGBR
    from sklearn.ensemble import HistGradientBoostingClassifier as SklearnHGBC
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

RANDOM_STATE = 42
N_SAMPLES = 300
B_MC = 500
N_BOOT = 100
N_INIT_UNIFIED = 10
ADEMP_R = 100
ADEMP_B_EXT = 200
SENS_R = 50
SENS_B_EXT = 150
LPA_R = 100
LPA_B_BLRT = 100
EF_R = 50
EF_B_EXT = 150
N1000_R = 50
N1000_B_EXT = 150

# --- Novos parâmetros v5 ---
G_DELTA_MAIN = 2.0                  # efeito da classe intermediária no critério (Cenário G)
G_DELTA_GRID = (0.0, 1.0, 2.0)      # grade dose-resposta do salto não monotônico
MULTI_R_STAGE4 = 100                # réplicas do Estágio 4 (validade incremental)
MULTI_R_STAGE5 = 100                # réplicas do Estágio 5 (m(x) vs substitutos); ver --stage5-r
ORACLE_R = 100                      # réplicas do oráculo de Bayes (mesmas sementes ADEMP de B e C)
ORACLE_N_TRAIN = 3000               # amostra independente para a QDA plug-in (teto prático)
COPULA_CAL_R = 50                   # réplicas da calibração da cópula em D (n = 300, 600, 1000)
COPULA_CAL_B_EXT = 150
RK_N_POP = 20000                    # tamanho da população intermediária de Ruscio & Kaczetow (2008)
RK_MAX_TRIALS = 5                   # tentativas sem melhora antes de encerrar (RK, 2008)
RK_MAX_ITER = 60
RIDGE_ALPHA_GRID = np.logspace(-4, 4, 17)   # grade log para RidgeCV (CV aninhada)
LOGIT_C_GRID = np.logspace(-3, 3, 13)       # grade log para LogisticRegressionCV (C = 1/l2)
INNER_FOLDS = 5
L2_FIXED_V4 = 5.0                   # penalização fixa da v4 (mantida como referência rastreável)
HGB_PARAMS = dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                  l2_regularization=1.0, early_stopping=False)

_T0 = time.time()


def _log(msg: str) -> None:
    """Progresso com tempo decorrido (flush imediato para PowerShell/terminais com buffer)."""
    el = time.time() - _T0
    print(f"[auditoria {int(el // 60):02d}:{int(el % 60):02d}] {msg}", flush=True)


def _parallel_map(fn, tasks: List, n_workers: int, label: str) -> List:
    """Mapa paralelo ordenado com progresso a cada ~10% das réplicas."""
    n_t = len(tasks)
    if n_t == 0:
        return []
    t0 = time.time()
    step = max(1, n_t // 10)
    results = [None] * n_t
    if n_workers > 1 and n_t > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            fut = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
            done = 0
            for f in as_completed(fut):
                results[fut[f]] = f.result()
                done += 1
                if done % step == 0 or done == n_t:
                    _log(f"   {label}: {done}/{n_t} réplicas ({time.time() - t0:.0f} s)")
    else:
        for i, t in enumerate(tasks):
            results[i] = fn(t)
            if (i + 1) % step == 0 or i + 1 == n_t:
                _log(f"   {label}: {i + 1}/{n_t} réplicas ({time.time() - t0:.0f} s)")
    return results

# Paleta Okabe-Ito (colorblind-safe)
OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#222222",
    "gray": "#6C757D",
}


# =============================================================================
# 1. DEFINIÇÃO DA ARQUITETURA PSICOMÉTRICA SINTÉTICA (74 + 21 ITENS)
#    Nota: Nomes e mapas de itens reversos são arquiteturas sintéticas
#    inspiradas em LESS-II, DERS-36, ERQ-10 e DASS-21 (não chaves oficiais).
# =============================================================================

LESS_DIMS = [
    ("LESS_01_Invalidacao", True),
    ("LESS_02_Incompreensibilidade", True),
    ("LESS_03_Culpa_Vergonha", True),
    ("LESS_04_Visao_Simplista", False),  # controle negativo / baixa carga
    ("LESS_05_Desvalorizacao", True),
    ("LESS_06_Perda_Controle", True),
    ("LESS_07_Entorpecimento", True),
    ("LESS_08_Racionalidade", False),    # controle negativo / baixa carga
    ("LESS_09_Duracao", True),
    ("LESS_10_Consenso", False),
    ("LESS_11_Aceitacao", False),
    ("LESS_12_Ruminacao", True),
    ("LESS_13_Expressao", False),
    ("LESS_14_Culpa_Alheia", True),
]

DERS_DIMS = [
    ("DERS_01_Nao_Aceitacao", 6, True),
    ("DERS_02_Metas", 5, True),
    ("DERS_03_Impulsos", 6, True),
    ("DERS_04_Consciencia", 6, False),
    ("DERS_05_Estrategias", 8, True),
    ("DERS_06_Clareza", 5, True),
]

ERQ_DIMS = [
    ("ERQ_01_Reavaliacao", 6, False),
    ("ERQ_02_Supressao", 4, True),
]

DASS_DIMS = [
    ("DASS_Depressao", 7),
    ("DASS_Ansiedade", 7),
    ("DASS_Estresse", 7),
]

# Subconjunto balanceado de 10 dimensões para sensibilidade n=300, p=10
SENS_P10_DIMS = [
    "LESS_01_Invalidacao",
    "LESS_03_Culpa_Vergonha",
    "LESS_04_Visao_Simplista",
    "LESS_07_Entorpecimento",
    "LESS_12_Ruminacao",
    "DERS_01_Nao_Aceitacao",
    "DERS_05_Estrategias",
    "DERS_06_Clareza",
    "ERQ_01_Reavaliacao",
    "ERQ_02_Supressao",
]


def build_item_metadata() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Constrói metadados sintéticos dos 74 itens de entrada e 21 de critério."""
    in_rows = []
    idx = 0
    reverse_less_items = {3, 7, 11, 15, 19, 21, 23, 25}  # 8 itens reversos
    for d_name, maladaptive in LESS_DIMS:
        for _ in range(2):
            item_num = idx + 1
            in_rows.append({
                "item": f"LESS_{item_num}",
                "block": "LESS",
                "dim": d_name,
                "scale_min": 1,
                "scale_max": 6,
                "is_reverse": item_num in reverse_less_items,
                "maladaptive": maladaptive,
            })
            idx += 1

    ders_rev_positions = {
        "DERS_02_Metas": {0},
        "DERS_04_Consciencia": {0, 1, 2, 3, 4, 5},
        "DERS_05_Estrategias": {2},
        "DERS_06_Clareza": {0, 1, 2},
    }
    ders_num = 1
    for d_name, n_items, maladaptive in DERS_DIMS:
        revs = ders_rev_positions.get(d_name, set())
        for k in range(n_items):
            in_rows.append({
                "item": f"DERS_{ders_num}",
                "block": "DERS",
                "dim": d_name,
                "scale_min": 1,
                "scale_max": 5,
                "is_reverse": (k in revs),
                "maladaptive": maladaptive,
            })
            ders_num += 1

    erq_num = 1
    for d_name, n_items, maladaptive in ERQ_DIMS:
        for _ in range(n_items):
            in_rows.append({
                "item": f"ERQ_{erq_num}",
                "block": "ERQ",
                "dim": d_name,
                "scale_min": 1,
                "scale_max": 7,
                "is_reverse": False,
                "maladaptive": maladaptive,
            })
            erq_num += 1

    crit_rows = []
    dass_num = 1
    for d_name, n_items in DASS_DIMS:
        for _ in range(n_items):
            crit_rows.append({
                "item": f"DASS_{dass_num}",
                "block": "DASS",
                "dim": d_name,
                "scale_min": 0,
                "scale_max": 3,
            })
            dass_num += 1

    return pd.DataFrame(in_rows), pd.DataFrame(crit_rows)


# =============================================================================
# 2. UTILITÁRIOS DE ÁLGEBRA, CLUSTERIZAÇÃO, MICE-PMM, GMM E TREESHAP EXATO
# =============================================================================

def zscore_fit_transform(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0, ddof=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    return (X - mu) / sd_safe, mu, sd_safe


def zscore_transform(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def adjusted_rand_score_exact(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Índice de Rand Ajustado (Hubert & Arabie, 1985)."""
    lt = np.asarray(labels_true, dtype=int)
    lp = np.asarray(labels_pred, dtype=int)
    n = len(lt)
    if n < 2:
        return 1.0
    _, lt_idx = np.unique(lt, return_inverse=True)
    _, lp_idx = np.unique(lp, return_inverse=True)
    n_t = lt_idx.max() + 1
    n_p = lp_idx.max() + 1
    cont = np.zeros((n_t, n_p), dtype=np.int64)
    np.add.at(cont, (lt_idx, lp_idx), 1)
    sum_comb_c = np.sum(cont * (cont - 1) // 2)
    a = cont.sum(axis=1)
    b = cont.sum(axis=0)
    sum_comb_a = np.sum(a * (a - 1) // 2)
    sum_comb_b = np.sum(b * (b - 1) // 2)
    total_comb = n * (n - 1) / 2.0
    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-15:
        return 1.0 if sum_comb_c == expected else 0.0
    return float((sum_comb_c - expected) / denom)


def align_labels(ref: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Alinha rótulos de cluster via problema linear de atribuição (Hungarian)."""
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    u_r = np.unique(ref)
    u_p = np.unique(pred)
    k = max(len(u_r), len(u_p))
    cost = np.zeros((k, k), dtype=np.int64)
    for i, r in enumerate(u_r):
        for j, p in enumerate(u_p):
            cost[i, j] = -np.sum((ref == r) & (pred == p))
    row_ind, col_ind = optimize.linear_sum_assignment(cost)
    mapping = {}
    for r_i, c_j in zip(row_ind, col_ind):
        if c_j < len(u_p) and r_i < len(u_r):
            mapping[u_p[c_j]] = u_r[r_i]
    out = np.array([mapping.get(x, x) for x in pred], dtype=int)
    return out


def kmeans_pp(X: np.ndarray, k: int, n_init: int = N_INIT_UNIFIED,
              max_iter: int = 300, seed: int = RANDOM_STATE) -> Tuple[np.ndarray, np.ndarray, float]:
    """K-Means++ vetorizado (otimizado para k=2 e geral para k>=2)."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    X_norm2 = np.sum(X * X, axis=1)

    if k == 2:
        Xf = np.asarray(X, dtype=np.float32)
        Xf_norm2 = np.sum(Xf * Xf, axis=1)
        C = np.empty((n_init, 2, p), dtype=np.float32)
        idx0 = rng.integers(0, n, size=n_init)
        C0 = Xf[idx0]
        C[:, 0, :] = C0
        c0_norm2 = np.sum(C0 * C0, axis=1)
        d0_all = np.maximum(Xf_norm2[:, None] + c0_norm2[None, :] - 2.0 * (Xf @ C0.T), 0.0)
        csum = np.cumsum(d0_all, axis=0)
        totals = csum[-1]
        u = rng.random(n_init).astype(np.float32) * totals
        for r in range(n_init):
            if totals[r] <= 1e-12:
                idx1 = int(rng.integers(0, n))
            else:
                idx1 = int(min(np.searchsorted(csum[:, r], u[r]), n - 1))
            C[r, 1] = Xf[idx1]

        prev_assign = np.full((n, n_init), -1, dtype=np.int8)
        for _ in range(max_iter):
            C_flat = C.reshape(2 * n_init, p)
            C_norm2 = np.sum(C_flat * C_flat, axis=1)
            dists = Xf_norm2[:, None] + C_norm2[None, :] - 2.0 * (Xf @ C_flat.T)
            d0 = dists[:, 0::2]
            d1 = dists[:, 1::2]
            assign = (d1 < d0).astype(np.int8)
            if np.array_equal(assign, prev_assign):
                break
            prev_assign = assign
            m0 = (assign == 0).astype(np.float32)
            m1 = (assign == 1).astype(np.float32)
            c0_cnt = m0.sum(axis=0)
            c1_cnt = m1.sum(axis=0)
            s0 = m0.T @ Xf
            s1 = m1.T @ Xf
            valid0 = c0_cnt > 0
            valid1 = c1_cnt > 0
            if np.all(valid0):
                C[:, 0, :] = s0 / c0_cnt[:, None]
            else:
                for r in range(n_init):
                    C[r, 0] = s0[r] / c0_cnt[r] if valid0[r] else Xf[rng.integers(0, n)]
            if np.all(valid1):
                C[:, 1, :] = s1 / c1_cnt[:, None]
            else:
                for r in range(n_init):
                    C[r, 1] = s1[r] / c1_cnt[r] if valid1[r] else Xf[rng.integers(0, n)]

        C_flat = C.reshape(2 * n_init, p)
        C_norm2 = np.sum(C_flat * C_flat, axis=1)
        dists = np.maximum(Xf_norm2[:, None] + C_norm2[None, :] - 2.0 * (Xf @ C_flat.T), 0.0)
        d0 = dists[:, 0::2]
        d1 = dists[:, 1::2]
        min_d = np.minimum(d0, d1)
        inertias = min_d.sum(axis=0)
        best_r = int(np.argmin(inertias))
        best_labels = (d1[:, best_r] < d0[:, best_r]).astype(int)
        # Recompute exact float64 centers from best_labels
        best_centers = np.vstack([
            X[best_labels == 0].mean(axis=0) if np.any(best_labels == 0) else C[best_r, 0].astype(np.float64),
            X[best_labels == 1].mean(axis=0) if np.any(best_labels == 1) else C[best_r, 1].astype(np.float64),
        ])
        if best_centers[0].mean() > best_centers[1].mean():
            best_centers = best_centers[[1, 0]]
            best_labels = 1 - best_labels
        exact_inertia = float(np.sum((X - best_centers[best_labels]) ** 2))
        return best_labels, best_centers, exact_inertia

    # Caso geral k >= 3
    best_inertia = np.inf
    best_labels = np.zeros(n, dtype=int)
    best_centers = np.zeros((k, p), dtype=np.float64)
    for _ in range(n_init):
        centers = np.empty((k, p), dtype=np.float64)
        centers[0] = X[rng.integers(0, n)]
        for c_idx in range(1, k):
            c_norm2 = np.sum(centers[:c_idx] ** 2, axis=1)
            dmat = np.maximum(X_norm2[:, None] + c_norm2[None, :] - 2.0 * (X @ centers[:c_idx].T), 0.0)
            min_sq = dmat.min(axis=1)
            tot = min_sq.sum()
            if tot <= 1e-15:
                centers[c_idx] = X[rng.integers(0, n)]
            else:
                centers[c_idx] = X[rng.choice(n, p=min_sq / tot)]
        prev = np.full(n, -1, dtype=int)
        for _it in range(max_iter):
            c_norm2 = np.sum(centers * centers, axis=1)
            dmat = np.maximum(X_norm2[:, None] + c_norm2[None, :] - 2.0 * (X @ centers.T), 0.0)
            labels = np.argmin(dmat, axis=1)
            if np.array_equal(labels, prev):
                break
            prev = labels
            for c_idx in range(k):
                mask = labels == c_idx
                if np.any(mask):
                    centers[c_idx] = X[mask].mean(axis=0)
                else:
                    centers[c_idx] = X[rng.integers(0, n)]
        c_norm2 = np.sum(centers * centers, axis=1)
        dmat = np.maximum(X_norm2[:, None] + c_norm2[None, :] - 2.0 * (X @ centers.T), 0.0)
        labels = np.argmin(dmat, axis=1)
        inertia = float(np.sum(dmat[np.arange(n), labels]))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers, best_inertia


def silhouette_samples_exact(X: np.ndarray, labels: np.ndarray,
                             D: Optional[np.ndarray] = None) -> np.ndarray:
    """Silhueta individual exata (distância euclidiana, BLAS otimizado)."""
    n = len(labels)
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return np.zeros(n, dtype=np.float64)
    if D is None:
        Xf = np.asarray(X, dtype=np.float32)
        x2 = np.sum(Xf * Xf, axis=1)
        D = np.sqrt(np.maximum(x2[:, None] + x2[None, :] - 2.0 * (Xf @ Xf.T), 0.0))
        np.fill_diagonal(D, 0.0)
    if len(uniq) == 2:
        m0 = (labels == uniq[0])
        n0 = int(m0.sum())
        n1 = n - n0
        if n0 <= 1 or n1 <= 1:
            return np.zeros(n, dtype=np.float64)
        m0_f = m0.astype(D.dtype)
        m1_f = (1.0 - m0_f).astype(D.dtype)
        d_to_0 = D @ m0_f
        d_to_1 = D @ m1_f
        a = np.where(m0, d_to_0 / (n0 - 1), d_to_1 / (n1 - 1))
        b = np.where(m0, d_to_1 / n1, d_to_0 / n0)
        denom = np.maximum(a, b)
        s = np.where(denom > 1e-12, (b - a) / denom, 0.0)
        return s.astype(np.float64)
    s = np.zeros(n, dtype=np.float64)

    for i in range(n):
        c_i = labels[i]
        same = labels == c_i
        cnt = int(same.sum())
        a_i = D[i, same].sum() / (cnt - 1) if cnt > 1 else 0.0
        b_i = np.inf
        for c_other in uniq:
            if c_other == c_i:
                continue
            other = labels == c_other
            b_i = min(b_i, float(D[i, other].mean()))
        denom = max(a_i, b_i)
        s[i] = (b_i - a_i) / denom if denom > 1e-15 else 0.0
    return s


def silhouette_score_exact(X: np.ndarray, labels: np.ndarray,
                           D: Optional[np.ndarray] = None) -> float:
    return float(np.mean(silhouette_samples_exact(X, labels, D=D)))


def _gmm_n_params(k: int, p: int, cov_type: str) -> int:
    weights_p = k - 1
    means_p = k * p
    if cov_type == "full":
        cov_p = k * p * (p + 1) // 2
    elif cov_type == "tied":
        cov_p = p * (p + 1) // 2
    elif cov_type == "diag":
        cov_p = k * p
    elif cov_type == "spherical":
        cov_p = k
    else:
        raise ValueError(cov_type)
    return int(weights_p + means_p + cov_p)


def fit_gmm(X: np.ndarray, k: int, cov_type: str = "full",
            n_init: int = N_INIT_UNIFIED, max_iter: int = 300,
            tol: float = 1e-4, reg_covar: float = 1e-5,
            seed: int = RANDOM_STATE) -> Tuple[np.ndarray, float, bool, float]:
    """
    Ajusta GMM retornando (labels, bic, converged, best_ll).
    Usa sklearn.mixture.GaussianMixture se disponível; caso contrário, EM exato NumPy.
    """
    if HAS_SKLEARN:
        gm = SklearnGMM(
            n_components=k,
            covariance_type=cov_type,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            reg_covar=reg_covar,
            random_state=seed,
        )
        gm.fit(X)
        labels = gm.predict(X)
        bic = float(gm.bic(X))
        best_ll = float(gm.score(X) * X.shape[0])
        return labels, bic, bool(gm.converged_), best_ll

    # Backend exato EM em NumPy
    n, p = X.shape
    rng = np.random.default_rng(seed)
    n_params = _gmm_n_params(k, p, cov_type)

    if k == 1:
        mu = X.mean(axis=0)
        diff = X - mu
        if cov_type in ("full", "tied"):
            cov = (diff.T @ diff) / n + reg_covar * np.eye(p)
            sign, logdet = np.linalg.slogdet(cov)
            inv_cov = np.linalg.inv(cov)
            maha = np.sum((diff @ inv_cov) * diff, axis=1)
            ll = float(-0.5 * np.sum(p * np.log(2.0 * np.pi) + logdet + maha))
        elif cov_type == "diag":
            var = np.var(X, axis=0) + reg_covar
            ll = float(-0.5 * np.sum(p * np.log(2.0 * np.pi) + np.sum(np.log(var)) + np.sum((diff ** 2) / var, axis=1)))
        else:  # spherical
            var = float(np.mean(np.var(X, axis=0))) + reg_covar
            ll = float(-0.5 * np.sum(p * np.log(2.0 * np.pi) + p * np.log(var) + np.sum(diff ** 2, axis=1) / var))
        bic = float(-2.0 * ll + n_params * np.log(n))
        return np.zeros(n, dtype=int), bic, True, ll

    best_ll = -np.inf
    best_labels = np.zeros(n, dtype=int)
    best_conv = False
    log_2pi_p = p * np.log(2.0 * np.pi)

    for r in range(n_init):
        init_labels, means, _ = kmeans_pp(X, k, n_init=1, max_iter=30, seed=int(rng.integers(0, 10**7)))
        weights = np.array([(init_labels == j).sum() + 1.0 for j in range(k)], dtype=np.float64)
        weights /= weights.sum()

        if cov_type == "full":
            covs = np.zeros((k, p, p), dtype=np.float64)
            for j in range(k):
                mask = init_labels == j
                if mask.sum() > 1:
                    d = X[mask] - means[j]
                    covs[j] = (d.T @ d) / mask.sum() + reg_covar * np.eye(p)
                else:
                    covs[j] = np.eye(p)
        elif cov_type == "tied":
            cov_t = np.zeros((p, p), dtype=np.float64)
            for j in range(k):
                mask = init_labels == j
                if mask.sum() > 0:
                    d = X[mask] - means[j]
                    cov_t += d.T @ d
            cov_t = cov_t / n + reg_covar * np.eye(p)
        elif cov_type == "diag":
            vars_d = np.ones((k, p), dtype=np.float64)
            for j in range(k):
                mask = init_labels == j
                if mask.sum() > 1:
                    vars_d[j] = np.var(X[mask], axis=0) + reg_covar
        else:
            vars_s = np.ones(k, dtype=np.float64)
            for j in range(k):
                mask = init_labels == j
                if mask.sum() > 1:
                    vars_s[j] = float(np.mean(np.var(X[mask], axis=0))) + reg_covar

        prev_ll = -np.inf
        converged = False
        log_prob = np.zeros((n, k), dtype=np.float64)

        for _it in range(max_iter):
            # E-step
            if cov_type == "full":
                for j in range(k):
                    c = covs[j]
                    L = np.linalg.cholesky(c)
                    logdet = 2.0 * np.sum(np.log(np.diag(L)))
                    diff = (X - means[j]).T
                    sol = linalg.solve_triangular(L, diff, lower=True, check_finite=False)
                    maha = np.sum(sol * sol, axis=0)
                    log_prob[:, j] = np.log(weights[j] + 1e-300) - 0.5 * (log_2pi_p + logdet + maha)
            elif cov_type == "tied":
                L = np.linalg.cholesky(cov_t)
                logdet = 2.0 * np.sum(np.log(np.diag(L)))
                for j in range(k):
                    diff = (X - means[j]).T
                    sol = linalg.solve_triangular(L, diff, lower=True, check_finite=False)
                    maha = np.sum(sol * sol, axis=0)
                    log_prob[:, j] = np.log(weights[j] + 1e-300) - 0.5 * (log_2pi_p + logdet + maha)
            elif cov_type == "diag":
                for j in range(k):
                    v = vars_d[j]
                    logdet = np.sum(np.log(v))
                    maha = np.sum(((X - means[j]) ** 2) / v, axis=1)
                    log_prob[:, j] = np.log(weights[j] + 1e-300) - 0.5 * (log_2pi_p + logdet + maha)
            else:
                for j in range(k):
                    v = vars_s[j]
                    logdet = p * np.log(v)
                    maha = np.sum((X - means[j]) ** 2, axis=1) / v
                    log_prob[:, j] = np.log(weights[j] + 1e-300) - 0.5 * (log_2pi_p + logdet + maha)

            lse = special.logsumexp(log_prob, axis=1, keepdims=True)
            ll = float(np.sum(lse))
            resp = np.exp(log_prob - lse)

            if abs(ll - prev_ll) < tol * n:
                converged = True
                break
            prev_ll = ll

            # M-step
            nk = resp.sum(axis=0) + 1e-10
            weights = nk / nk.sum()
            means = (resp.T @ X) / nk[:, None]
            if cov_type == "full":
                for j in range(k):
                    d = X - means[j]
                    covs[j] = ((d * resp[:, j:j + 1]).T @ d) / nk[j] + reg_covar * np.eye(p)
            elif cov_type == "tied":
                cov_t = np.zeros((p, p), dtype=np.float64)
                for j in range(k):
                    d = X - means[j]
                    cov_t += (d * resp[:, j:j + 1]).T @ d
                cov_t = cov_t / n + reg_covar * np.eye(p)
            elif cov_type == "diag":
                for j in range(k):
                    d = X - means[j]
                    vars_d[j] = np.sum(resp[:, j:j + 1] * (d ** 2), axis=0) / nk[j] + reg_covar
            else:
                for j in range(k):
                    d = X - means[j]
                    vars_s[j] = float(np.sum(resp[:, j:j + 1] * (d ** 2)) / (nk[j] * p)) + reg_covar

        if ll > best_ll:
            best_ll = ll
            best_labels = np.argmax(resp, axis=1).astype(int)
            best_conv = converged

    bic = float(-2.0 * best_ll + n_params * np.log(n))
    return best_labels, bic, best_conv, best_ll


def mice_pmm_impute(X_miss: np.ndarray, col_bounds: List[Tuple[float, float]],
                    m: int = 5, n_iter: int = 6, donors: int = 5,
                    seed: int = RANDOM_STATE) -> Tuple[List[np.ndarray], float]:
    """
    MICE com Predictive Mean Matching (PMM Tipo 1, van Buuren, 2018).
    Retorna lista de m matrizes imputadas e fração de valores fora dos limites [min, max].
    """
    rng = np.random.default_rng(seed)
    n, p = X_miss.shape
    miss_mask = np.isnan(X_miss)
    miss_cols = [j for j in range(p) if np.any(miss_mask[:, j])]
    imputed_sets = []
    out_of_range = 0
    total_imputed = 0

    for _imp in range(m):
        X_cur = X_miss.copy()
        # Inicialização por sorteio aleatório de valores observados na coluna
        for j in miss_cols:
            obs_vals = X_cur[~miss_mask[:, j], j]
            n_m = int(miss_mask[:, j].sum())
            X_cur[miss_mask[:, j], j] = rng.choice(obs_vals, size=n_m, replace=True)

        for _it in range(n_iter):
            for j in miss_cols:
                obs = ~miss_mask[:, j]
                mis = miss_mask[:, j]
                other = [c for c in range(p) if c != j]
                X_obs = X_cur[obs][:, other]
                y_obs = X_cur[obs, j]
                X_mis = X_cur[mis][:, other]

                # Padronização para regressão Ridge Bayesiana aproximada
                mu_o = X_obs.mean(axis=0)
                sd_o = np.where(X_obs.std(axis=0) > 1e-8, X_obs.std(axis=0), 1.0)
                Xo_s = np.column_stack([np.ones(X_obs.shape[0]), (X_obs - mu_o) / sd_o])
                Xm_s = np.column_stack([np.ones(X_mis.shape[0]), (X_mis - mu_o) / sd_o])

                lam = 1.0
                A = Xo_s.T @ Xo_s + lam * np.eye(Xo_s.shape[1])
                A[0, 0] -= lam
                beta_hat = np.linalg.solve(A, Xo_s.T @ y_obs)
                resid = y_obs - Xo_s @ beta_hat
                df = max(X_obs.shape[0] - Xo_s.shape[1], 1)
                sigma2 = float(np.sum(resid ** 2) / rng.chisquare(df))
                # PMM Tipo 1: beta_hat para obs, beta_star sorteado para mis
                cov_b = sigma2 * np.linalg.inv(A)
                cov_b = 0.5 * (cov_b + cov_b.T) + 1e-10 * np.eye(cov_b.shape[0])
                beta_star = rng.multivariate_normal(beta_hat, cov_b)

                y_hat_obs = Xo_s @ beta_hat
                y_hat_mis = Xm_s @ beta_star

                # Matching dos k=donors doadores observados mais próximos
                new_vals = np.empty(X_mis.shape[0], dtype=np.float64)
                k_d = min(donors, len(y_obs))
                for idx_m, yh in enumerate(y_hat_mis):
                    diffs = np.abs(y_hat_obs - yh)
                    donor_idx = np.argpartition(diffs, k_d - 1)[:k_d]
                    chosen = rng.choice(donor_idx)
                    new_vals[idx_m] = y_obs[chosen]
                X_cur[mis, j] = new_vals

        for j in miss_cols:
            lo, hi = col_bounds[j]
            vals = X_cur[miss_mask[:, j], j]
            total_imputed += len(vals)
            out_of_range += int(np.sum((vals < lo - 1e-12) | (vals > hi + 1e-12)))

        imputed_sets.append(X_cur)

    pct_oor = float(out_of_range / max(total_imputed, 1))
    return imputed_sets, pct_oor


def auc_roc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUC-ROC exato via estatística U de Mann-Whitney."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = yt == 1
    neg = yt == 0
    n1, n0 = int(pos.sum()), int(neg.sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = stats.rankdata(ys)
    u1 = np.sum(ranks[pos]) - n1 * (n1 + 1) / 2.0
    return float(u1 / (n1 * n0))


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Tuple[np.ndarray, float]:
    """Regressão Ridge exata (sem penalizar o intercepto)."""
    if HAS_SKLEARN:
        m = SklearnRidge(alpha=alpha, fit_intercept=True)
        m.fit(X, y)
        return m.coef_.astype(np.float64), float(m.intercept_)
    n, p = X.shape
    mu_x = X.mean(axis=0)
    mu_y = float(y.mean())
    Xc = X - mu_x
    yc = y - mu_y
    A = Xc.T @ Xc + alpha * np.eye(p)
    coef = np.linalg.solve(A, Xc.T @ yc)
    intercept = float(mu_y - np.dot(mu_x, coef))
    return coef, intercept


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Regressão logística com penalização L2 (intercepto não penalizado)."""
    n, p = X.shape
    Xa = np.column_stack([np.ones(n), X])
    w0 = np.zeros(p + 1, dtype=np.float64)

    def loss_grad(w):
        z = np.clip(Xa @ w, -30.0, 30.0)
        pr = special.expit(z)
        nll = -np.sum(y * np.log(pr + 1e-15) + (1.0 - y) * np.log(1.0 - pr + 1e-15))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        grad = Xa.T @ (pr - y)
        grad[1:] += l2 * w[1:]
        return float(nll + reg), grad

    res = optimize.minimize(loss_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return res.x


def predict_logistic_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    Xa = np.column_stack([np.ones(X.shape[0]), X])
    return special.expit(np.clip(Xa @ w, -30.0, 30.0))


def compute_calibration_slope(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Inclinação de calibração (regressão logística de y sobre logit(p))."""
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    w = fit_logistic_l2(logit_p, y_true.astype(np.float64), l2=1e-6)
    return float(w[1])


def cubic_bspline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Base truncada de spline cúbica (1, x, x^2, x^3, (x-t_k)_+^3)."""
    cols = [x, x ** 2, x ** 3]
    for t in knots:
        cols.append(np.maximum(x - t, 0.0) ** 3)
    return np.column_stack(cols)


# =============================================================================
# 3. RANDOM FOREST REGRESSOR + TREESHAP EXATO (LUNDBERG ET AL., 2020)
# =============================================================================

@dataclass
class RegTreeNode:
    feature: int = -1
    threshold: float = 0.0
    left: int = -1
    right: int = -1
    value: float = 0.0
    cover: float = 0.0


def build_reg_cart_tree(X: np.ndarray, y: np.ndarray, max_depth: int = 5,
                        min_samples_leaf: int = 5, max_features: int = 10,
                        rng: np.random.Generator = None) -> List[RegTreeNode]:
    nodes: List[RegTreeNode] = []
    n_tot, p = X.shape

    def _build(idx: np.ndarray, depth: int) -> int:
        nid = len(nodes)
        val = float(np.mean(y[idx]))
        cov = float(len(idx))
        nodes.append(RegTreeNode(value=val, cover=cov))
        if depth >= max_depth or len(idx) < 2 * min_samples_leaf or np.var(y[idx]) < 1e-12:
            return nid

        feats = rng.choice(p, size=min(max_features, p), replace=False)
        best_gain = 1e-12
        best_feat = -1
        best_thr = 0.0
        best_l = None
        best_r = None
        parent_sse = float(np.sum((y[idx] - val) ** 2))

        for f in feats:
            xf = X[idx, f]
            order = np.argsort(xf)
            xs = xf[order]
            ys = y[idx[order]]
            if xs[-1] - xs[0] < 1e-12:
                continue
            csum = np.cumsum(ys)
            csum2 = np.cumsum(ys ** 2)
            tot_s = csum[-1]
            tot_s2 = csum2[-1]
            n_sub = len(ys)

            # Candidatos onde xs[k] < xs[k+1] respeitando min_samples_leaf
            valid_k = np.where(xs[min_samples_leaf - 1: n_sub - min_samples_leaf] <
                               xs[min_samples_leaf: n_sub - min_samples_leaf + 1])[0] + (min_samples_leaf - 1)
            if len(valid_k) == 0:
                continue
            nl = valid_k + 1
            nr = n_sub - nl
            sl = csum[valid_k]
            sr = tot_s - sl
            sse_l = csum2[valid_k] - (sl ** 2) / nl
            sse_r = (tot_s2 - csum2[valid_k]) - (sr ** 2) / nr
            gains = parent_sse - (sse_l + sse_r)
            k_best = int(np.argmax(gains))
            if gains[k_best] > best_gain:
                best_gain = float(gains[k_best])
                best_feat = int(f)
                k_idx = int(valid_k[k_best])
                best_thr = float(0.5 * (xs[k_idx] + xs[k_idx + 1]))
                best_l = idx[order[:k_idx + 1]]
                best_r = idx[order[k_idx + 1:]]

        if best_feat == -1:
            return nid
        nodes[nid].feature = best_feat
        nodes[nid].threshold = best_thr
        nodes[nid].left = _build(best_l, depth + 1)
        nodes[nid].right = _build(best_r, depth + 1)
        return nid

    _build(np.arange(n_tot), 0)
    return nodes


class ExactRandomForestRegressor:
    """Random Forest Regressor com suporte a TreeSHAP exato (Algoritmos 2 e 3)."""
    def __init__(self, n_estimators: int = 80, max_depth: int = 5,
                 min_samples_leaf: int = 5, max_features: Optional[int] = None,
                 seed: int = RANDOM_STATE):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.trees: List[List[RegTreeNode]] = []
        self.sklearn_model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExactRandomForestRegressor":
        n, p = X.shape
        mf = self.max_features if self.max_features is not None else max(1, int(round(np.sqrt(p))))
        if HAS_SKLEARN:
            self.sklearn_model = SklearnRFRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=mf,
                random_state=self.seed,
            )
            self.sklearn_model.fit(X, y)
            # Converte árvores sklearn para RegTreeNode caso shap não esteja instalado
            self.trees = []
            for est in self.sklearn_model.estimators_:
                t = est.tree_
                t_nodes = []
                for i in range(t.node_count):
                    is_leaf = t.children_left[i] == t.children_right[i]
                    t_nodes.append(RegTreeNode(
                        feature=-1 if is_leaf else int(t.feature[i]),
                        threshold=0.0 if is_leaf else float(t.threshold[i]),
                        left=-1 if is_leaf else int(t.children_left[i]),
                        right=-1 if is_leaf else int(t.children_right[i]),
                        value=float(t.value[i, 0, 0]),
                        cover=float(t.weighted_n_node_samples[i]),
                    ))
                self.trees.append(t_nodes)
            return self

        rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n, size=n)
            self.trees.append(build_reg_cart_tree(
                X[boot_idx], y[boot_idx],
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=mf,
                rng=rng,
            ))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.sklearn_model is not None:
            return self.sklearn_model.predict(X)
        preds = np.zeros(X.shape[0], dtype=np.float64)
        for tree in self.trees:
            for i in range(X.shape[0]):
                nid = 0
                while tree[nid].feature != -1:
                    if X[i, tree[nid].feature] <= tree[nid].threshold:
                        nid = tree[nid].left
                    else:
                        nid = tree[nid].right
                preds[i] += tree[nid].value
        return preds / len(self.trees)


def _treeshap_path_dependent_exact(trees: List[List[RegTreeNode]], X: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Algoritmo 2 de Lundberg et al. (2020) — TreeSHAP path-dependent exato.
    Garante erro máximo absoluto de aditividade < 1e-12.
    """
    n, p = X.shape
    phi = np.zeros((n, p), dtype=np.float64)
    n_trees = len(trees)
    expected_val = float(np.mean([t[0].value for t in trees]))

    def extend_path(path, p_z, p_o, p_i):
        l = len(path)
        new_path = [list(el) for el in path]
        new_path.append([p_i, p_z, p_o, 1.0 if l == 0 else 0.0])
        for i in range(l - 1, -1, -1):
            new_path[i + 1][3] += p_o * new_path[i][3] * (i + 1) / (l + 1)
            new_path[i][3] = p_z * new_path[i][3] * (l - i) / (l + 1)
        return new_path

    def unwind_path(path, idx_remove):
        l = len(path) - 1
        out = [list(el) for el in path[:l]]
        n_val = path[l][3]
        pz = path[idx_remove][1]
        po = path[idx_remove][2]
        for i in range(l - 1, -1, -1):
            if po != 0.0:
                t = out[i][3]
                out[i][3] = n_val * (l + 1) / ((i + 1) * po)
                n_val = t - out[i][3] * pz * (l - i) / (l + 1)
            else:
                out[i][3] = (out[i][3] * (l + 1)) / (pz * (l - i))
        for i in range(idx_remove, l):
            out[i][0] = path[i + 1][0]
            out[i][1] = path[i + 1][1]
            out[i][2] = path[i + 1][2]
        return out

    def unwound_sum(path, idx_remove):
        l = len(path) - 1
        total = 0.0
        n_val = path[l][3]
        pz = path[idx_remove][1]
        po = path[idx_remove][2]
        if po != 0.0:
            for i in range(l - 1, -1, -1):
                tmp = n_val / ((i + 1) * po)
                total += tmp
                n_val = path[i][3] - tmp * pz * (l - i)
            total *= (l + 1)
        else:
            for i in range(l - 1, -1, -1):
                total += (path[i][3] * (l + 1)) / (pz * (l - i))
        return total

    for tree in trees:
        for row_i in range(n):
            x = X[row_i]
            phi_row = phi[row_i]

            def recurse(nid: int, path: list, p_z: float, p_o: float, p_i: int):
                m_path = extend_path(path, p_z, p_o, p_i)
                node = tree[nid]
                if node.feature == -1:
                    for k in range(1, len(m_path)):
                        w = unwound_sum(m_path, k)
                        phi_row[m_path[k][0]] += w * (m_path[k][2] - m_path[k][1]) * node.value / n_trees
                else:
                    if x[node.feature] <= node.threshold:
                        hot, cold = node.left, node.right
                    else:
                        hot, cold = node.right, node.left
                    iz, io = 1.0, 1.0
                    k_found = -1
                    for k in range(1, len(m_path)):
                        if m_path[k][0] == node.feature:
                            k_found = k
                            break
                    if k_found != -1:
                        iz = m_path[k_found][1]
                        io = m_path[k_found][2]
                        m_path = unwind_path(m_path, k_found)
                    rh = tree[hot].cover / node.cover
                    rc = tree[cold].cover / node.cover
                    recurse(hot, m_path, iz * rh, io, node.feature)
                    recurse(cold, m_path, iz * rc, 0.0, node.feature)

            recurse(0, [], 1.0, 1.0, -1)

    return phi, expected_val


def _treeshap_interventional_exact(trees: List[List[RegTreeNode]], X: np.ndarray,
                                   X_bg: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Algoritmo 3 de Lundberg et al. (2020) — Interventional TreeSHAP exato
    vetorizado sobre todas as observações X simultaneamente (exatidão < 1e-13).
    """
    n, p = X.shape
    n_bg = X_bg.shape[0]
    n_trees = len(trees)
    phi = np.zeros((n, p), dtype=np.float64)

    max_d = 12
    W = np.zeros((max_d, max_d), dtype=np.float64)
    for m in range(1, max_d):
        for s in range(m):
            W[s, m] = math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)

    bg_preds = np.zeros(n_bg, dtype=np.float64)
    for tree in trees:
        for b in range(n_bg):
            nid = 0
            while tree[nid].feature != -1:
                nid = tree[nid].left if X_bg[b, tree[nid].feature] <= tree[nid].threshold else tree[nid].right
            bg_preds[b] += tree[nid].value
    expected_val = float(np.mean(bg_preds / n_trees))

    scale = 1.0 / (n_trees * n_bg)
    all_idx = np.arange(n, dtype=np.int32)

    for tree in trees:
        # Pré-avalia splits de X para todos os nós internos desta árvore
        node_go_left = {}
        for nid, nd in enumerate(tree):
            if nd.feature != -1:
                node_go_left[nid] = X[:, nd.feature] <= nd.threshold

        for b in range(n_bg):
            zb = X_bg[b]
            x_cnt = [0] * p
            z_cnt = [0] * p

            def rec_vec(nid: int, idx: np.ndarray, n_x: int, n_z: int) -> Tuple[np.ndarray, np.ndarray]:
                node = tree[nid]
                m_len = len(idx)
                if m_len == 0:
                    empty = np.empty(0, dtype=np.float64)
                    return empty, empty
                if node.feature == -1:
                    m_tot = n_x + n_z
                    if m_tot == 0:
                        z0 = np.zeros(m_len, dtype=np.float64)
                        return z0, z0
                    wp = (W[n_x - 1, m_tot] * node.value) if n_x > 0 else 0.0
                    wn = (-W[n_x, m_tot] * node.value) if n_z > 0 else 0.0
                    return np.full(m_len, wp, dtype=np.float64), np.full(m_len, wn, dtype=np.float64)

                f = node.feature
                z_left = zb[f] <= node.threshold
                go_z = node.left if z_left else node.right
                go_other = node.right if z_left else node.left

                x_left = node_go_left[nid][idx]
                same_mask = x_left if z_left else (~x_left)

                if z_cnt[f] > 0:
                    return rec_vec(go_z, idx, n_x, n_z)

                if x_cnt[f] > 0:
                    pos = np.empty(m_len, dtype=np.float64)
                    neg = np.empty(m_len, dtype=np.float64)
                    if np.any(same_mask):
                        ps, ns = rec_vec(go_z, idx[same_mask], n_x, n_z)
                        pos[same_mask] = ps
                        neg[same_mask] = ns
                    diff_mask = ~same_mask
                    if np.any(diff_mask):
                        pd_v, nd_v = rec_vec(go_other, idx[diff_mask], n_x, n_z)
                        pos[diff_mask] = pd_v
                        neg[diff_mask] = nd_v
                    return pos, neg

                pos = np.empty(m_len, dtype=np.float64)
                neg = np.empty(m_len, dtype=np.float64)
                if np.any(same_mask):
                    ps, ns = rec_vec(go_z, idx[same_mask], n_x, n_z)
                    pos[same_mask] = ps
                    neg[same_mask] = ns
                diff_mask = ~same_mask
                if np.any(diff_mask):
                    idx_d = idx[diff_mask]
                    x_cnt[f] += 1
                    px, nx = rec_vec(go_other, idx_d, n_x + 1, n_z)
                    x_cnt[f] -= 1

                    z_cnt[f] += 1
                    pz, nz = rec_vec(go_z, idx_d, n_x, n_z + 1)
                    z_cnt[f] -= 1

                    phi[idx_d, f] += (px + nz) * scale
                    pos[diff_mask] = px + pz
                    neg[diff_mask] = nx + nz
                return pos, neg

            rec_vec(0, all_idx, 0, 0)

    return phi, expected_val


def compute_treeshap(rf: ExactRandomForestRegressor, X: np.ndarray,
                     X_bg: Optional[np.ndarray] = None,
                     mode: str = "tree_path_dependent") -> Tuple[np.ndarray, float, Dict[str, float]]:
    """
    Calcula TreeSHAP exato (usando shap.TreeExplainer se disponível, ou
    Algoritmos 2/3 exatos em NumPy) e impõe assert max_err < 1e-9.
    Alinha precisão float32 com sklearn.RandomForestRegressor para evitar
    divergência de fronteira em limiares de split.
    """
    # Round-trip float32->float64 quando sklearn está ativo: garante comparação IEEE-754
    # bit-a-bit idêntica entre sklearn (_tree.pyx), shap C++ e NumPy 2.0+ (NEP 50).
    X_eval = (
        np.asarray(X, dtype=np.float32).astype(np.float64)
        if rf.sklearn_model is not None else np.asarray(X, dtype=np.float64)
    )
    X_bg_eval = (
        np.asarray(X_bg, dtype=np.float32).astype(np.float64)
        if (X_bg is not None and rf.sklearn_model is not None)
        else (np.asarray(X_bg, dtype=np.float64) if X_bg is not None else None)
    )
    preds = rf.predict(X_eval)
    if HAS_SHAP and rf.sklearn_model is not None:
        try:
            if mode == "tree_path_dependent":
                exp = shap.TreeExplainer(rf.sklearn_model, feature_perturbation="tree_path_dependent")
                phi = np.asarray(exp.shap_values(X_eval, check_additivity=True), dtype=np.float64)
                base = float(np.asarray(exp.expected_value).ravel()[0])
            else:
                exp = shap.TreeExplainer(rf.sklearn_model, data=X_bg_eval, feature_perturbation="interventional")
                phi = np.asarray(exp.shap_values(X_eval, check_additivity=True), dtype=np.float64)
                base = float(np.asarray(exp.expected_value).ravel()[0])
            # Se o acumulador float32 interno do shap C++ exceder 1e-9, refina em float64 exato nas mesmas árvores
            if float(np.max(np.abs(preds - (base + phi.sum(axis=1))))) >= 1e-9:
                if mode == "tree_path_dependent":
                    phi, base = _treeshap_path_dependent_exact(rf.trees, X_eval)
                else:
                    phi, base = _treeshap_interventional_exact(rf.trees, X_eval, X_bg_eval)
        except Exception:
            # Fallback exato sobre as mesmas árvores do sklearn (garante max_err < 1e-12)
            if mode == "tree_path_dependent":
                phi, base = _treeshap_path_dependent_exact(rf.trees, X_eval)
            else:
                phi, base = _treeshap_interventional_exact(rf.trees, X_eval, X_bg_eval)
    else:
        if mode == "tree_path_dependent":
            phi, base = _treeshap_path_dependent_exact(rf.trees, X_eval)
        else:
            phi, base = _treeshap_interventional_exact(rf.trees, X_eval, X_bg_eval)

    abs_err = np.abs(preds - (base + phi.sum(axis=1)))
    max_err = float(np.max(abs_err))
    mean_err = float(np.mean(abs_err))
    median_err = float(np.median(abs_err))
    assert max_err < 1e-9, f"Violação de aditividade TreeSHAP ({mode}): max_err={max_err}"
    return phi, base, {
        "max_err": max_err,
        "mean_abs_err": mean_err,
        "median_abs_err": median_err,
    }


# =============================================================================
# 4. GERADOR DE DADOS DOS 4 CENÁRIOS (ISOLAMENTO A/D + ASSIMETRIA VERIFICADA)
# =============================================================================

def discretize_likert(z: np.ndarray, scale_min: int, scale_max: int,
                      skew: float = 0.0) -> np.ndarray:
    """
    Discretiza variável latente contínua em escala Likert [scale_min, scale_max].
    skew > 0 -> desloca limiares para a direita -> efeito piso (assimetria positiva).
    skew < 0 -> desloca limiares para a esquerda -> efeito teto (assimetria negativa).
    """
    n_cats = scale_max - scale_min + 1
    probs = np.linspace(0.0, 1.0, n_cats + 1)[1:-1]
    if skew > 0.0:
        probs = 1.0 - (1.0 - probs) ** (1.0 + skew)
    elif skew < 0.0:
        probs = probs ** (1.0 + abs(skew))
    thrs = stats.norm.ppf(np.clip(probs, 1e-6, 1.0 - 1e-6))
    cats = np.digitize(z, thrs) + scale_min
    return cats.astype(np.float64)


def generate_scenario_data(scenario: str, item_meta: pd.DataFrame,
                           crit_meta: pd.DataFrame, n: int = N_SAMPLES,
                           seed: int = RANDOM_STATE, g_delta: float = G_DELTA_MAIN) -> Dict:
    """
    Gera matriz de 74 itens de entrada + 21 itens de critério DASS-21 + ground truth.
    v5: Cenário G = topologia de B com a MESMA sequência de sorteios (matriz de entrada
    idêntica bit a bit à de B para a mesma semente); só o efeito da classe 2
    (intermediária em lat0) no critério muda para g_delta (salto não monotônico se
    g_delta > 1,35). Retorna também a matriz latente (lat) e os itens contínuos
    pré-Likert (z_items) para o oráculo de Bayes; nenhum sorteio adicional é feito.
    """
    rng = np.random.default_rng(seed)
    n_in = len(item_meta)
    n_crit = len(crit_meta)
    lat = None

    if scenario in ("A", "D"):
        # Isolamento exato A vs D: mesmas cargas fatoriais e mesma equação de critério.
        # Única diferença: assimetria da discretização Likert (skew_in = 0.0 em A; 1.45 em D).
        g = rng.normal(0.0, 1.0, size=n)
        true_labels = np.zeros(n, dtype=int)
        z_items = np.zeros((n, n_in))
        for j, row in item_meta.iterrows():
            if row["dim"] in ("LESS_04_Visao_Simplista", "LESS_08_Racionalidade"):
                lam = 0.05
            elif row["dim"] == "ERQ_01_Reavaliacao":
                lam = -0.58
            elif not row["maladaptive"]:
                lam = -0.50
            else:
                lam = 0.68
            eps = rng.normal(0.0, np.sqrt(1.0 - lam ** 2), size=n)
            z_true = lam * g + eps
            z_items[:, j] = -z_true if row["is_reverse"] else z_true

        g_crit = 0.72 * g + rng.normal(0.0, np.sqrt(1.0 - 0.72 ** 2), size=n)
        lat = g.reshape(-1, 1)
        skew_in = 0.0 if scenario == "A" else 1.45
        skew_crit = 0.35

    elif scenario in ("B", "G"):
        # Cenário B: Três táxons latentes bem separados (K=3 multidimensional)
        # Cenário G: idem (mesmos sorteios), com salto categórico não monotônico no critério
        counts = [n // 3, n // 3, n - 2 * (n // 3)]
        true_labels = np.concatenate([np.full(c, k) for k, c in enumerate(counts)])
        rng.shuffle(true_labels)
        lat = np.zeros((n, 3))
        centroids_3d = np.array([
            [-1.35, -0.40,  0.95],  # Classe 0: Adaptativa
            [ 1.45,  1.25, -1.05],  # Classe 1: Desregulação global + baixa reavaliação
            [ 0.25, -1.25,  0.15],  # Classe 2: Supressiva / Ruminativa específica
        ])
        for i in range(n):
            lat[i] = centroids_3d[true_labels[i]] + rng.normal(0.0, 0.52, size=3)

        z_items = np.zeros((n, n_in))
        for j, row in item_meta.iterrows():
            dim = row["dim"]
            if dim in ("LESS_04_Visao_Simplista", "LESS_08_Racionalidade"):
                signal = 0.05 * lat[:, 0]
            elif dim in ("DERS_01_Nao_Aceitacao", "DERS_05_Estrategias", "DERS_06_Clareza",
                         "LESS_01_Invalidacao", "LESS_02_Incompreensibilidade", "LESS_03_Culpa_Vergonha"):
                signal = 0.76 * lat[:, 0] + 0.25 * lat[:, 1]
            elif dim in ("ERQ_02_Supressao", "LESS_07_Entorpecimento", "LESS_12_Ruminacao", "LESS_06_Perda_Controle"):
                signal = 0.45 * lat[:, 0] - 0.65 * lat[:, 1]
            elif dim == "ERQ_01_Reavaliacao":
                signal = -0.68 * lat[:, 2] - 0.25 * lat[:, 0]
            elif not row["maladaptive"]:
                signal = -0.55 * lat[:, 0] + 0.30 * lat[:, 2]
            else:
                signal = 0.62 * lat[:, 0]
            z_true = signal + rng.normal(0.0, 0.45, size=n)
            z_items[:, j] = -z_true if row["is_reverse"] else z_true

        tau_2 = 0.35 if scenario == "B" else float(g_delta)
        tau_effect = np.where(true_labels == 1, 1.35, np.where(true_labels == 2, tau_2, -1.10))
        g_crit = 0.65 * tau_effect + 0.30 * lat[:, 0] + rng.normal(0.0, 0.48, size=n)
        skew_in, skew_crit = 0.0, 0.25

    elif scenario == "C":
        # Cenário C: Duas classes sobrepostas com covariâncias distintas (K=2)
        true_labels = rng.integers(0, 2, size=n)
        lat = np.zeros((n, 2))
        centroids_2d = np.array([
            [-0.45,  0.20],
            [ 0.45, -0.20],
        ])
        cov0 = np.array([[1.0, 0.2], [0.2, 0.8]])
        cov1 = np.array([[1.2, -0.3], [-0.3, 1.1]])
        for i in range(n):
            c = cov0 if true_labels[i] == 0 else cov1
            lat[i] = centroids_2d[true_labels[i]] + rng.multivariate_normal([0.0, 0.0], c)

        z_items = np.zeros((n, n_in))
        for j, row in item_meta.iterrows():
            if row["dim"] in ("LESS_04_Visao_Simplista", "LESS_08_Racionalidade"):
                sig = 0.05 * lat[:, 0]
            elif not row["maladaptive"]:
                sig = -0.50 * lat[:, 0] + 0.25 * lat[:, 1]
            else:
                sig = 0.62 * lat[:, 0] + 0.20 * lat[:, 1]
            z_true = sig + rng.normal(0.0, 0.60, size=n)
            z_items[:, j] = -z_true if row["is_reverse"] else z_true

        g_crit = 0.65 * lat[:, 0] + rng.normal(0.0, 0.65, size=n)
        skew_in, skew_crit = 0.0, 0.30

    elif scenario == "E":
        # Cenário E: Distribuição bimodal unidimensional pura em um único fator g (K=2 real 1D)
        true_labels = rng.integers(0, 2, size=n)
        g = np.where(true_labels == 0, -1.45, 1.45) + rng.normal(0.0, 0.55, size=n)
        z_items = np.zeros((n, n_in))
        for j, row in item_meta.iterrows():
            if row["dim"] in ("LESS_04_Visao_Simplista", "LESS_08_Racionalidade"):
                lam = 0.05
            elif row["dim"] == "ERQ_01_Reavaliacao":
                lam = -0.58
            elif not row["maladaptive"]:
                lam = -0.50
            else:
                lam = 0.68
            eps = rng.normal(0.0, np.sqrt(1.0 - lam ** 2), size=n)
            z_true = lam * g + eps
            z_items[:, j] = -z_true if row["is_reverse"] else z_true
        g_crit = 0.72 * g + rng.normal(0.0, np.sqrt(1.0 - 0.72 ** 2), size=n)
        lat = g.reshape(-1, 1)
        skew_in, skew_crit = 0.0, 0.30

    elif scenario in ("F_A", "F_B"):
        # Cenários F_A e F_B: contaminação de 5% de respondentes aleatórios uniformes sobre A ou B
        base_scen = "A" if scenario == "F_A" else "B"
        base_data = generate_scenario_data(base_scen, item_meta, crit_meta, n=n, seed=seed)
        df_raw = base_data["df_raw"].copy()
        df_crit = base_data["df_crit"].copy()
        true_labels = base_data["true_labels"].copy()
        rng_c = np.random.default_rng(seed + 99991)
        n_contam = max(1, int(round(0.05 * n)))
        contam_idx = rng_c.choice(n, size=n_contam, replace=False)
        for _, row in item_meta.iterrows():
            df_raw.loc[contam_idx, row["item"]] = rng_c.integers(
                int(row["scale_min"]), int(row["scale_max"]) + 1, size=n_contam
            ).astype(np.float64)
        for _, row in crit_meta.iterrows():
            df_crit.loc[contam_idx, row["item"]] = rng_c.integers(
                int(row["scale_min"]), int(row["scale_max"]) + 1, size=n_contam
            ).astype(np.float64)
        return {
            "scenario": scenario,
            "df_raw": df_raw,
            "df_crit": df_crit,
            "true_labels": true_labels,
            "contam_idx": contam_idx,
        }

    else:
        raise ValueError(scenario)

    raw_items = np.zeros((n, n_in), dtype=np.float64)
    for j, row in item_meta.iterrows():
        if skew_in > 0.0:
            if row["maladaptive"] and not row["is_reverse"]:
                sk = skew_in
            elif row["maladaptive"] and row["is_reverse"]:
                sk = -skew_in  # após inversão, resulta em efeito piso (assimetria positiva)
            elif (not row["maladaptive"]) and row["is_reverse"]:
                sk = -skew_in * 0.5
            else:
                sk = skew_in * 0.5
        else:
            sk = 0.0
        raw_items[:, j] = discretize_likert(z_items[:, j], int(row["scale_min"]), int(row["scale_max"]), skew=sk)

    crit_items = np.zeros((n, n_crit), dtype=np.float64)
    for j, row in crit_meta.iterrows():
        z_c = 0.75 * g_crit + rng.normal(0.0, np.sqrt(1.0 - 0.75 ** 2), size=n)
        crit_items[:, j] = discretize_likert(z_c, int(row["scale_min"]), int(row["scale_max"]), skew=skew_crit)

    df_raw = pd.DataFrame(raw_items, columns=item_meta["item"].tolist())
    df_crit = pd.DataFrame(crit_items, columns=crit_meta["item"].tolist())
    df_raw.insert(0, "id_registro", np.arange(1001, 1001 + n))

    return {
        "scenario": scenario,
        "df_raw": df_raw,
        "df_crit": df_crit,
        "true_labels": true_labels,
        "lat": lat,
        "z_items": z_items,
    }


def recode_and_aggregate(df_raw: pd.DataFrame, item_meta: pd.DataFrame,
                         skip_reverse_items: Optional[set] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Recodifica itens reversos e agrega as 22 dimensões por média."""
    df_rec = df_raw.drop(columns=["id_registro"]).copy()
    skip = skip_reverse_items or set()
    for _, row in item_meta.iterrows():
        col = row["item"]
        if row["is_reverse"] and col not in skip:
            df_rec[col] = (row["scale_max"] + row["scale_min"]) - df_rec[col]

    dim_names = [d for d, _ in LESS_DIMS] + [d for d, _, _ in DERS_DIMS] + [d for d, _, _ in ERQ_DIMS]
    dims = pd.DataFrame(index=df_rec.index)
    for d_name in dim_names:
        cols = item_meta.loc[item_meta["dim"] == d_name, "item"].tolist()
        dims[d_name] = df_rec[cols].mean(axis=1)
    return df_rec, dims


def compute_dass_dims(df_crit: pd.DataFrame, crit_meta: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df_crit.index)
    for d_name, _ in DASS_DIMS:
        cols = crit_meta.loc[crit_meta["dim"] == d_name, "item"].tolist()
        out[d_name] = df_crit[cols].sum(axis=1) * 2.0
    out["DASS_Total"] = out.sum(axis=1)
    return out


def cronbach_alpha(df_sub: pd.DataFrame) -> float:
    k = df_sub.shape[1]
    if k < 2:
        return np.nan
    item_vars = df_sub.var(axis=0, ddof=1).sum()
    tot_var = df_sub.sum(axis=1).var(ddof=1)
    if tot_var <= 1e-12:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - item_vars / tot_var))


def omega_total_paf(df_sub: pd.DataFrame, n_factors: int = 1, max_iter: int = 1000,
                    tol: float = 1e-9) -> Dict:
    """
    Ômega total de McDonald (McDonald, 1999; Zinbarg, Revelle, Yovel & Li, 2005) a partir
    de fatoração de eixos principais ITERADA (PAF) na matriz de correlações de Pearson
    (fatores comuns; nunca componentes principais). Comunalidades iniciais = SMC.
      omega_t = 1 - sum(psi_i) / (1' R 1),   psi_i = 1 - h_i^2   (invariante à rotação)
    Para 1 fator reporta também omega com variância total implicada pelo modelo:
      (sum lambda)^2 / [(sum lambda)^2 + sum psi].
    """
    X = df_sub.to_numpy(dtype=np.float64)
    p = X.shape[1]
    if p < 3:
        return {"omega_t": None, "note": "não identificado com < 3 itens (usar r_ii/Spearman-Brown)"}
    R = np.corrcoef(X, rowvar=False)
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    try:
        h2 = 1.0 - 1.0 / np.diag(np.linalg.inv(R))
    except np.linalg.LinAlgError:
        h2 = np.max(np.abs(R - np.eye(p)), axis=1)
    h2 = np.clip(h2, 0.005, 0.995)
    converged = False
    it = 0
    L = None
    for it in range(1, max_iter + 1):
        Rr = R.copy()
        np.fill_diagonal(Rr, h2)
        ev, evec = np.linalg.eigh(Rr)
        order = np.argsort(ev)[::-1][:n_factors]
        L = evec[:, order] * np.sqrt(np.maximum(ev[order], 0.0))[None, :]
        h2_new = np.sum(L ** 2, axis=1)
        if np.max(np.abs(h2_new - h2)) < tol:
            h2 = h2_new
            converged = True
            break
        h2 = np.minimum(h2_new, 0.999)
    heywood = bool(np.any(h2 >= 0.999))
    h2c = np.clip(h2, 0.0, 0.999)
    psi = 1.0 - h2c
    omega_t = float(1.0 - np.sum(psi) / np.sum(R))
    out = {
        "omega_t": omega_t,
        "n_factors": int(n_factors),
        "method": "iterated_PAF_on_Pearson_R",
        "converged": converged,
        "n_iter": int(it),
        "heywood": heywood,
        "mean_communality": float(np.mean(h2c)),
    }
    if n_factors == 1 and L is not None:
        lam = L[:, 0] * (1.0 if np.sum(L[:, 0]) >= 0 else -1.0)
        out["omega_model_implied"] = float(np.sum(lam) ** 2 / (np.sum(lam) ** 2 + np.sum(psi)))
        out["min_loading"] = float(np.min(lam))
    return out


# =============================================================================
# 5. ESTÁGIOS DA AUDITORIA (TESTES NULOS, BOOTSTRAP, VALIDADE INCREMENTAL)
# =============================================================================

def _psd_corr(R: np.ndarray, floor: float = 1e-5) -> np.ndarray:
    """Projeção para matriz de correlação positiva definida (autovalores truncados + reescala)."""
    R = 0.5 * (R + R.T)
    ev, evec = np.linalg.eigh(R)
    ev = np.maximum(ev, floor)
    Rp = evec @ np.diag(ev) @ evec.T
    d_inv = 1.0 / np.sqrt(np.diag(Rp))
    return Rp * np.outer(d_inv, d_inv)


def _reorder_to_marginals(G: np.ndarray, sorted_marg: np.ndarray) -> np.ndarray:
    """Atribui, coluna a coluna, os valores marginais ordenados pela ordem dos postos de G."""
    n, p = G.shape
    order = np.argsort(G, axis=0, kind="stable")
    X = np.empty((n, p), dtype=np.float64)
    X[order, np.arange(p)] = sorted_marg
    return X


def ruscio_kaczetow_intermediate_corr(raw_mat: np.ndarray, n_pop: int = RK_N_POP,
                                      max_trials: int = RK_MAX_TRIALS, max_iter: int = RK_MAX_ITER,
                                      seed: int = RANDOM_STATE) -> Dict:
    """
    Algoritmo iterativo de Ruscio & Kaczetow (2008) para gerar dados não normais com
    marginais empíricas preservadas e correlação de Pearson-alvo reproduzida.
    Variante de posto completo (equivalente a N.Factors = 0): a correlação intermediária
    R_int é ajustada iterativamente — R_int <- R_int + m * (R_alvo - R_reproduzida) — numa
    população de n_pop casos com números aleatórios comuns e marginais reamostradas das
    observadas; o multiplicador é reduzido à metade a cada tentativa sem melhora do RMSR
    e o processo termina após max_trials tentativas sem melhora (ou max_iter iterações).
    """
    rng = np.random.default_rng(seed)
    n, p = raw_mat.shape
    R_target = np.nan_to_num(np.corrcoef(raw_mat, rowvar=False), nan=0.0)
    np.fill_diagonal(R_target, 1.0)
    pop_marg = np.sort(np.column_stack([rng.choice(raw_mat[:, j], size=n_pop, replace=True)
                                        for j in range(p)]), axis=0)
    G_pop = rng.standard_normal((n_pop, p))
    tri = np.tril_indices(p, -1)

    def reproduce(R_int: np.ndarray) -> np.ndarray:
        L = np.linalg.cholesky(_psd_corr(R_int) + 1e-10 * np.eye(p))
        Xp = _reorder_to_marginals(G_pop @ L.T, pop_marg)
        Rr = np.nan_to_num(np.corrcoef(Xp, rowvar=False), nan=0.0)
        return Rr

    # Diagnóstico: aproximação de Spearman usada na v4 (mesmos números aleatórios comuns)
    rho_s = np.nan_to_num(stats.spearmanr(raw_mat, axis=0).statistic, nan=0.0)
    R_sp = 2.0 * np.sin(np.pi * np.atleast_2d(rho_s) / 6.0)
    np.fill_diagonal(R_sp, 1.0)
    res_sp = R_target - reproduce(R_sp)
    rmsr_spearman = float(np.sqrt(np.mean(res_sp[tri] ** 2)))

    R_int = R_target.copy()
    best_rmsr, best_R, best_res = np.inf, R_int.copy(), np.zeros_like(R_int)
    trials_wo = 0
    it = 0
    rmsr_first = None
    while trials_wo < max_trials and it < max_iter:
        it += 1
        resid = R_target - reproduce(R_int)
        rmsr = float(np.sqrt(np.mean(resid[tri] ** 2)))
        if rmsr_first is None:
            rmsr_first = rmsr
        if rmsr < best_rmsr:
            best_rmsr, best_R, best_res = rmsr, R_int.copy(), resid
            R_int = R_int + resid
            trials_wo = 0
        else:
            trials_wo += 1
            R_int = best_R + (0.5 ** trials_wo) * best_res
        np.fill_diagonal(R_int, 1.0)
    return {
        "R_intermediate": _psd_corr(best_R),
        "rmsr_final": best_rmsr,
        "rmsr_target_as_input": float(rmsr_first),
        "rmsr_spearman_approx": rmsr_spearman,
        "n_iter": int(it),
        "n_pop": int(n_pop),
    }


def monte_carlo_null_tests(Z: np.ndarray, dims_raw: pd.DataFrame, k: int = 2,
                           B: int = B_MC, n_init: int = N_INIT_UNIFIED,
                           seed: int = RANDOM_STATE, rk_null: bool = False) -> Dict:
    """
    Testes nulos de Monte Carlo com n_init uniforme:
    1) Referência Gaussiana Multivariada (mesma matriz de covariância de Z).
    2) Referência de cópula gaussiana com marginais empíricas preservadas por
       reordenação e correlação latente aproximada a partir de Spearman.
    """
    rng = np.random.default_rng(seed)
    n, p = Z.shape
    labels_obs, _, _ = kmeans_pp(Z, k=k, n_init=n_init, seed=seed)
    sil_obs = silhouette_score_exact(Z, labels_obs)

    # 1) Nulo Gaussiano Multivariado
    cov_z = np.cov(Z, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_z)
    eigvals = np.maximum(eigvals, 1e-6)
    L_gauss = eigvecs @ np.diag(np.sqrt(eigvals))

    # 2) Nulo de Cópula Gaussiana com marginais empíricas + Spearman aproximado
    raw_mat = dims_raw.to_numpy(dtype=np.float64)
    rho_s, _ = stats.spearmanr(raw_mat, axis=0)
    if np.ndim(rho_s) == 0:
        rho_s = np.array([[1.0]])
    rho_s = np.nan_to_num(rho_s, nan=0.0)
    R_lat = 2.0 * np.sin(np.pi * rho_s / 6.0)
    np.fill_diagonal(R_lat, 1.0)
    ev_c, evec_c = np.linalg.eigh(R_lat)
    ev_c = np.maximum(ev_c, 1e-5)
    R_psd = evec_c @ np.diag(ev_c) @ evec_c.T
    d_inv = 1.0 / np.sqrt(np.diag(R_psd))
    R_psd = R_psd * np.outer(d_inv, d_inv)
    L_cop = np.linalg.cholesky(R_psd + 1e-8 * np.eye(p))
    sorted_marginals = np.sort(raw_mat, axis=0)

    sil_gauss = np.empty(B, dtype=np.float64)
    sil_cop = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_b = int(rng.integers(0, 10**7))
        # Gaussiano
        Zg = rng.standard_normal((n, p)) @ L_gauss.T
        Zg, _, _ = zscore_fit_transform(Zg)
        lg, _, _ = kmeans_pp(Zg, k=k, n_init=n_init, seed=s_b)
        sil_gauss[b] = silhouette_score_exact(Zg, lg)

        # Cópula com marginais empíricas (vetorizado)
        Gc = rng.standard_normal((n, p)) @ L_cop.T
        order = np.argsort(Gc, axis=0)
        Xc = np.empty((n, p), dtype=np.float64)
        Xc[order, np.arange(p)] = sorted_marginals
        Zc, _, _ = zscore_fit_transform(Xc)
        lc, _, _ = kmeans_pp(Zc, k=k, n_init=n_init, seed=s_b + 1)
        sil_cop[b] = silhouette_score_exact(Zc, lc)

    p_gauss = float((1 + np.sum(sil_gauss >= sil_obs)) / (B + 1))
    p_cop = float((1 + np.sum(sil_cop >= sil_obs)) / (B + 1))
    mcse_g = float(np.sqrt(p_gauss * (1.0 - p_gauss) / (B + 1)))
    mcse_c = float(np.sqrt(p_cop * (1.0 - p_cop) / (B + 1)))

    rk_out = {}
    if rk_null:
        # v5: nulo iterativo de Ruscio & Kaczetow (2008) com fluxo aleatório SEPARADO
        # (não altera os sorteios dos nulos Gaussiano e Spearman, reprodutíveis vs. v4)
        rk = ruscio_kaczetow_intermediate_corr(raw_mat, seed=seed + 31337)
        L_rk = np.linalg.cholesky(rk["R_intermediate"] + 1e-10 * np.eye(p))
        rng_rk = np.random.default_rng(seed + 41337)
        sil_rk = np.empty(B, dtype=np.float64)
        for b in range(B):
            s_b = int(rng_rk.integers(0, 10**7))
            Xr = _reorder_to_marginals(rng_rk.standard_normal((n, p)) @ L_rk.T, sorted_marginals)
            Zr, _, _ = zscore_fit_transform(Xr)
            lr, _, _ = kmeans_pp(Zr, k=k, n_init=n_init, seed=s_b)
            sil_rk[b] = silhouette_score_exact(Zr, lr)
        p_rk = float((1 + np.sum(sil_rk >= sil_obs)) / (B + 1))
        rk_out = {
            "p_copula_rk": p_rk,
            "mcse_p_copula_rk": float(np.sqrt(p_rk * (1.0 - p_rk) / (B + 1))),
            "sil_copula_rk_mean": float(np.mean(sil_rk)),
            "sil_copula_rk_q95": float(np.quantile(sil_rk, 0.95)),
            "rk_rmsr_final": rk["rmsr_final"],
            "rk_rmsr_target_as_input": rk["rmsr_target_as_input"],
            "rk_rmsr_spearman_approx": rk["rmsr_spearman_approx"],
            "rk_n_iter": rk["n_iter"],
        }

    return {
        **rk_out,
        "sil_obs": float(sil_obs),
        "p_gauss": p_gauss,
        "mcse_p_gauss": mcse_g,
        "sil_gauss_mean": float(np.mean(sil_gauss)),
        "sil_gauss_sd": float(np.std(sil_gauss, ddof=1)),
        "sil_gauss_q95": float(np.quantile(sil_gauss, 0.95)),
        "p_copula": p_cop,
        "mcse_p_copula": mcse_c,
        "sil_copula_mean": float(np.mean(sil_cop)),
        "sil_copula_sd": float(np.std(sil_cop, ddof=1)),
        "sil_copula_q95": float(np.quantile(sil_cop, 0.95)),
    }


def bootstrap_stability_inbag_oob(dims_raw: pd.DataFrame, ref_labels: np.ndarray, k: int = 2,
                                  n_boot: int = N_BOOT, n_init: int = N_INIT_UNIFIED,
                                  seed: int = RANDOM_STATE) -> Dict:
    """
    Estabilidade bootstrap com padronização Z-score reajustada dentro de cada reamostra,
    reportando ARI in-bag, ARI out-of-bag (OOB) e taxa individual de troca OOB.
    """
    rng = np.random.default_rng(seed)
    X_raw = dims_raw.to_numpy(dtype=np.float64)
    n = X_raw.shape[0]
    aris_in = []
    aris_oob = []
    oob_flips = np.zeros(n, dtype=np.float64)
    oob_counts = np.zeros(n, dtype=np.float64)

    for b in range(n_boot):
        idx_in = rng.integers(0, n, size=n)
        in_mask = np.zeros(n, dtype=bool)
        in_mask[idx_in] = True
        idx_oob = np.where(~in_mask)[0]

        Z_in, mu_b, sd_b = zscore_fit_transform(X_raw[idx_in])
        lab_in, centers_b, _ = kmeans_pp(Z_in, k=k, n_init=n_init, seed=seed + b + 1)
        lab_in_al = align_labels(ref_labels[idx_in], lab_in)
        aris_in.append(adjusted_rand_score_exact(ref_labels[idx_in], lab_in_al))

        if len(idx_oob) >= 5:
            Z_oob = zscore_transform(X_raw[idx_oob], mu_b, sd_b)
            # Atribuição OOB aos centroides do bootstrap
            d_oob = cdist(Z_oob, centers_b, metric="sqeuclidean")
            raw_oob = np.argmin(d_oob, axis=1)
            # Alinhamento usando o mesmo mapeamento in-bag -> ref
            mapping = {}
            for orig_c in np.unique(lab_in):
                vals = lab_in_al[lab_in == orig_c]
                mapping[int(orig_c)] = int(stats.mode(vals, keepdims=False).mode)
            lab_oob_al = np.array([mapping.get(int(c), int(c)) for c in raw_oob], dtype=int)
            aris_oob.append(adjusted_rand_score_exact(ref_labels[idx_oob], lab_oob_al))
            oob_counts[idx_oob] += 1.0
            oob_flips[idx_oob] += (lab_oob_al != ref_labels[idx_oob]).astype(np.float64)

    flip_rate = np.divide(oob_flips, oob_counts, out=np.zeros_like(oob_flips), where=oob_counts > 0)
    return {
        "ari_inbag_mean": float(np.mean(aris_in)),
        "ari_inbag_sd": float(np.std(aris_in, ddof=1)),
        "ari_inbag_median": float(np.median(aris_in)),
        "ari_oob_mean": float(np.mean(aris_oob)),
        "ari_oob_sd": float(np.std(aris_oob, ddof=1)),
        "ari_oob_median": float(np.median(aris_oob)),
        "oob_flip_rate": flip_rate,
    }


def _paired_boot_ci(vals_base: np.ndarray, vals_plus: np.ndarray,
                    metric_fn, n_boot: int = 500, seed: int = RANDOM_STATE) -> Tuple[float, float, float]:
    """IC 95% bootstrap pareado para diferença (plus - base)."""
    rng = np.random.default_rng(seed)
    n = len(vals_base)
    diff_obs = float(metric_fn(vals_plus) - metric_fn(vals_base))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = metric_fn(vals_plus[idx]) - metric_fn(vals_base[idx])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return diff_obs, float(lo), float(hi)


def make_cv_folds(n: int, n_folds: int = 5, seed: int = RANDOM_STATE) -> List[np.ndarray]:
    """Partição única de folds (idêntica à v4: primeira chamada de default_rng(seed).permutation)."""
    perm = np.random.default_rng(seed).permutation(n)
    return [np.asarray(f) for f in np.array_split(perm, n_folds)]


def _cluster_design(lab: np.ndarray, k: int) -> np.ndarray:
    """Codificação do rótulo de cluster: K=2 -> 1 coluna 0/1 (idêntico à v4); K>=3 -> one-hot (K-1)."""
    lab = np.asarray(lab, dtype=int)
    if k == 2:
        return lab.astype(np.float64).reshape(-1, 1)
    return np.column_stack([(lab == j).astype(np.float64) for j in range(1, k)])


def fit_ridge_cv(X: np.ndarray, y: np.ndarray, alphas: np.ndarray = RIDGE_ALPHA_GRID,
                 seed: int = RANDOM_STATE) -> Tuple[np.ndarray, float, float]:
    """Ridge com alpha escolhido por CV interna ao fold de treino (RidgeCV, LOO-GCV eficiente)."""
    if HAS_SKLEARN:
        m = SklearnRidgeCV(alphas=alphas, fit_intercept=True)
        m.fit(X, y)
        return m.coef_.astype(np.float64), float(m.intercept_), float(m.alpha_)
    n = X.shape[0]
    folds = make_cv_folds(n, INNER_FOLDS, seed)
    best = (np.inf, alphas[0])
    for a in alphas:
        sse = 0.0
        for fi in range(INNER_FOLDS):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(INNER_FOLDS) if j != fi])
            c, i0 = fit_ridge(X[tr], y[tr], alpha=a)
            sse += float(np.sum((y[te] - X[te] @ c - i0) ** 2))
        if sse < best[0]:
            best = (sse, a)
    c, i0 = fit_ridge(X, y, alpha=best[1])
    return c, i0, float(best[1])


def _logitcv_compat_kwargs() -> Dict:
    """Argumentos explícitos (L2 puro, atributos novos) conforme a versão do scikit-learn, sem FutureWarning."""
    if not HAS_SKLEARN:
        return {}
    import inspect
    params = inspect.signature(SklearnLogitCV).parameters
    kw = {}
    if "l1_ratios" in params and str(params["l1_ratios"].default) == "warn":
        kw["l1_ratios"] = (0.0,)
    if "use_legacy_attributes" in params:
        kw["use_legacy_attributes"] = False
    return kw


_LOGITCV_COMPAT_KW = _logitcv_compat_kwargs()


def fit_logistic_cv(X: np.ndarray, y: np.ndarray, Cs: np.ndarray = LOGIT_C_GRID,
                    seed: int = RANDOM_STATE) -> Tuple[np.ndarray, float]:
    """
    Logística L2 com C = 1/l2 escolhido por CV estratificada interna ao fold de treino
    (LogisticRegressionCV, log-loss). Retorna w = [intercepto, coefs] e o l2 selecionado.
    Parametrização equivalente a fit_logistic_l2 (NLL somada + 0,5*l2*||w||^2).
    """
    y = np.asarray(y, dtype=int)
    if HAS_SKLEARN:
        kw = dict(Cs=Cs, cv=SklearnSKFold(INNER_FOLDS, shuffle=True, random_state=seed),
                  scoring="neg_log_loss", solver="lbfgs", max_iter=5000, refit=True)
        kw.update(_LOGITCV_COMPAT_KW)
        m = SklearnLogitCV(**kw)
        m.fit(X, y)
        w = np.concatenate([np.atleast_1d(m.intercept_), m.coef_.ravel()]).astype(np.float64)
        return w, float(1.0 / float(np.atleast_1d(m.C_)[0]))
    rng = np.random.default_rng(seed)
    idx1, idx0 = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
    folds = [np.concatenate([a, b]) for a, b in zip(np.array_split(idx1, INNER_FOLDS),
                                                    np.array_split(idx0, INNER_FOLDS))]
    best = (np.inf, 1.0 / Cs[0])
    for C in Cs:
        l2 = 1.0 / C
        ll = 0.0
        for fi in range(INNER_FOLDS):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(INNER_FOLDS) if j != fi])
            w = fit_logistic_l2(X[tr], y[tr].astype(np.float64), l2=l2)
            pr = np.clip(predict_logistic_proba(X[te], w), 1e-15, 1 - 1e-15)
            ll -= float(np.sum(y[te] * np.log(pr) + (1 - y[te]) * np.log(1 - pr)))
        if ll < best[0]:
            best = (ll, l2)
    return fit_logistic_l2(X, y.astype(np.float64), l2=best[1]), float(best[1])


def _hgb_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, task: str, seed: int) -> np.ndarray:
    """4º comparador não linear 22D: HistGradientBoosting (fallback: RF NumPy exato)."""
    if HAS_SKLEARN:
        if task == "reg":
            m = SklearnHGBR(random_state=seed, **HGB_PARAMS)
            m.fit(Xtr, ytr)
            return m.predict(Xte).astype(np.float64)
        m = SklearnHGBC(random_state=seed, **HGB_PARAMS)
        m.fit(Xtr, ytr.astype(int))
        return m.predict_proba(Xte)[:, 1].astype(np.float64)
    rf = ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5, seed=seed)
    rf.fit(Xtr, ytr.astype(np.float64))
    pr = rf.predict(Xte)
    return pr if task == "reg" else np.clip(pr, 0.01, 0.99)


IV_COMPARATORS = ("linear", "bspline", "model_22d", "model_22d_fixed_l2", "hgb_22d")


def incremental_validity_audit_leakfree(dims_raw: pd.DataFrame, dass_total: np.ndarray,
                                        k: int = 2, n_folds: int = 5,
                                        seed: int = RANDOM_STATE,
                                        folds: Optional[List[np.ndarray]] = None,
                                        n_boot_ci: int = 500,
                                        include_hgb: bool = True) -> Dict:
    """
    Validade incremental estritamente sem vazamento (CV externa de 5 folds), v5:
    - Padronização Z-score, K-Means e limiar do percentil 67 de y_bin calculados
      EXCLUSIVAMENTE no fold de treino e aplicados ao teste (como na v4).
    - Partição de folds explícita (make_cv_folds) e compartilhada entre cenários/K.
    - Rótulo de cluster em one-hot (K-1 colunas; K=2 idêntico à v4).
    - Comparadores: (1) Linear; (2) B-spline cúbica; (3) modelo 22D com regularização
      por CV aninhada (RidgeCV / LogisticRegressionCV, grade log no treino);
      (3b) modelo 22D com l2 fixo da v4 (referência rastreável);
      (4) HistGradientBoosting 22D (não linear multivariado forte).
    - Os modelos "base" não usam o rótulo de cluster: suas predições independem de K
      (assert de invariância do Brier-base aplicado no pipeline unificado).
    """
    X_raw = dims_raw.to_numpy(dtype=np.float64)
    y = np.asarray(dass_total, dtype=np.float64)
    n = len(y)
    if folds is None:
        folds = make_cv_folds(n, n_folds, seed)
    n_folds = len(folds)

    sign_vec = np.array(
        [1.0 if m else -1.0 for _, m in LESS_DIMS]
        + [1.0 if m else -1.0 for _, _, m in DERS_DIMS]
        + [1.0 if m else -1.0 for _, _, m in ERQ_DIMS],
        dtype=np.float64,
    )
    if X_raw.shape[1] != len(sign_vec):
        raise ValueError("incremental_validity_audit_leakfree requer as 22 dimensões completas")

    # OLS na amostra completa vs escore linear simples (contraste didático; F parcial com K-1 gl)
    Z_all, _, _ = zscore_fit_transform(X_raw)
    lab_all, _, _ = kmeans_pp(Z_all, k=k, n_init=N_INIT_UNIFIED, seed=seed)
    score_all = (Z_all * sign_vec).mean(axis=1)
    X_lin0 = np.column_stack([np.ones(n), score_all])
    X_lin1 = np.column_stack([np.ones(n), score_all, _cluster_design(lab_all, k)])
    b0 = np.linalg.lstsq(X_lin0, y, rcond=None)[0]
    b1 = np.linalg.lstsq(X_lin1, y, rcond=None)[0]
    rss0 = float(np.sum((y - X_lin0 @ b0) ** 2))
    rss1 = float(np.sum((y - X_lin1 @ b1) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    df1 = k - 1
    df2 = n - X_lin1.shape[1]
    f_stat = ((rss0 - rss1) / df1) / (rss1 / df2)
    p_f_ols = float(1.0 - stats.f.cdf(f_stat, df1, df2))

    names = ["lin", "spl", "m22", "m22f"] + (["hgb"] if include_hgb else [])
    oof_y_bin = np.zeros(n, dtype=int)
    oof_reg = {f"{nm}_{v}": np.zeros(n) for nm in names for v in ("base", "plus")}
    oof_clf = {f"{nm}_{v}": np.zeros(n) for nm in names for v in ("base", "plus")}
    sel_alpha = {"base": [], "plus": []}
    sel_l2 = {"base": [], "plus": []}

    for f_idx in range(n_folds):
        te = folds[f_idx]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])

        Z_tr, mu_tr, sd_tr = zscore_fit_transform(X_raw[tr])
        Z_te = zscore_transform(X_raw[te], mu_tr, sd_tr)
        lab_tr, centers_tr, _ = kmeans_pp(Z_tr, k=k, n_init=N_INIT_UNIFIED, seed=seed + 100 + f_idx)
        lab_te = np.argmin(cdist(Z_te, centers_tr, metric="sqeuclidean"), axis=1)

        thr_y = float(np.percentile(y[tr], 67))
        yb_tr = (y[tr] >= thr_y).astype(int)
        yb_te = (y[te] >= thr_y).astype(int)
        oof_y_bin[te] = yb_te

        s_tr = (Z_tr * sign_vec).mean(axis=1)
        s_te = (Z_te * sign_vec).mean(axis=1)
        s_mu, s_sd = float(s_tr.mean()), max(float(s_tr.std()), 1e-8)
        s_tr_z = (s_tr - s_mu) / s_sd
        s_te_z = (s_te - s_mu) / s_sd
        knots = np.quantile(s_tr_z, [0.25, 0.50, 0.75])
        sp_tr_z, sp_mu, sp_sd = zscore_fit_transform(cubic_bspline_basis(s_tr_z, knots))
        sp_te_z = zscore_transform(cubic_bspline_basis(s_te_z, knots), sp_mu, sp_sd)

        c_tr = _cluster_design(lab_tr, k)
        c_te = _cluster_design(lab_te, k)

        feats = {
            "lin": (s_tr_z.reshape(-1, 1), s_te_z.reshape(-1, 1)),
            "spl": (sp_tr_z, sp_te_z),
            "m22": (Z_tr, Z_te),
        }
        fixed_reg = {"lin": 1e-4, "spl": 1.0}
        fixed_clf = {"lin": 1e-2, "spl": 1.0}
        for nm, (Ftr, Fte) in feats.items():
            for v in ("base", "plus"):
                Xtr_m = Ftr if v == "base" else np.column_stack([Ftr, c_tr])
                Xte_m = Fte if v == "base" else np.column_stack([Fte, c_te])
                if nm in fixed_reg:
                    coef, inter = fit_ridge(Xtr_m, y[tr], alpha=fixed_reg[nm])
                    oof_reg[f"{nm}_{v}"][te] = Xte_m @ coef + inter
                    w = fit_logistic_l2(Xtr_m, yb_tr.astype(np.float64), l2=fixed_clf[nm])
                    oof_clf[f"{nm}_{v}"][te] = predict_logistic_proba(Xte_m, w)
                else:
                    # (3b) referência v4: alpha=10 (Ridge) e l2=5,0 (LogL2) fixos
                    coef, inter = fit_ridge(Xtr_m, y[tr], alpha=10.0)
                    oof_reg[f"m22f_{v}"][te] = Xte_m @ coef + inter
                    w = fit_logistic_l2(Xtr_m, yb_tr.astype(np.float64), l2=L2_FIXED_V4)
                    oof_clf[f"m22f_{v}"][te] = predict_logistic_proba(Xte_m, w)
                    # (3) CV aninhada no treino
                    coef, inter, a_sel = fit_ridge_cv(Xtr_m, y[tr], seed=seed + 500 + f_idx)
                    oof_reg[f"m22_{v}"][te] = Xte_m @ coef + inter
                    w, l2_sel = fit_logistic_cv(Xtr_m, yb_tr, seed=seed + 600 + f_idx)
                    oof_clf[f"m22_{v}"][te] = predict_logistic_proba(Xte_m, w)
                    sel_alpha[v].append(a_sel)
                    sel_l2[v].append(l2_sel)
                    if include_hgb:
                        oof_reg[f"hgb_{v}"][te] = _hgb_predict(Xtr_m, y[tr], Xte_m, "reg", seed + 700 + f_idx)
                        oof_clf[f"hgb_{v}"][te] = _hgb_predict(Xtr_m, yb_tr, Xte_m, "clf", seed + 800 + f_idx)

    boot_idx = (np.random.default_rng(seed + 777).integers(0, n, size=(n_boot_ci, n))
                if n_boot_ci > 0 else None)
    tss_y = float(np.sum((y - y.mean()) ** 2))

    def eval_comparator(prefix: str) -> Dict:
        yb_p = oof_reg[f"{prefix}_base"]
        yp_p = oof_reg[f"{prefix}_plus"]
        pb = oof_clf[f"{prefix}_base"]
        pp = oof_clf[f"{prefix}_plus"]
        r2_b = float(1.0 - np.sum((y - yb_p) ** 2) / tss_y)
        r2_p = float(1.0 - np.sum((y - yp_p) ** 2) / tss_y)
        auc_b = auc_roc_exact(oof_y_bin, pb)
        auc_p = auc_roc_exact(oof_y_bin, pp)
        brier_b = float(np.mean((oof_y_bin - pb) ** 2))
        brier_p = float(np.mean((oof_y_bin - pp) ** 2))
        out = {
            "r2_base": r2_b, "r2_plus": r2_p, "delta_r2": float(r2_p - r2_b),
            "auc_base": float(auc_b), "auc_plus": float(auc_p), "delta_auc": float(auc_p - auc_b),
            "brier_base": brier_b, "brier_plus": brier_p, "delta_brier": float(brier_p - brier_b),
            "cal_slope_base": compute_calibration_slope(oof_y_bin, pb),
            "cal_slope_plus": compute_calibration_slope(oof_y_bin, pp),
        }
        if boot_idx is not None:
            B_ci = boot_idx.shape[0]
            dr2_boot = np.empty(B_ci)
            dauc_boot = np.empty(B_ci)
            dbrier_boot = np.empty(B_ci)
            for bi in range(B_ci):
                idx = boot_idx[bi]
                yt_i = y[idx]
                tss_i = max(float(np.sum((yt_i - yt_i.mean()) ** 2)), 1e-12)
                dr2_boot[bi] = (np.sum((yt_i - yb_p[idx]) ** 2) - np.sum((yt_i - yp_p[idx]) ** 2)) / tss_i
                ybi = oof_y_bin[idx]
                dauc_boot[bi] = auc_roc_exact(ybi, pp[idx]) - auc_roc_exact(ybi, pb[idx])
                dbrier_boot[bi] = float(np.mean((ybi - pp[idx]) ** 2) - np.mean((ybi - pb[idx]) ** 2))
            out["delta_r2_ci95"] = [float(np.quantile(dr2_boot, 0.025)), float(np.quantile(dr2_boot, 0.975))]
            out["delta_auc_ci95"] = [float(np.quantile(dauc_boot, 0.025)), float(np.quantile(dauc_boot, 0.975))]
            out["delta_brier_ci95"] = [float(np.quantile(dbrier_boot, 0.025)), float(np.quantile(dbrier_boot, 0.975))]
        return out

    res = {
        "k": int(k),
        "cluster_coding": "binary_0_1" if k == 2 else f"one_hot_{k - 1}_columns",
        "ols_insample_linear": {
            "r2_base": float(1.0 - rss0 / tss),
            "r2_plus": float(1.0 - rss1 / tss),
            "delta_r2": float((rss0 - rss1) / tss),
            "df_num": int(df1),
            "p_value": p_f_ols,
        },
        "linear": eval_comparator("lin"),
        "bspline": eval_comparator("spl"),
        "model_22d": eval_comparator("m22"),
        "model_22d_fixed_l2": eval_comparator("m22f"),
        "nested_cv_selection": {
            "ridge_alpha_grid": [float(a) for a in RIDGE_ALPHA_GRID],
            "logit_C_grid": [float(c) for c in LOGIT_C_GRID],
            "ridge_alpha_selected_base": [float(a) for a in sel_alpha["base"]],
            "ridge_alpha_selected_plus": [float(a) for a in sel_alpha["plus"]],
            "logit_l2_selected_base": [float(a) for a in sel_l2["base"]],
            "logit_l2_selected_plus": [float(a) for a in sel_l2["plus"]],
            "l2_fixed_v4": L2_FIXED_V4,
        },
        "y_bin_prevalence_oof": float(np.mean(oof_y_bin)),
    }
    if include_hgb:
        res["hgb_22d"] = eval_comparator("hgb")
        res["hgb_params"] = dict(HGB_PARAMS)
    res["_oof_base_probs"] = {nm: oof_clf[f"{nm}_base"].copy() for nm in names}
    res["_oof_y_bin"] = oof_y_bin.copy()
    return res


# =============================================================================
# 6. AUDITORIA DE UM CENÁRIO COMPLETO
# =============================================================================

def run_scenario_audit(scenario: str, item_meta: pd.DataFrame, crit_meta: pd.DataFrame) -> Dict:
    data = generate_scenario_data(scenario, item_meta, crit_meta, n=N_SAMPLES, seed=RANDOM_STATE)
    df_raw = data["df_raw"]
    df_crit = data["df_crit"]
    true_labels = data["true_labels"]
    # v5: passagem obrigatória pelo saneador (deve ser identidade em dados sintéticos limpos)
    df_raw_s, san_rep = sanitize_psychometric_dataframe(df_raw, item_meta)
    assert san_rep["n_cells_changed"] == 0 and df_raw_s.equals(df_raw), "Saneador alterou dados limpos"

    df_rec, dims_raw = recode_and_aggregate(df_raw, item_meta)
    dass = compute_dass_dims(df_crit, crit_meta)
    Z, mu_z, sd_z = zscore_fit_transform(dims_raw.to_numpy(dtype=np.float64))

    # Verificação de assimetria (especialmente Cenário D)
    mal_cols = item_meta.loc[item_meta["maladaptive"], "item"].tolist()
    skew_mal_items = [float(stats.skew(df_rec[c].to_numpy())) for c in mal_cols]
    mean_skew_mal = float(np.mean(skew_mal_items))
    min_cat_prop = float(np.mean([
        np.mean(df_rec[r["item"]].to_numpy() == r["scale_min"])
        for _, r in item_meta[item_meta["maladaptive"]].iterrows()
    ]))
    max_cat_prop = float(np.mean([
        np.mean(df_rec[r["item"]].to_numpy() == r["scale_max"])
        for _, r in item_meta[item_meta["maladaptive"]].iterrows()
    ]))
    if scenario == "D":
        assert mean_skew_mal > 0.5, f"Cenário D sem assimetria positiva esperada: {mean_skew_mal}"
        assert min_cat_prop > max_cat_prop * 3.0, "Cenário D sem efeito piso evidente"

    # Estágio 1: Confiabilidade diferenciada (sem ômega via PCA)
    rel_less = []
    for d_name, _ in LESS_DIMS:
        cols = item_meta.loc[item_meta["dim"] == d_name, "item"].tolist()
        r_ii = float(np.corrcoef(df_rec[cols[0]], df_rec[cols[1]])[0, 1])
        rho_sb = float((2.0 * r_ii) / (1.0 + r_ii)) if (1.0 + r_ii) > 1e-8 else 0.0
        rel_less.append({"dim": d_name, "r_ii": r_ii, "rho_sb": rho_sb})

    rel_long = {}
    for d_name, _, _ in DERS_DIMS + ERQ_DIMS:
        cols = item_meta.loc[item_meta["dim"] == d_name, "item"].tolist()
        rel_long[d_name] = cronbach_alpha(df_rec[cols])
    for d_name, _ in DASS_DIMS:
        cols = crit_meta.loc[crit_meta["dim"] == d_name, "item"].tolist()
        rel_long[d_name] = cronbach_alpha(df_crit[cols])

    # v5: Ômega total via PAF iterada (Zinbarg et al., 2005) — subescalas DERS, ERQ, DASS-21
    omega_sub = {}
    for d_name, _, _ in DERS_DIMS + ERQ_DIMS:
        cols = item_meta.loc[item_meta["dim"] == d_name, "item"].tolist()
        omega_sub[d_name] = omega_total_paf(df_rec[cols], n_factors=1)
    for d_name, _ in DASS_DIMS:
        cols = crit_meta.loc[crit_meta["dim"] == d_name, "item"].tolist()
        omega_sub[d_name] = omega_total_paf(df_crit[cols], n_factors=1)
    ders_items = item_meta.loc[item_meta["block"] == "DERS", "item"].tolist()
    omega_block = {
        "DERS_total_6f": omega_total_paf(df_rec[ders_items], n_factors=len(DERS_DIMS)),
        "DASS_total_3f": omega_total_paf(df_crit, n_factors=len(DASS_DIMS)),
    }

    # Ponderação de blocos
    labels_km2, centers_km2, _ = kmeans_pp(Z, k=2, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
    labels_km3, centers_km3, _ = kmeans_pp(Z, k=3, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)

    # Peso igual por bloco (1/3 cada bloco: 14 LESS, 6 DERS, 2 ERQ)
    w_block = np.array([1.0 / np.sqrt(14.0)] * 14 + [1.0 / np.sqrt(6.0)] * 6 + [1.0 / np.sqrt(2.0)] * 2)
    Z_block = Z * w_block[None, :]
    lab_block, _, _ = kmeans_pp(Z_block, k=2, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
    Z_items, _, _ = zscore_fit_transform(df_rec.to_numpy(dtype=np.float64))
    lab_items, _, _ = kmeans_pp(Z_items, k=2, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)

    block_sens = {
        "ari_dims_vs_equal_block": adjusted_rand_score_exact(labels_km2, lab_block),
        "ari_dims_vs_74items": adjusted_rand_score_exact(labels_km2, lab_items),
        "ari_equal_block_vs_74items": adjusted_rand_score_exact(lab_block, lab_items),
    }

    # Associação externa (Mann-Whitney + r_rb)
    y_dass = dass["DASS_Total"].to_numpy(dtype=np.float64)
    g0 = y_dass[labels_km2 == 0]
    g1 = y_dass[labels_km2 == 1]
    u_stat, p_mw = stats.mannwhitneyu(g1, g0, alternative="two-sided")
    r_rb = float((2.0 * u_stat) / (len(g0) * len(g1)) - 1.0)

    # Estágio 3: Nulos de Monte Carlo (B=500, n_init=10)
    mc_nulls = monte_carlo_null_tests(Z, dims_raw, k=2, B=B_MC, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)

    # GMM em 4 estruturas de covariância (K=1,2,3) com LL, BIC e ΔBIC
    gmm_res = {}
    for cov_t in ("spherical", "diag", "tied", "full"):
        res_k = {}
        for k_g in (1, 2, 3):
            lg, bic, conv, ll = fit_gmm(Z, k=k_g, cov_type=cov_t, n_init=N_INIT_UNIFIED, max_iter=300, seed=RANDOM_STATE)
            ari_km = adjusted_rand_score_exact(labels_km2 if k_g == 2 else labels_km3, lg) if k_g >= 2 else 1.0
            ari_gt = adjusted_rand_score_exact(true_labels, lg) if len(np.unique(true_labels)) > 1 else None
            res_k[str(k_g)] = {
                "bic": float(bic),
                "ll": float(ll),
                "converged": bool(conv),
                "ari_vs_km": float(ari_km),
                "ari_vs_gt": float(ari_gt) if ari_gt is not None else None,
            }
        best_k = min((1, 2, 3), key=lambda kk: res_k[str(kk)]["bic"])
        res_k["best_k_bic"] = int(best_k)
        res_k["delta_bic_2_1"] = float(res_k["2"]["bic"] - res_k["1"]["bic"])
        res_k["delta_bic_3_1"] = float(res_k["3"]["bic"] - res_k["1"]["bic"])
        gmm_res[cov_t] = res_k

    # Estabilidade Bootstrap (in-bag e OOB)
    boot_res = bootstrap_stability_inbag_oob(dims_raw, labels_km2, k=2, n_boot=N_BOOT,
                                             n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)

    # Estágio 4: Validade Incremental sem vazamento (com y_bin por fold, Brier e Cal Slope)
    inc_val = incremental_validity_audit_leakfree(dims_raw, y_dass, k=2, seed=RANDOM_STATE,
                                                  folds=make_cv_folds(len(y_dass), 5, RANDOM_STATE))

    # Recuperação do ground truth na amostra ilustrativa
    gt_ari_k2 = adjusted_rand_score_exact(true_labels, labels_km2) if len(np.unique(true_labels)) > 1 else None
    gt_ari_k3 = adjusted_rand_score_exact(true_labels, labels_km3) if len(np.unique(true_labels)) > 1 else None

    return {
        "scenario": scenario,
        "df_raw": df_raw,
        "df_rec": df_rec,
        "df_crit": df_crit,
        "dims_raw": dims_raw,
        "dass": dass,
        "Z": Z,
        "mu_z": mu_z,
        "sd_z": sd_z,
        "true_labels": true_labels,
        "lat": data["lat"],
        "z_items": data["z_items"],
        "labels_km2": labels_km2,
        "centers_km2": centers_km2,
        "labels_km3": labels_km3,
        "centers_km3": centers_km3,
        "skew_audit": {
            "mean_skew_maladaptive": mean_skew_mal,
            "min_cat_prop": min_cat_prop,
            "max_cat_prop": max_cat_prop,
        },
        "reliability": {
            "less_2item": rel_less,
            "long_scales_alpha": rel_long,
            "omega_total_paf": omega_sub,
            "omega_total_paf_blocks": omega_block,
            "omega_reference": "Zinbarg, Revelle, Yovel & Li (2005); McDonald (1999)",
        },
        "block_sensitivity": block_sens,
        "external_assoc": {
            "r_rb": r_rb,
            "p_mw": float(p_mw),
            "n_c0": int(len(g0)),
            "n_c1": int(len(g1)),
        },
        "mc_nulls": mc_nulls,
        "gmm": gmm_res,
        "bootstrap": {k: v for k, v in boot_res.items() if k != "oob_flip_rate"},
        "oob_flip_rate": boot_res["oob_flip_rate"],
        "incremental_validity": inc_val,
        "gt_ari_k2": gt_ari_k2,
        "gt_ari_k3": gt_ari_k3,
    }


# =============================================================================
# 7. ESTÁGIO 5: DECOMPOSIÇÃO EXATA DE m(x), BASELINE LINEAR (RIDGE) E TREESHAP
# =============================================================================

def exact_kmeans_margin_decomposition(Z: np.ndarray, centers: np.ndarray,
                                      df_rec: pd.DataFrame, item_meta: pd.DataFrame,
                                      sd_z: np.ndarray,
                                      ref_idx: Optional[np.ndarray] = None) -> Dict:
    """
    Decomposição analítica exata da margem linear do K-Means (K=2):
      m(x) = ||z - mu_0||^2 - ||z - mu_1||^2 = sum_d [2*(mu_1d - mu_0d)*z_d + (mu_0d^2 - mu_1d^2)]
    Decomposta nas 22 dimensões E nos 74 itens relativa à referência explícita ref_idx
    (amostra completa ou background de 60 observações).
    """
    n, p = Z.shape
    mu0, mu1 = centers[0], centers[1]
    w_dim = 2.0 * (mu1 - mu0)  # peso linear exato por dimensão padronizada
    const = float(np.sum(mu0 ** 2 - mu1 ** 2))
    m_x = Z @ w_dim + const

    Z_ref = Z if ref_idx is None else Z[ref_idx]
    E_m = float(np.mean(Z_ref @ w_dim + const))
    mu_Z_ref = np.mean(Z_ref, axis=0)

    # Atribuição analítica exata nas 22 dimensões
    phi_dim = (Z - mu_Z_ref[None, :]) * w_dim[None, :]
    err_dim = float(np.max(np.abs(m_x - (E_m + phi_dim.sum(axis=1)))))
    assert err_dim < 1e-12, f"Erro na decomposição exata por dimensão: {err_dim}"

    # Atribuição analítica exata nos 74 itens individuais
    X_items = df_rec.to_numpy(dtype=np.float64)
    X_items_ref = X_items if ref_idx is None else X_items[ref_idx]
    mu_items_ref = np.mean(X_items_ref, axis=0)

    dim_names = [d for d, _ in LESS_DIMS] + [d for d, _, _ in DERS_DIMS] + [d for d, _, _ in ERQ_DIMS]
    dim_to_idx = {d: i for i, d in enumerate(dim_names)}
    dim_counts = item_meta.groupby("dim").size().to_dict()

    w_item = np.zeros(X_items.shape[1], dtype=np.float64)
    for j, row in item_meta.iterrows():
        d_idx = dim_to_idx[row["dim"]]
        k_d = dim_counts[row["dim"]]
        w_item[j] = w_dim[d_idx] / (sd_z[d_idx] * k_d)

    phi_item = (X_items - mu_items_ref[None, :]) * w_item[None, :]
    err_item = float(np.max(np.abs(m_x - (E_m + phi_item.sum(axis=1)))))
    assert err_item < 1e-12, f"Erro na decomposição exata por item: {err_item}"

    return {
        "m_x": m_x,
        "E_m": E_m,
        "phi_dim": phi_dim,
        "phi_item": phi_item,
        "max_err_dim": err_dim,
        "max_err_item": err_item,
    }


def _alignment_metrics(phi_exact: np.ndarray, phi_surr: np.ndarray) -> Dict[str, float]:
    """Métricas de alinhamento entre decomposição exata e substituto."""
    mae = float(np.mean(np.abs(phi_exact - phi_surr)))
    # Correlação de importância global (média dos valores absolutos por variável)
    imp_ex = np.mean(np.abs(phi_exact), axis=0)
    imp_su = np.mean(np.abs(phi_surr), axis=0)
    r_mag = float(np.corrcoef(imp_ex, imp_su)[0, 1]) if np.std(imp_su) > 1e-12 else 0.0
    rho_mag = float(stats.spearmanr(imp_ex, imp_su).statistic) if np.std(imp_su) > 1e-12 else 0.0
    # Correlação ponto-a-ponto (assinada)
    r_signed = float(np.corrcoef(phi_exact.ravel(), phi_surr.ravel())[0, 1])
    # Taxa individual de concordância de sinal (excluindo zeros exatos)
    nz = (np.abs(phi_exact) > 1e-12) & (np.abs(phi_surr) > 1e-12)
    sign_agree = float(np.mean(np.sign(phi_exact[nz]) == np.sign(phi_surr[nz]))) if np.any(nz) else 1.0
    return {
        "mae": mae,
        "r_magnitude": r_mag,
        "rho_magnitude": rho_mag,
        "r_signed": r_signed,
        "sign_agreement": sign_agree,
    }


def run_surrogate_and_geometry_audit(res: Dict, item_meta: pd.DataFrame) -> Dict:
    """
    Compara a decomposição analítica exata de m(x) contra:
     1) Baseline Linear (Ridge alpha=1.0, atribuições exatas estilo LinearExplainer);
     2) RandomForestRegressor + TreeSHAP path-dependent (exato);
     3) RandomForestRegressor + TreeSHAP interventional (exato, X_bg=60),
        comparado tanto à referência completa quanto à referência alinhada de 60 obs.
    Executado no nível das 22 dimensões E no nível dos 74 itens individuais.
    """
    Z = res["Z"]
    centers = res["centers_km2"]
    df_rec = res["df_rec"]
    sd_z = res["sd_z"]
    n = Z.shape[0]

    rng = np.random.default_rng(RANDOM_STATE)
    bg_idx = np.sort(rng.choice(n, size=60, replace=False))

    # Decomposições analíticas exatas (referência completa e referência alinhada 60 obs)
    exact_full = exact_kmeans_margin_decomposition(Z, centers, df_rec, item_meta, sd_z, ref_idx=None)
    exact_bg60 = exact_kmeans_margin_decomposition(Z, centers, df_rec, item_meta, sd_z, ref_idx=bg_idx)
    m_x = exact_full["m_x"]

    X_items_z, _, _ = zscore_fit_transform(df_rec.to_numpy(dtype=np.float64))

    def eval_level(X_feat: np.ndarray, phi_ex_full: np.ndarray, phi_ex_bg60: np.ndarray,
                   level_name: str, seed_off: int) -> Tuple[Dict, Dict]:
        # 1) Baseline Linear (Ridge alpha=1.0) — atribuições lineares exatas
        coef, inter = fit_ridge(X_feat, m_x, alpha=1.0)
        pred_lin = X_feat @ coef + inter
        r2_lin = float(1.0 - np.sum((m_x - pred_lin) ** 2) / np.sum((m_x - m_x.mean()) ** 2))
        rmse_lin = float(np.sqrt(np.mean((m_x - pred_lin) ** 2)))

        base_lin = float(np.mean(pred_lin))
        phi_lin = (X_feat - X_feat.mean(axis=0, keepdims=True)) * coef[None, :]
        err_lin = np.abs(pred_lin - (base_lin + phi_lin.sum(axis=1)))
        assert float(np.max(err_lin)) < 1e-9, f"Erro aditividade Ridge ({level_name})"

        # CV 5-fold (fidelidade à partição fixa) para RF e Ridge
        perm = np.random.default_rng(RANDOM_STATE + seed_off).permutation(n)
        folds = np.array_split(perm, 5)
        oof_rf = np.zeros(n)
        oof_lin = np.zeros(n)
        for fi in range(5):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(5) if j != fi])
            c_f, i_f = fit_ridge(X_feat[tr], m_x[tr], alpha=1.0)
            oof_lin[te] = X_feat[te] @ c_f + i_f
            rf_f = ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5,
                                              seed=RANDOM_STATE + seed_off + fi)
            rf_f.fit(X_feat[tr], m_x[tr])
            oof_rf[te] = rf_f.predict(X_feat[te])
        r2_cv_lin = float(1.0 - np.sum((m_x - oof_lin) ** 2) / np.sum((m_x - m_x.mean()) ** 2))
        r2_cv_rf = float(1.0 - np.sum((m_x - oof_rf) ** 2) / np.sum((m_x - m_x.mean()) ** 2))

        # 2) RandomForestRegressor (n_estimators=80 harmonizado com CV)
        rf = ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5,
                                        seed=RANDOM_STATE + seed_off)
        rf.fit(X_feat, m_x)
        pred_rf = rf.predict(X_feat)
        r2_rf = float(1.0 - np.sum((m_x - pred_rf) ** 2) / np.sum((m_x - m_x.mean()) ** 2))
        rmse_rf = float(np.sqrt(np.mean((m_x - pred_rf) ** 2)))

        # TreeSHAP Path-Dependent exato
        phi_pd, _, add_pd = compute_treeshap(rf, X_feat, mode="tree_path_dependent")

        # TreeSHAP Interventional exato (background X_bg de 60 observações)
        phi_iv, _, add_iv = compute_treeshap(rf, X_feat, X_bg=X_feat[bg_idx], mode="interventional")

        out = {
            "linear_ridge": {
                "r2_insample": r2_lin,
                "r2_cv5_fidelity": r2_cv_lin,
                "rmse": rmse_lin,
                "additivity": {
                    "max_err": float(np.max(err_lin)),
                    "mean_abs_err": float(np.mean(err_lin)),
                    "median_abs_err": float(np.median(err_lin)),
                },
                "alignment_full_ref": _alignment_metrics(phi_ex_full, phi_lin),
            },
            "rf_path_dependent": {
                "r2_insample": r2_rf,
                "r2_cv5_fidelity": r2_cv_rf,
                "rmse": rmse_rf,
                "additivity": add_pd,
                "alignment_full_ref": _alignment_metrics(phi_ex_full, phi_pd),
            },
            "rf_interventional": {
                "r2_insample": r2_rf,
                "r2_cv5_fidelity": r2_cv_rf,
                "rmse": rmse_rf,
                "n_bg": 60,
                "additivity": add_iv,
                "alignment_full_ref": _alignment_metrics(phi_ex_full, phi_iv),
                "alignment_bg60_ref": _alignment_metrics(phi_ex_bg60, phi_iv),
            },
        }
        arrays = {
            "phi_exact_full": phi_ex_full,
            "phi_exact_bg60": phi_ex_bg60,
            "phi_lin": phi_lin,
            "phi_pd": phi_pd,
            "phi_iv": phi_iv,
            "rf": rf,
        }
        return out, arrays

    dim_summary, dim_arrays = eval_level(Z, exact_full["phi_dim"], exact_bg60["phi_dim"], "dims", 10)
    item_summary, item_arrays = eval_level(X_items_z, exact_full["phi_item"], exact_bg60["phi_item"], "items", 20)

    return {
        "exact_margin_max_err_dim": exact_full["max_err_dim"],
        "exact_margin_max_err_item": exact_full["max_err_item"],
        "dims_22": dim_summary,
        "items_74": item_summary,
        "_arrays": {
            "m_x": m_x,
            "dims_22": dim_arrays,
            "items_74": item_arrays,
        },
    }


# =============================================================================
# 8. PERTURBAÇÕES CONTROLADAS (MAR + MICE-PMM; ERRO DE RECODIFICAÇÃO REVERSA)
# =============================================================================

def run_perturbations(res_a: Dict, res_b: Dict, item_meta: pd.DataFrame) -> Dict:
    """
    Perturbação 1 (MAR sobre Cenário B): ~13,7% de ausência em itens da ERQ
    condicional a altos escores de desregulação (DERS/LESS); compara listwise vs.
    MICE-PMM (m=5) com e sem DASS-21 e quantifica viés real contra o ground truth.
    Perturbação 2 (Erro de recodificação sobre Cenário B): omite inversão de
    LESS_3 e DERS_7, detecta via r_item_rest e compara r_raw_shap_clean vs buggy.
    """
    rng = np.random.default_rng(RANDOM_STATE + 99)
    df_rec_b = res_b["df_rec"].copy()
    dims_b = res_b["dims_raw"].copy()
    dass_b = res_b["dass"].copy()
    true_b = res_b["true_labels"]
    n = len(df_rec_b)

    # --- Perturbação 1: MAR ---
    ders_score = dims_b[[d for d, _, _ in DERS_DIMS]].mean(axis=1).to_numpy()
    z_ders = (ders_score - ders_score.mean()) / ders_score.std()
    # Probabilidade MAR monotônica (~13.7% de casos perdidos)
    p_miss = special.expit(-2.45 + 1.55 * z_ders)
    miss_case = rng.random(n) < p_miss
    n_miss = int(miss_case.sum())
    pct_miss = float(n_miss / n)

    # Viés real de seleção contra o ground truth de B
    class1_in_miss = float(np.mean(true_b[miss_case] == 1))
    class1_in_comp = float(np.mean(true_b[~miss_case] == 1))
    class1_overall = float(np.mean(true_b == 1))
    _, p_attrition = stats.mannwhitneyu(
        dass_b["DASS_Total"].to_numpy()[miss_case],
        dass_b["DASS_Total"].to_numpy()[~miss_case],
        alternative="two-sided",
    )

    erq_cols = item_meta.loc[item_meta["block"] == "ERQ", "item"].tolist()
    df_miss = df_rec_b.copy()
    df_miss.loc[miss_case, erq_cols] = np.nan

    # Bounds por item
    bounds_74 = [(float(r["scale_min"]), float(r["scale_max"])) for _, r in item_meta.iterrows()]
    # MICE-PMM sem DASS-21 (recomendado quando DASS é validador externo)
    imp_no_dass, oor_no_dass = mice_pmm_impute(
        df_miss.to_numpy(dtype=np.float64), bounds_74, m=5, n_iter=6, donors=5, seed=RANDOM_STATE + 11
    )
    assert oor_no_dass == 0.0, f"MICE-PMM violou limites Likert: {oor_no_dass}"

    # MICE-PMM com DASS-21 (análise de sensibilidade / vazamento do critério)
    mat_with_dass = np.column_stack([df_miss.to_numpy(dtype=np.float64), dass_b[["DASS_Depressao", "DASS_Ansiedade", "DASS_Estresse"]].to_numpy()])
    bounds_with_dass = bounds_74 + [(0.0, 42.0)] * 3
    imp_with_dass, oor_with_dass = mice_pmm_impute(
        mat_with_dass, bounds_with_dass, m=5, n_iter=6, donors=5, seed=RANDOM_STATE + 12
    )
    assert oor_with_dass == 0.0, f"MICE-PMM (com DASS) violou limites: {oor_with_dass}"

    # Reconstrução de dimensões e K-Means (K=3 em B e K=2)
    dim_names = [d for d, _ in LESS_DIMS] + [d for d, _, _ in DERS_DIMS] + [d for d, _, _ in ERQ_DIMS]

    def items_to_dims(mat_74: np.ndarray) -> pd.DataFrame:
        df_tmp = pd.DataFrame(mat_74, columns=item_meta["item"].tolist())
        out = pd.DataFrame(index=df_tmp.index)
        for d_name in dim_names:
            cols = item_meta.loc[item_meta["dim"] == d_name, "item"].tolist()
            out[d_name] = df_tmp[cols].mean(axis=1)
        return out

    # Listwise nos casos completos
    dims_lw = dims_b.loc[~miss_case]
    Z_lw, _, _ = zscore_fit_transform(dims_lw.to_numpy(dtype=np.float64))
    lab_lw_k3, _, _ = kmeans_pp(Z_lw, k=3, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
    ari_lw_vs_gt_comp = adjusted_rand_score_exact(true_b[~miss_case], lab_lw_k3)

    # MICE-PMM (m=5) sem DASS-21
    aris_mice_gt_all = []
    aris_mice_gt_miss = []
    aris_lw_vs_mice = []
    erq_sup_means = []
    erq_rea_means = []
    mice_labels_k2_list = []

    for m_i in range(5):
        d_imp = items_to_dims(imp_no_dass[m_i])
        erq_sup_means.append(float(d_imp["ERQ_02_Supressao"].mean()))
        erq_rea_means.append(float(d_imp["ERQ_01_Reavaliacao"].mean()))
        Z_imp, _, _ = zscore_fit_transform(d_imp.to_numpy(dtype=np.float64))
        lk3, _, _ = kmeans_pp(Z_imp, k=3, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
        lk2, _, _ = kmeans_pp(Z_imp, k=2, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
        mice_labels_k2_list.append(lk2)
        aris_mice_gt_all.append(adjusted_rand_score_exact(true_b, lk3))
        aris_mice_gt_miss.append(adjusted_rand_score_exact(true_b[miss_case], lk3[miss_case]))
        aris_lw_vs_mice.append(adjusted_rand_score_exact(lab_lw_k3, lk3[~miss_case]))

    # MICE-PMM com DASS-21
    aris_mice_dass_all = []
    for m_i in range(5):
        d_imp = items_to_dims(imp_with_dass[m_i][:, :74])
        Z_imp, _, _ = zscore_fit_transform(d_imp.to_numpy(dtype=np.float64))
        lk3, _, _ = kmeans_pp(Z_imp, k=3, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
        aris_mice_dass_all.append(adjusted_rand_score_exact(true_b, lk3))

    # --- Perturbação 2: Erro deliberado de recodificação reversa ---
    bug_items = {"LESS_3", "DERS_7"}
    df_rec_clean = res_b["df_rec"]
    df_rec_bug, dims_bug = recode_and_aggregate(res_b["df_raw"], item_meta, skip_reverse_items=bug_items)
    Z_bug, _, sd_bug = zscore_fit_transform(dims_bug.to_numpy(dtype=np.float64))
    lab_bug_k2, cen_bug_k2, _ = kmeans_pp(Z_bug, k=2, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
    ari_clean_vs_bug = adjusted_rand_score_exact(res_b["labels_km2"], lab_bug_k2)

    # r_item_rest antes vs depois do erro + correlação raw vs TreeSHAP (clean vs buggy)
    X_clean_z, _, _ = zscore_fit_transform(df_rec_clean.to_numpy(dtype=np.float64))
    X_bug_z, _, _ = zscore_fit_transform(df_rec_bug.to_numpy(dtype=np.float64))

    ex_clean = exact_kmeans_margin_decomposition(res_b["Z"], res_b["centers_km2"], df_rec_clean, item_meta, res_b["sd_z"])
    ex_bug = exact_kmeans_margin_decomposition(Z_bug, cen_bug_k2, df_rec_bug, item_meta, sd_bug)

    rf_clean = ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5, seed=RANDOM_STATE + 31)
    rf_clean.fit(X_clean_z, ex_clean["m_x"])
    phi_clean, _, _ = compute_treeshap(rf_clean, X_clean_z, mode="tree_path_dependent")

    rf_bug = ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5, seed=RANDOM_STATE + 32)
    rf_bug.fit(X_bug_z, ex_bug["m_x"])
    phi_bug, _, _ = compute_treeshap(rf_bug, X_bug_z, mode="tree_path_dependent")

    item_names = item_meta["item"].tolist()
    rev_audit = {}
    for it in sorted(bug_items):
        j = item_names.index(it)
        dim_it = item_meta.loc[j, "dim"]
        same_cols = [c for c in item_meta.loc[item_meta["dim"] == dim_it, "item"].tolist() if c != it]
        rest_clean = df_rec_clean[same_cols].mean(axis=1).to_numpy()
        rest_bug = df_rec_bug[same_cols].mean(axis=1).to_numpy()
        r_rest_clean = float(np.corrcoef(df_rec_clean[it].to_numpy(), rest_clean)[0, 1])
        r_rest_bug = float(np.corrcoef(df_rec_bug[it].to_numpy(), rest_bug)[0, 1])
        r_shap_clean = float(np.corrcoef(df_rec_clean[it].to_numpy(), phi_clean[:, j])[0, 1])
        r_shap_bug = float(np.corrcoef(df_rec_bug[it].to_numpy(), phi_bug[:, j])[0, 1])
        rev_audit[it] = {
            "dim": dim_it,
            "r_item_rest_clean": r_rest_clean,
            "r_item_rest_buggy": r_rest_bug,
            "r_raw_shap_clean": r_shap_clean,
            "r_raw_shap_buggy": r_shap_bug,
        }

    return {
        "mar": {
            "n_missing_cases": n_miss,
            "pct_missing_cases": pct_miss,
            "pct_class1_among_missing": class1_in_miss,
            "pct_class1_among_complete": class1_in_comp,
            "pct_class1_overall": class1_overall,
            "p_attrition_dass": float(p_attrition),
            "pct_out_of_range_no_dass": oor_no_dass,
            "pct_out_of_range_with_dass": oor_with_dass,
            "erq_sup_true_mean": float(dims_b["ERQ_02_Supressao"].mean()),
            "erq_sup_listwise_mean": float(dims_lw["ERQ_02_Supressao"].mean()),
            "erq_sup_mice_mean": float(np.mean(erq_sup_means)),
            "erq_rea_true_mean": float(dims_b["ERQ_01_Reavaliacao"].mean()),
            "erq_rea_listwise_mean": float(dims_lw["ERQ_01_Reavaliacao"].mean()),
            "erq_rea_mice_mean": float(np.mean(erq_rea_means)),
            "ari_lw_vs_gt_complete": float(ari_lw_vs_gt_comp),
            "ari_lw_vs_mice_complete_mean": float(np.mean(aris_lw_vs_mice)),
            "ari_mice_vs_gt_all_mean": float(np.mean(aris_mice_gt_all)),
            "ari_mice_vs_gt_missing_mean": float(np.mean(aris_mice_gt_miss)),
            "ari_mice_with_dass_vs_gt_all_mean": float(np.mean(aris_mice_dass_all)),
        },
        "reverse_coding_error": {
            "omitted_items": sorted(bug_items),
            "ari_clean_vs_buggy_k2": float(ari_clean_vs_bug),
            "items": rev_audit,
        },
    }


def extract_edge_cases(res: Dict, surr: Dict) -> List[Dict]:
    """
    Extrai 4 perfis diagnósticos individuais com IDs ÚNICOS (correção v5):
    1) Caso de fronteira (menor |m(x)|) — escolhido PRIMEIRO;
    2) Discordância alta com critério (Cluster 1, menor DASS), excluindo IDs já atribuídos;
    3) Discordância baixa com critério (Cluster 0, maior DASS), excluindo IDs já atribuídos;
    4) Caso instável sob reamostragem (maior taxa de troca OOB), excluindo IDs já atribuídos.
    """
    Z = res["Z"]
    lab = res["labels_km2"]
    dass_tot = res["dass"]["DASS_Total"].to_numpy()
    ids = res["df_raw"]["id_registro"].to_numpy()
    s_i = silhouette_samples_exact(Z, lab)
    m_x = surr["_arrays"]["m_x"]
    flip = res["oob_flip_rate"]
    n = len(lab)
    taken = np.zeros(n, dtype=bool)

    def pick(score: np.ndarray, mask: np.ndarray, mode: str) -> int:
        cand = np.where(mask & ~taken)[0]
        if len(cand) == 0:
            raise RuntimeError("Sem candidatos disponíveis para caso-limite único")
        j = cand[np.argmin(score[cand])] if mode == "min" else cand[np.argmax(score[cand])]
        taken[j] = True
        return int(j)

    all_mask = np.ones(n, dtype=bool)
    idx_border = pick(np.abs(m_x), all_mask, "min")
    idx_disc_hi = pick(dass_tot, lab == 1, "min")
    idx_disc_lo = pick(dass_tot, lab == 0, "max")
    idx_instab = pick(flip, all_mask, "max")

    profiles = [
        ("Discordância (Cluster 1 / Critério Baixo)", idx_disc_hi),
        ("Discordância (Cluster 0 / Critério Alto)", idx_disc_lo),
        ("Caso de Fronteira Geométrica", idx_border),
        ("Caso Instável em Bootstrap OOB", idx_instab),
    ]
    out = []
    for label_p, idx in profiles:
        out.append({
            "profile": label_p,
            "id_registro": int(ids[idx]),
            "cluster_km2": int(lab[idx]),
            "dass_total": float(dass_tot[idx]),
            "silhouette_i": float(s_i[idx]),
            "margin_m_x": float(m_x[idx]),
            "abs_margin": float(abs(m_x[idx])),
            "oob_flip_rate": float(flip[idx]),
        })
    id_list = [o["id_registro"] for o in out]
    assert len(set(id_list)) == 4, f"IDs de casos-limite não únicos: {id_list}"
    return out


# =============================================================================
# 9. EXPERIMENTO FORMAL ADEMP (R=100, B_ext=200, n_init=10) E SENSIBILIDADE n/p
# =============================================================================

def _ademp_single_rep(args: Tuple) -> Dict:
    """Uma réplica independente do experimento ADEMP ou sensibilidade n/p."""
    scenario, rep_seed, n_obs, dim_subset, B_ext, n_init = args[:6]
    rk_null = bool(args[6]) if len(args) > 6 else False
    item_meta, crit_meta = build_item_metadata()
    data = generate_scenario_data(scenario, item_meta, crit_meta, n=n_obs, seed=rep_seed)
    _, dims_raw = recode_and_aggregate(data["df_raw"], item_meta)
    if dim_subset is not None:
        dims_raw = dims_raw[dim_subset]
    Z, _, _ = zscore_fit_transform(dims_raw.to_numpy(dtype=np.float64))
    true_labels = data["true_labels"]

    mc = monte_carlo_null_tests(Z, dims_raw, k=2, B=B_ext, n_init=n_init, seed=rep_seed + 10000,
                                rk_null=rk_null)

    # Recuperação do ground truth
    if scenario == "B":
        lk, _, _ = kmeans_pp(Z, k=3, n_init=n_init, seed=rep_seed + 20000)
        ari_gt = adjusted_rand_score_exact(true_labels, lk)
    elif scenario == "C":
        lk, _, _ = kmeans_pp(Z, k=2, n_init=n_init, seed=rep_seed + 20000)
        ari_gt = adjusted_rand_score_exact(true_labels, lk)
    else:
        ari_gt = np.nan

    # GMM seleção BIC e convergência (tied e full)
    gmm_out = {}
    non_conv = 0
    total_fits = 0
    for cov_t in ("tied", "full"):
        bics = {}
        for kg in (1, 2, 3):
            _, bic, conv, _ = fit_gmm(Z, k=kg, cov_type=cov_t, n_init=n_init, max_iter=300, seed=rep_seed + 30000 + kg)
            bics[kg] = bic
            total_fits += 1
            if not conv:
                non_conv += 1
        gmm_out[cov_t] = int(min((1, 2, 3), key=lambda kk: bics[kk]))

    rk_fields = {}
    if rk_null:
        rk_fields = {
            "reject_copula_rk": int(mc["p_copula_rk"] < 0.05),
            "rk_rmsr_final": mc["rk_rmsr_final"],
            "rk_rmsr_spearman_approx": mc["rk_rmsr_spearman_approx"],
            "rk_n_iter": mc["rk_n_iter"],
        }
    return {
        **rk_fields,
        "reject_gauss": int(mc["p_gauss"] < 0.05),
        "reject_copula": int(mc["p_copula"] < 0.05),
        "ari_gt": float(ari_gt) if not np.isnan(ari_gt) else None,
        "gmm_tied_k": gmm_out["tied"],
        "gmm_full_k": gmm_out["full"],
        "non_conv": non_conv,
        "total_fits": total_fits,
    }


def _aggregate_ademp_reps(reps: List[Dict], scenario: str) -> Dict:
    R = len(reps)
    rg = np.mean([r["reject_gauss"] for r in reps])
    rc = np.mean([r["reject_copula"] for r in reps])
    mcse_g = float(np.sqrt(rg * (1.0 - rg) / R))
    mcse_c = float(np.sqrt(rc * (1.0 - rc) / R))

    aris = [r["ari_gt"] for r in reps if r["ari_gt"] is not None]
    if aris:
        ari_med = float(np.median(aris))
        ari_q25 = float(np.quantile(aris, 0.25))
        ari_q75 = float(np.quantile(aris, 0.75))
    else:
        ari_med = ari_q25 = ari_q75 = None

    nc = sum(r["non_conv"] for r in reps)
    tf = sum(r["total_fits"] for r in reps)

    def k_dist(key: str) -> Dict[str, float]:
        vals = [r[key] for r in reps]
        return {str(k): float(np.mean([v == k for v in vals])) for k in (1, 2, 3)}

    rk_agg = {}
    if all("reject_copula_rk" in r for r in reps):
        rr = float(np.mean([r["reject_copula_rk"] for r in reps]))
        rk_agg = {
            "reject_rate_copula_rk": rr,
            "mcse_copula_rk": float(np.sqrt(rr * (1.0 - rr) / R)),
            "rk_rmsr_final_median": float(np.median([r["rk_rmsr_final"] for r in reps])),
            "rk_rmsr_spearman_approx_median": float(np.median([r["rk_rmsr_spearman_approx"] for r in reps])),
            "rk_n_iter_median": float(np.median([r["rk_n_iter"] for r in reps])),
        }
    return {
        **rk_agg,
        "R": R,
        "reject_rate_gauss": float(rg),
        "mcse_gauss": mcse_g,
        "reject_rate_copula": float(rc),
        "mcse_copula": mcse_c,
        "ari_gt_median": ari_med,
        "ari_gt_q25": ari_q25,
        "ari_gt_q75": ari_q75,
        "gmm_non_convergence_rate": float(nc / max(tf, 1)),
        "gmm_tied_k_prop": k_dist("gmm_tied_k"),
        "gmm_full_k_prop": k_dist("gmm_full_k"),
    }


def run_ademp_experiment(R: int = ADEMP_R, B_ext: int = ADEMP_B_EXT,
                         n_init: int = N_INIT_UNIFIED, n_workers: int = 4,
                         rk_scenarios: Tuple[str, ...] = ("D",)) -> Dict:
    out = {}
    for s_idx, scen in enumerate(("A", "B", "C", "D")):
        tasks = [
            (scen, RANDOM_STATE + 1000 * (s_idx + 1) + r, N_SAMPLES, None, B_ext, n_init, scen in rk_scenarios)
            for r in range(R)
        ]
        reps = _parallel_map(_ademp_single_rep, tasks, n_workers, f"ADEMP n=300 Cenário {scen}")
        out[scen] = _aggregate_ademp_reps(reps, scen)
    return {
        "config": {"R": R, "B_ext": B_ext, "n_init": n_init, "n": N_SAMPLES, "p": 22},
        "scenarios": out,
    }


def run_sensitivity_np(R: int = SENS_R, B_ext: int = SENS_B_EXT,
                       n_init: int = N_INIT_UNIFIED, n_workers: int = 4,
                       rk_scenarios: Tuple[str, ...] = ("D",)) -> Dict:
    """
    Análise de sensibilidade n/p (Tabela Suplementar S1):
    (a) n=600, p=22 (dobro do tamanho amostral);
    (b) n=300, p=10 (subconjunto balanceado de 10 dimensões).
    """
    conditions = {
        "n600_p22": {"n": 600, "p": 22, "dims": None, "seed_base": 50000},
        "n300_p10": {"n": 300, "p": 10, "dims": SENS_P10_DIMS, "seed_base": 70000},
    }
    res_all = {"config": {"R": R, "B_ext": B_ext, "n_init": n_init, "p10_dims": SENS_P10_DIMS}, "conditions": {}}
    for cond_name, cfg in conditions.items():
        cond_out = {}
        for s_idx, scen in enumerate(("A", "B", "C", "D")):
            use_rk = (scen in rk_scenarios) and cfg["dims"] is None
            tasks = [
                (scen, cfg["seed_base"] + 1000 * (s_idx + 1) + r, cfg["n"], cfg["dims"], B_ext, n_init, use_rk)
                for r in range(R)
            ]
            reps = _parallel_map(_ademp_single_rep, tasks, n_workers, f"Sensibilidade {cond_name} Cenário {scen}")
            cond_out[scen] = _aggregate_ademp_reps(reps, scen)
        res_all["conditions"][cond_name] = cond_out
    return res_all


# =============================================================================
# 10. GERAÇÃO DAS 5 FIGURAS VETORIAIS (PALETA OKABE-ITO)
# =============================================================================

def generate_figures(summary: Dict, raw_artifacts: Dict, out_dir: Path) -> Dict[str, str]:
    """Gera 5 figuras em SVG e PNG (300 DPI) com paleta Okabe-Ito colorblind-safe."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    paths = {}

    # --- FIGURA 1: Fluxograma do Protocolo em 5 Estágios ---
    fig, ax = plt.subplots(figsize=(12.2, 4.7))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    # Pergunta central no topo
    top_box = mpatches.FancyBboxPatch(
        (0.35, 3.45), 10.7, 0.72, boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor="#E8F1F8", edgecolor=OKABE_ITO["blue"], linewidth=1.8
    )
    ax.add_patch(top_box)
    ax.text(5.70, 3.88, "Pergunta Central: Quando os clusters — e suas próprias auditorias — enganam?",
            ha="center", va="center", fontsize=11, fontweight="bold", color=OKABE_ITO["blue"])
    ax.text(5.70, 3.60, "Protocolo sequencial em cinco estágios vinculando cada verificação ao modo de falha auditado",
            ha="center", va="center", fontsize=8.8, color="#334155")

    stages = [
        ("Estágio 1", "Higiene, Confiabilidade\ne Blocos", "Falha: erro de recodificação,\nα inflado e domínio de bloco", OKABE_ITO["blue"]),
        ("Estágio 2", "Dados Ausentes MAR\ne MICE-PMM", "Falha: viés de atrito e\nvazamento do critério", OKABE_ITO["sky"]),
        ("Estágio 3", "Nulos de Monte Carlo,\nGMM e Bootstrap OOB", "Falha: fatiamento do contínuo\ne efeito piso Likert", OKABE_ITO["green"]),
        ("Estágio 4", "Validade Incremental\nsem Vazamento", "Falha: ilusão de ganho sobre\nmodelos contínuos fortes", OKABE_ITO["orange"]),
        ("Estágio 5", "Geometria Exata m(x)\nvs. Substituto + Casos", "Falha: distorção pós-hoc\npor colinearidade e fronteira", OKABE_ITO["vermilion"]),
    ]
    xs = [0.22 + i * 2.24 for i in range(5)]
    for i, (st, title, fail, col) in enumerate(stages):
        x0 = xs[i]
        box = mpatches.FancyBboxPatch(
            (x0, 0.55), 2.00, 2.35, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor="#FFFFFF", edgecolor=col, linewidth=1.6
        )
        ax.add_patch(box)
        hdr = mpatches.FancyBboxPatch(
            (x0, 2.48), 2.00, 0.42, boxstyle="round,pad=0.06,rounding_size=0.08",
            facecolor=col, edgecolor=col, linewidth=1.0
        )
        ax.add_patch(hdr)
        ax.text(x0 + 1.00, 2.69, st, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        ax.text(x0 + 1.00, 1.98, title, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1E293B")
        ax.plot([x0 + 0.14, x0 + 1.86], [1.46, 1.46], color="#CBD5E1", lw=0.9)
        ax.text(x0 + 1.00, 1.00, fail, ha="center", va="center", fontsize=7.3, color="#475569")
        # Seta da pergunta central para estágio
        ax.annotate("", xy=(x0 + 1.00, 2.98), xytext=(x0 + 1.00, 3.40),
                    arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.1))
        if i < 4:
            ax.annotate("", xy=(xs[i + 1] - 0.04, 1.72), xytext=(x0 + 2.04, 1.72),
                        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.4))

    ax.text(5.70, 0.18, "Decisão integrada: inferência categórica exige convergência crítica entre estrutura latente, invariância e utilidade incremental.",
            ha="center", va="center", fontsize=8.4, style="italic", color="#334155")
    p1_svg = fig_dir / "fig1_protocolo.svg"
    fig.savefig(p1_svg, format="svg", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_protocolo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["fig1"] = str(p1_svg)

    # --- FIGURA 2: Topologia dos 4 DGPs (Grid 2x2 PCA PC1 x PC2) ---
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
    scen_titles = {
        "A": "Cenário A: Contínuo Unimodal Simétrico (K=1 real)",
        "B": "Cenário B: Três Táxons Separados (K=3 real)",
        "C": "Cenário C: Duas Classes Sobrepostas (K=2 real)",
        "D": "Cenário D: Contínuo Ordinal Assimétrico (K=1 real)",
    }
    gt_palette = [OKABE_ITO["blue"], OKABE_ITO["vermilion"], OKABE_ITO["green"]]
    for ax, scen in zip(axes.ravel(), ("A", "B", "C", "D")):
        Z = raw_artifacts["scenarios"][scen]["Z"]
        gt = raw_artifacts["scenarios"][scen]["true_labels"]
        km = raw_artifacts["scenarios"][scen]["labels_km2"]
        # PCA via SVD
        Zc = Z - Z.mean(axis=0)
        U, S, _ = np.linalg.svd(Zc, full_matrices=False)
        var_exp = (S ** 2) / np.sum(S ** 2) * 100.0
        pc1, pc2 = U[:, 0] * S[0], U[:, 1] * S[1]

        uniq = np.unique(gt)
        if len(uniq) == 1:
            # Sem classes reais: cor única para ground truth + contorno/marcador mostrando corte K-Means
            for c_km, mk, lbl in [(0, "o", "Contínuo (corte KM=0)"), (1, "^", "Contínuo (corte KM=1)")]:
                m = km == c_km
                col = OKABE_ITO["sky"] if c_km == 0 else OKABE_ITO["blue"]
                ax.scatter(pc1[m], pc2[m], s=26, alpha=0.78, c=col, marker=mk, edgecolors="white", linewidths=0.35, label=lbl)
        else:
            for k_u in uniq:
                m = gt == k_u
                ax.scatter(pc1[m], pc2[m], s=28, alpha=0.80, c=gt_palette[int(k_u)],
                           edgecolors="white", linewidths=0.35, label=f"Classe real {int(k_u)}")

        ax.set_title(scen_titles[scen], fontsize=9.8)
        ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% var.)")
        ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var.)")
        ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=7.8, loc="best")
        ax.grid(alpha=0.22, linestyle="--")

    fig.tight_layout(pad=1.4)
    p2_svg = fig_dir / "fig2_topologia_dgps.svg"
    fig.savefig(p2_svg, format="svg", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_topologia_dgps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["fig2"] = str(p2_svg)

    # --- FIGURA 3: Características Operacionais ADEMP (Painel Duplo) ---
    ademp = summary["ademp"]["scenarios"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)

    # Painel Esquerdo: Erro Tipo I (A e D)
    sc_t1 = ["A", "D"]
    x1 = np.arange(len(sc_t1))
    w = 0.34
    g_t1 = [ademp[s]["reject_rate_gauss"] for s in sc_t1]
    g_se1 = [1.96 * ademp[s]["mcse_gauss"] for s in sc_t1]
    c_t1 = [ademp[s]["reject_rate_copula"] for s in sc_t1]
    c_se1 = [1.96 * ademp[s]["mcse_copula"] for s in sc_t1]

    b1 = ax1.bar(x1 - w / 2, g_t1, w, yerr=g_se1, capsize=4, color=OKABE_ITO["vermilion"], label="Nulo Gaussiano")
    b2 = ax1.bar(x1 + w / 2, c_t1, w, yerr=c_se1, capsize=4, color=OKABE_ITO["blue"], label="Nulo Cópula Empírica")
    ax1.axhline(0.05, color=OKABE_ITO["black"], linestyle="--", linewidth=1.2, label="α nominal = 0,05")
    for bars, ses in ((b1, g_se1), (b2, c_se1)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, min(h + se + 0.025, 1.12), f"{h*100:.1f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["Cenário A\n(Contínuo Simétrico)", "Cenário D\n(Contínuo Assimétrico)"])
    ax1.set_ylabel("Taxa de Rejeição (p < 0,05)")
    ax1.set_title("Erro Tipo I Empírico (R = 100)")
    ax1.set_ylim(0, 1.24)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Painel Direito: Poder Empírico (B e C) + Mediana [IQR] ARI
    sc_pw = ["B", "C"]
    x2 = np.arange(len(sc_pw))
    g_pw = [ademp[s]["reject_rate_gauss"] for s in sc_pw]
    g_se2 = [1.96 * ademp[s]["mcse_gauss"] for s in sc_pw]
    c_pw = [ademp[s]["reject_rate_copula"] for s in sc_pw]
    c_se2 = [1.96 * ademp[s]["mcse_copula"] for s in sc_pw]

    b3 = ax2.bar(x2 - w / 2, g_pw, w, yerr=g_se2, capsize=4, color=OKABE_ITO["vermilion"], label="Nulo Gaussiano")
    b4 = ax2.bar(x2 + w / 2, c_pw, w, yerr=c_se2, capsize=4, color=OKABE_ITO["blue"], label="Nulo Cópula Empírica")
    ax2.axhline(0.80, color=OKABE_ITO["green"], linestyle=":", linewidth=1.2, label="Poder referência = 80%")
    for bars, ses in ((b3, g_se2), (b4, c_se2)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, min(h + se + 0.025, 1.12), f"{h*100:.1f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Anotação ARI Mediana [IQR]
    for xi, s in zip(x2, sc_pw):
        med = ademp[s]["ari_gt_median"]
        q25 = ademp[s]["ari_gt_q25"]
        q75 = ademp[s]["ari_gt_q75"]
        y_pos = 0.55 if s == "B" else 0.42
        ax2.text(xi, y_pos, f"ARI recuperação:\n{med:.3f} [{q25:.3f}; {q75:.3f}]",
                 ha="center", va="center", fontsize=8.0,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#94A3B8"))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Cenário B\n(3 Táxons Separados)", "Cenário C\n(2 Classes Sobrepostas)"])
    ax2.set_title("Poder Empírico e Recuperação (R = 100)")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout(pad=1.3)
    p3_svg = fig_dir / "fig3_ademp_operacional.svg"
    fig.savefig(p3_svg, format="svg", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_ademp_operacional.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["fig3"] = str(p3_svg)

    # --- FIGURA 4: Alinhamento |phi_geom| vs |phi_surrogate| (Cenário B: Dimensões e Itens) ---
    surr_b = raw_artifacts["surrogates"]["B"]
    surr_b_sum = summary["surrogates"]["B"]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.8))
    levels = [("dims_22", "22 Dimensões"), ("items_74", "74 Itens")]
    methods = [
        ("linear_ridge", "phi_lin", "Baseline Linear (Ridge)", OKABE_ITO["green"], "alignment_full_ref"),
        ("rf_path_dependent", "phi_pd", "RF + TreeSHAP Path-Dep.", OKABE_ITO["blue"], "alignment_full_ref"),
        ("rf_interventional", "phi_iv", "RF + TreeSHAP Interv. (ref. 60)", OKABE_ITO["vermilion"], "alignment_bg60_ref"),
    ]
    for r_i, (lvl_key, lvl_lbl) in enumerate(levels):
        arrs = surr_b["_arrays"][lvl_key]
        for c_i, (m_key, phi_key, m_lbl, col, align_key) in enumerate(methods):
            ax = axes[r_i, c_i]
            phi_ex = arrs["phi_exact_bg60"] if align_key == "alignment_bg60_ref" else arrs["phi_exact_full"]
            phi_su = arrs[phi_key]
            imp_ex = np.mean(np.abs(phi_ex), axis=0)
            imp_su = np.mean(np.abs(phi_su), axis=0)
            lim = max(float(imp_ex.max()), float(imp_su.max())) * 1.12
            ax.plot([0, lim], [0, lim], linestyle="--", color="#64748B", linewidth=1.1, label="y = x")
            ax.scatter(imp_ex, imp_su, s=34, alpha=0.82, color=col, edgecolors="white", linewidths=0.4)
            met = surr_b_sum[lvl_key][m_key][align_key]
            ax.set_title(f"{lvl_lbl} — {m_lbl}\nr = {met['r_magnitude']:.3f} | sinal = {met['sign_agreement']*100:.1f}%",
                         fontsize=8.6)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            if r_i == 1:
                ax.set_xlabel("Média |φ_geom| exato")
            if c_i == 0:
                ax.set_ylabel("Média |φ_substituto|")
            ax.grid(alpha=0.22, linestyle="--")

    fig.tight_layout(pad=1.2)
    p4_svg = fig_dir / "fig4_alinhamento_mx.svg"
    fig.savefig(p4_svg, format="svg", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_alinhamento_mx.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["fig4"] = str(p4_svg)

    # --- FIGURA 5: Forest Plot de Validade Incremental (ΔR² e ΔAUC com IC 95%) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 6.6), sharey=True)
    comps = [
        ("linear", "Escore Linear", OKABE_ITO["blue"], "o"),
        ("bspline", "B-spline Cúbica", OKABE_ITO["orange"], "s"),
        ("model_22d", "Ridge / LogL2 22D (CV aninhada)", OKABE_ITO["purple"], "^"),
        ("hgb_22d", "HistGradientBoosting 22D", OKABE_ITO["vermilion"], "D"),
    ]
    unified = summary["incremental_validity_unified"]["configs"]
    scens = [("A_K2", "Cenário A (K=2)"), ("B_K2", "Cenário B (K=2)"), ("C_K2", "Cenário C (K=2)"),
             ("D_K2", "Cenário D (K=2)"), ("B_K3", "Cenário B (K=3)"), ("G_K3", "Cenário G (K=3)")]
    y_positions = []
    y_labels = []
    y_cursor = 0
    for s, s_lbl in reversed(scens):
        inc = unified[s]
        for c_i, (ck, clbl, col, mk) in enumerate(comps):
            if ck not in inc:
                continue
            yp = y_cursor + c_i * 0.24
            d = inc[ck]
            # ΔR²
            ax1.errorbar(
                d["delta_r2"], yp,
                xerr=[[d["delta_r2"] - d["delta_r2_ci95"][0]], [d["delta_r2_ci95"][1] - d["delta_r2"]]],
                fmt=mk, color=col, capsize=3, markersize=5.5, elinewidth=1.4,
                label=clbl if s == "A_K2" else None,
            )
            # ΔAUC
            ax2.errorbar(
                d["delta_auc"], yp,
                xerr=[[d["delta_auc"] - d["delta_auc_ci95"][0]], [d["delta_auc_ci95"][1] - d["delta_auc"]]],
                fmt=mk, color=col, capsize=3, markersize=5.5, elinewidth=1.4,
                label=clbl if s == "A_K2" else None,
            )
        y_positions.append(y_cursor + 0.36)
        y_labels.append(s_lbl)
        y_cursor += 1.35

    for ax, title, xlabel in [
        (ax1, "Ganho Contínuo: ΔR² (CV 5-fold sem vazamento)", "ΔR² (IC 95% bootstrap pareado)"),
        (ax2, "Ganho Discriminativo: ΔAUC (y_bin por fold)", "ΔAUC (IC 95% bootstrap pareado)"),
    ]:
        ax.axvline(0.0, color=OKABE_ITO["black"], linestyle="--", linewidth=1.1)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.25, linestyle="--")

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(y_labels, fontweight="bold")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8.6, frameon=True, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(pad=1.3)
    p5_svg = fig_dir / "fig5_validade_incremental.svg"
    fig.savefig(p5_svg, format="svg", bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_validade_incremental.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["fig5"] = str(p5_svg)

    return paths


# =============================================================================
# 11. CIÊNCIA ABERTA: requirements.txt E SCHEMA.md
# =============================================================================

def export_open_science_artifacts(out_dir: Path, backend_info: Dict, smoke: bool = False) -> Dict[str, str]:
    """Gera requirements.txt (versões exatas do ambiente) e SCHEMA.md."""
    pkgs = ["numpy", "scipy", "pandas", "matplotlib"]
    if HAS_SKLEARN:
        pkgs.append("scikit-learn")
    if HAS_SHAP:
        pkgs.append("shap")
    req_lines = [
        f"# requirements.txt — ambiente de execução auditado (Python {platform.python_version()}, {platform.system()})",
        f"# Backends ativos: GMM={backend_info['gmm_backend']}, RF={backend_info['rf_backend']}, "
        f"TreeSHAP={backend_info['treeshap_backend']}, CV aninhada={backend_info['nested_cv_backend']}, "
        f"comparador não linear={backend_info['nonlinear_backend']}",
    ]
    for pkg in pkgs:
        try:
            req_lines.append(f"{pkg}=={importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    if not HAS_SKLEARN:
        req_lines.append("# Opcional (selecionado automaticamente se instalado): scikit-learn>=1.3")
    if not HAS_SHAP:
        req_lines.append("# Opcional (selecionado automaticamente se instalado): shap>=0.44")
    req_name = "requirements_smoke.txt" if smoke else "requirements.txt"
    (out_dir / req_name).write_text("\n".join(req_lines) + "\n", encoding="utf-8")

    schema_md = SCHEMA_V5_MD
    schema_name = "SCHEMA_smoke.md" if smoke else "SCHEMA.md"
    (out_dir / schema_name).write_text(schema_md.strip() + "\n", encoding="utf-8")
    return {"requirements": req_name, "schema": schema_name}


SCHEMA_V5_MD = r"""
# SCHEMA — `audit_results.json`

Documentação de todos os campos exportados por `auditoria_clusterizacao_psicometrica.py`
(`random_state = 42`; `n_init = 10` unificado). Valores numéricos em precisão completa (float64);
`null` indica métrica não definida (p. ex., ARI contra *ground truth* em cenários sem classes).
Chaves iniciadas por `_` são internas e nunca são exportadas.

## 0. Convenções
- **K-Means**: K-Means++ vetorizado, `n_init = 10`. **GMM**: `sklearn.mixture.GaussianMixture` (ou EM NumPy).
- **CV externa**: 5 folds de `make_cv_folds(n, 5, seed)` (permutação única; idêntica à v4).
- **`y_bin`**: indicador `y >= percentil 67 de y[treino]`, recalculado em cada fold (sem vazamento).
- **MCSE**: proporções — `sqrt(p(1-p)/R)`; médias — `sd/sqrt(R)`; medianas — DP bootstrap (1000) das medianas das réplicas.
- **Resumo multi-réplica** (`_summ`): `R`, `median`, `q25`, `q75`, `mean`, `sd`, `mcse_mean`, `mcse_median`.

## 1. `metadata`
- `version` (`"1.0.1"`), `smoke_test` (`bool`), `random_state` (42), `python_version`, `platform`.
- `backends`: `gmm_backend`, `rf_backend`, `ridge_backend`, `treeshap_backend`, `nested_cv_backend`
  (`"sklearn RidgeCV + LogisticRegressionCV"` ou `"numpy_inner_cv"`), `nonlinear_backend`
  (`"sklearn HistGradientBoosting"` ou `"numpy_exact_cart_rf"`).
- `parameters`: `n_samples`, `B_mc`, `n_boot`, `n_init_unified`, `ademp_R`, `ademp_B_ext`, `lpa_R`, `lpa_B_blrt`,
  `sens_R`, `sens_B_ext`, `n1000_R`, `n1000_B_ext`, `ef_R`, `ef_B_ext`, `stage4_R`, `stage5_R`,
  `stage5_R_justification`, `oracle_R`, `oracle_n_train`, `g_delta_main`, `g_delta_grid`,
  `ridge_alpha_grid`, `logit_C_grid`, `inner_folds`, `l2_fixed_v4`, `hgb_params`, `rk_n_pop`, `rk_max_trials`.
- `timing_seconds` (`dict[str, float]`): tempo de parede de cada bloco.
- `unit_tests` (`list[dict]`): resultado da suíte `--run-tests` executada antes da auditoria
  (`test`, `status`, `seconds`, `detail`).
- `figures` (`dict[str, str]`): arquivos SVG gerados (`fig1`–`fig5`, `figS1`).
- `artifacts` (`dict`): nomes de `SCHEMA.md` e `requirements.txt`.

## 2. `scenarios.{A|B|C|D}` (bancos ilustrativos, n = 300)
- `skew_audit`: `mean_skew_maladaptive`, `min_cat_prop` (efeito piso), `max_cat_prop` (efeito teto).
  Em D impõe-se `mean_skew_maladaptive > 0,5` e `min_cat_prop > 3 × max_cat_prop`.
- `reliability`:
  - `less_2item` (`list`): `dim`, `r_ii`, `rho_sb` (Spearman-Brown) nas 14 dimensões LESS de 2 itens
    (ômega não identificado com < 3 itens).
  - `long_scales_alpha` (`dict`): alfa de Cronbach das 6 subescalas DERS, 2 ERQ e 3 DASS-21.
  - `omega_total_paf` (`dict` por subescala DERS/ERQ/DASS-21): **ômega total de McDonald** obtido por
    fatoração de eixos principais **iterada** (PAF; comunalidades iniciais = SMC) na matriz de correlações de
    Pearson com 1 fator comum (nunca componentes principais): `omega_t = 1 − Σψ_i / (1ᵀR1)`, com
    `omega_model_implied`, `min_loading`, `mean_communality`, `converged`, `n_iter`, `heywood`, `method`.
  - `omega_total_paf_blocks`: `DERS_total_6f` (36 itens, 6 fatores) e `DASS_total_3f` (21 itens, 3 fatores).
  - `omega_reference`: Zinbarg, Revelle, Yovel & Li (2005); McDonald (1999).
- `block_sensitivity`: ARI entre partições K-Means (K=2) com 22 dimensões, blocos iguais e 74 itens.
- `external_assoc`: `r_rb`, `p_mw`, `n_c0`, `n_c1`.
- `mc_nulls`: `sil_obs`, `p_gauss`, `mcse_p_gauss`, `sil_gauss_{mean,sd,q95}`, `p_copula`, `mcse_p_copula`,
  `sil_copula_{mean,sd,q95}` (cópula gaussiana com correlação latente `2 sin(π ρ_s / 6)` e marginais empíricas).
- `gmm.{spherical|diag|tied|full}.{1|2|3}`: `bic`, `ll`, `converged`, `ari_vs_km`, `ari_vs_gt`;
  `best_k_bic`, `delta_bic_2_1`, `delta_bic_3_1`.
- `bootstrap`: `ari_inbag_{mean,sd,median}`, `ari_oob_{mean,sd,median}`.
- `incremental_validity`: idêntico a `incremental_validity_unified.configs.{A|B|C|D}_K2` (ver §4).
- `gt_ari_k2` / `gt_ari_k3`: ARI contra o *ground truth* (B e C).

## 3. `surrogates.{A|B|C|D}` (Estágio 5, amostra observada)
- `exact_margin_max_err_dim` / `exact_margin_max_err_item` (`< 1e-12`): decomposição analítica de
  `m(x) = ||z−μ0||² − ||z−μ1||²` nas 22 dimensões e nos 74 itens.
- `{dims_22|items_74}.{linear_ridge|rf_path_dependent|rf_interventional}`: `r2_insample`, `r2_cv5_fidelity`, `rmse`,
  `additivity.{max_err, mean_abs_err, median_abs_err}` (TreeSHAP: `max_err < 1e-9` imposto por `assert`,
  com alinhamento IEEE-754 float32→float64 e refinamento float64), `alignment_full_ref.{mae, r_magnitude,
  rho_magnitude, r_signed, sign_agreement}`; o interventional tem `n_bg = 60` e `alignment_bg60_ref`.

## 4. `incremental_validity_unified` (Estágio 4, pipeline unificado — novo na v5)
- `config`: `n`, `n_folds`, `fold_seed`, `fold_sizes`, `y_bin_rule`, `cluster_coding` (K=2: coluna 0/1;
  K=3: one-hot com 2 colunas), `g_delta_main` (2,0), `g_delta_grid` ([0; 1,0; 2,0]), `comparators`.
- `brier_base_invariance_B_K2_vs_K3`: `max_abs_diff` (= 0) e `n_checked`. Os modelos-base não usam o rótulo
  de cluster; a igualdade é imposta por `assert` (corrige a divergência 0,1361 vs. 0,0849 de versões anteriores).
- `G_descriptives.delta{0.0|1.0|2.0}`: `criterion_mean_by_true_class`, `lat0_mean_by_true_class`,
  `non_monotonic_in_lat0`, `kruskal_p_true_classes`; e `kmeans_k3_kruskal_p`, `kmeans_k3_ari_vs_gt`.
- `configs.{A_K2|B_K2|C_K2|D_K2|B_K3|G_K3|G_K2|G_K3_delta0.0|G_K3_delta1.0|G_K3_delta2.0}`:
  - `k`, `cluster_coding`, `y_bin_prevalence_oof`.
  - `ols_insample_linear`: `r2_base`, `r2_plus`, `delta_r2`, `df_num` (K−1), `p_value` (F parcial).
  - Comparadores `{linear|bspline|model_22d|model_22d_fixed_l2|hgb_22d}`, cada um com
    `r2_base`, `r2_plus`, `delta_r2`, `delta_r2_ci95`, `auc_base`, `auc_plus`, `delta_auc`, `delta_auc_ci95`,
    `brier_base`, `brier_plus`, `delta_brier`, `delta_brier_ci95` (bootstrap pareado, 500 réplicas),
    `cal_slope_base`, `cal_slope_plus` (ideal = 1,0).
    - `linear`: escore contínuo total (Ridge α=1e-4; LogL2 l2=1e-2).
    - `bspline`: B-spline cúbica do escore (α = l2 = 1,0).
    - `model_22d`: 22 dimensões com **CV aninhada** (RidgeCV com grade `ridge_alpha_grid`; LogisticRegressionCV
      estratificada com 5 folds internos, log-loss, grade `logit_C_grid`, C = 1/l2).
    - `model_22d_fixed_l2`: referência rastreável da v4 (Ridge α=10; LogL2 l2=5,0). Reproduz `audit_results_v4.json`.
    - `hgb_22d`: HistGradientBoostingRegressor/Classifier (`hgb_params`), 4º comparador não linear multivariado.
  - `nested_cv_selection`: hiperparâmetros escolhidos por fold (`ridge_alpha_selected_{base,plus}`,
    `logit_l2_selected_{base,plus}`), grades e `l2_fixed_v4`.
  - `hgb_params`.

## 5. `perturbations`
- `mar`: ~13,7% de ausência MAR na ERQ (Cenário B); `pct_out_of_range_*` = 0,0 (MICE-PMM Tipo 1);
  recuperação de médias e ARI (listwise vs. MICE-PMM com e sem DASS-21).
- `reverse_coding_error`: itens omitidos `LESS_3` e `DERS_7` (primeiro item da subescala DERS_02_Metas, único
  item reverso dessa subescala), `ari_clean_vs_buggy_k2` e, por item, `r_item_rest_{clean,buggy}` e
  `r_raw_shap_{clean,buggy}`.

## 6. `edge_cases_B`
- 4 perfis com **IDs únicos** (garantido por `assert`): o caso de fronteira (menor |m(x)|) é escolhido primeiro;
  as discordâncias (Cluster 1/critério baixo; Cluster 0/critério alto) e o caso instável (maior troca OOB)
  excluem IDs já atribuídos. Campos: `profile`, `id_registro`, `cluster_km2`, `dass_total`, `silhouette_i`,
  `margin_m_x`, `abs_margin`, `oob_flip_rate`.

## 7. `asymmetric_loss.{B|D}`
- `{2:1|3:1|5:1}`: `w_fn`, `w_fp`, `bayes_threshold_p` (p* = w_FP/(w_FP+w_FN)).
  - `overall` e `boundary_q20` (|m(x)| ≤ percentil 20; `eps_threshold`, `n_boundary`): `loss_kmeans`;
    modelo 22D com CV aninhada — `loss_model_22d`, `delta_loss_22d_minus_km`, `delta_loss_ci95`,
    `relative_reduction_pct`; referência v4 (l2 = 5,0) — mesmas chaves com sufixo `_fixed_l2`.
- `calibration_oof`: `cal_slope_nested`, `cal_slope_fixed_l2`, `brier_nested`, `brier_fixed_l2`,
  `logit_l2_selected_per_fold`, `l2_fixed_v4`.

## 8. `top5_item_benchmark.{B|C}`
- `top5_items` e `methods.{linear_ridge|rf_path_dependent|rf_interventional}`: `mae_top5`, `spearman_rho_top5`,
  `pearson_r_top5`, `sign_agreement_top5`; `figure` (`figS1_top5_benchmark.svg`).

## 9. `ademp` (n = 300, p = 22)
- `config`: `R`, `B_ext`, `n_init`, `n`, `p`.
- `scenarios.{A|B|C|D}`: `R`, `reject_rate_gauss`, `mcse_gauss`, `reject_rate_copula`, `mcse_copula`,
  `ari_gt_median`, `ari_gt_q25`, `ari_gt_q75`, `gmm_non_convergence_rate`, `gmm_tied_k_prop`, `gmm_full_k_prop`.
  Em D (v5): `reject_rate_copula_rk`, `mcse_copula_rk`, `rk_rmsr_final_median`, `rk_rmsr_spearman_approx_median`,
  `rk_n_iter_median` (nulo de Ruscio & Kaczetow nas MESMAS réplicas; fluxo aleatório separado).

## 10. `lpa_blrt_lmr`
- `config`: `R` (100), `B_blrt` (100), `n_init`, `n`, `p`.
- `scenarios.{A|B|C|D}.{diag|tied}`: `{1_vs_2|2_vs_3}.{reject_rate_blrt, mcse_blrt}`,
  `selected_k_blrt_prop`. (O LMR-LRT foi retirado na v1.0.1: a versão anterior usava uma referência qui-quadrado que não é a de Lo et al., 2001.)

## 11. `sensitivity_np` (Tabela S1)
- `config`, `config_n1000`.
- `conditions.{n600_p22|n300_p10|n1000_p22}.{A|B|C|D}`: mesmas métricas de `ademp`. **v5**: o Cenário A passa a
  integrar `n1000_p22` (sementes 95000 + r; B, C e D mantêm as sementes da v4). `n600_p22.D` e `n1000_p22.D`
  incluem os campos `*_rk` do nulo de Ruscio & Kaczetow.

## 12. `copula_calibration` (novo na v5)
- `scenario` (`"D"`), `nominal_alpha` (0,05).
- `rows.{n300|n600|n1000}`: `R`, `B_ext`, `type1_spearman_copula`, `mcse_spearman_copula`, `type1_rk_copula`,
  `mcse_rk_copula`, `type1_gaussian`, `rk_rmsr_final_median`, `rk_rmsr_spearman_approx_median`.
  Como D não tem classes, toda rejeição é Erro Tipo I.
- Método R&K (2008): população intermediária de `rk_n_pop` casos, números aleatórios comuns, marginais
  reamostradas das observadas, atualização `R_int ← R_int + m (R_alvo − R_reproduzida)` com multiplicador
  reduzido à metade sem melhora do RMSR, parada após `rk_max_trials` tentativas (variante de posto completo).

## 13. `generalization_ef` (Tabela S2)
- `scenarios.{E|F_A|F_B}`: mesmas métricas de `ademp`.

## 14. `bayes_oracle` (novo na v5)
- `config`: `R`, `n`, `n_train_qda`, `levels`, `seeds` (mesmas sementes ADEMP de B e C).
- `observed.{B|C}` (seed 42): `k_true`, `ari_bayes_latent` (i), `ari_bayes_items_continuous` (ii),
  `ari_qda_plugin_likert` (iii), `ari_lda_plugin_likert` (iii-b), `ari_kmeans`, `ari_gmm_{tied,full,diag}`,
  acurácias alinhadas `acc_*`, `ceiling_order_latent_ge_practical`.
- `replicates.{B|C}`: resumo multi-réplica (§0) de cada ARI e de `gap_{qda,lda,latent}_minus_kmeans`.

## 15. `stage4_multireplica` (novo na v5)
- `config`: `R`, `n`, `seed_base`, `configs`, `comparators`, `pairing`, `bootstrap_ci_per_rep` (false),
  `base_invariance_asserted_each_rep` (true).
- `configs.{A_K2|B_K2|C_K2|D_K2|B_K3|G_K3|G_K3_delta0.0|G_K3_delta1.0}.{comparador}`: resumo multi-réplica de
  `delta_r2`, `delta_auc`, `delta_brier`, `cal_slope_base`, `cal_slope_plus`, `brier_base`, `auc_base`, `r2_base`;
  `prop_delta_auc_gt0`, `prop_delta_r2_gt0`, `prop_delta_brier_lt0` (`prop`, `mcse`);
  `ridge_alpha_median_plus` e `logit_l2_median_plus` (resumos).

## 16. `stage5_multireplica` (novo na v5)
- `config`: `R`, `n`, `seed_base`, `rf`, `n_bg`.
- `scenarios.{A|B|C|D}`: resumos multi-réplica com chaves `"{dims_22|items_74}.{método}.r2_cv5_fidelity"`,
  `"...full_ref.{rho_magnitude|r_signed|sign_agreement|mae}"` e, para `rf_interventional`, `"...bg60_ref.*"`;
  `max_additivity_err_all_reps` (< 1e-9) e `max_exact_margin_err_all_reps` (< 1e-12).
"""


# =============================================================================
# 12. EXECUÇÃO PRINCIPAL
# =============================================================================

def _run_ademp_for_scenario(scen: str, s_idx: int, R: int, B_ext: int,
                            n_init: int, n_workers: int) -> Dict:
    tasks = [
        (scen, RANDOM_STATE + 1000 * (s_idx + 1) + r, N_SAMPLES, None, B_ext, n_init)
        for r in range(R)
    ]
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            reps = list(ex.map(_ademp_single_rep, tasks))
    else:
        reps = [_ademp_single_rep(t) for t in tasks]
    return _aggregate_ademp_reps(reps, scen)


def _run_sens_condition(cond_name: str, n_obs: int, dims: Optional[List[str]],
                        seed_base: int, R: int, B_ext: int,
                        n_init: int, n_workers: int) -> Dict:
    cond_out = {}
    for s_idx, scen in enumerate(("A", "B", "C", "D")):
        tasks = [
            (scen, seed_base + 1000 * (s_idx + 1) + r, n_obs, dims, B_ext, n_init)
            for r in range(R)
        ]
        if n_workers > 1:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                reps = list(ex.map(_ademp_single_rep, tasks))
        else:
            reps = [_ademp_single_rep(t) for t in tasks]
        cond_out[scen] = _aggregate_ademp_reps(reps, scen)
    return cond_out




# =============================================================================
# 13. MÓDULOS DE ELEVAÇÃO v4 (LPA/BLRT/LMR-LRT, E/F, n=1000, PERDA ASSIMÉTRICA, TOP-5)
# =============================================================================

def _fit_gmm_with_sampler(X: np.ndarray, k: int, cov_type: str = "diag",
                          n_init: int = N_INIT_UNIFIED, max_iter: int = 300,
                          reg_covar: float = 1e-5, seed: int = RANDOM_STATE) -> Dict:
    """Ajusta GMM/LPA retornando ll, bic, converged, n_params e parâmetros para bootstrap paramétrico."""
    n, p = X.shape
    n_params = _gmm_n_params(k, p, cov_type)
    if HAS_SKLEARN:
        gm = SklearnGMM(
            n_components=k, covariance_type=cov_type, n_init=n_init,
            max_iter=max_iter, tol=1e-4, reg_covar=reg_covar, random_state=seed,
        )
        gm.fit(X)
        return {
            "labels": gm.predict(X),
            "bic": float(gm.bic(X)),
            "ll": float(gm.score(X) * n),
            "converged": bool(gm.converged_),
            "n_params": n_params,
            "weights": gm.weights_.copy(),
            "means": gm.means_.copy(),
            "covariances": gm.covariances_.copy(),
            "cov_type": cov_type,
        }

    labels, bic, conv, ll = fit_gmm(X, k=k, cov_type=cov_type, n_init=n_init,
                                    max_iter=max_iter, reg_covar=reg_covar, seed=seed)
    weights = np.array([(labels == j).sum() + 1e-6 for j in range(k)], dtype=np.float64)
    weights /= weights.sum()
    means = np.zeros((k, p), dtype=np.float64)
    for j in range(k):
        m = labels == j
        means[j] = X[m].mean(axis=0) if np.any(m) else X.mean(axis=0)
    if cov_type == "diag":
        covs = np.zeros((k, p), dtype=np.float64)
        for j in range(k):
            m = labels == j
            covs[j] = np.var(X[m], axis=0) + reg_covar if m.sum() > 1 else np.ones(p)
    elif cov_type == "tied":
        covs = np.zeros((p, p), dtype=np.float64)
        for j in range(k):
            m = labels == j
            if m.sum() > 0:
                d = X[m] - means[j]
                covs += d.T @ d
        covs = covs / n + reg_covar * np.eye(p)
    else:
        covs = np.zeros((k, p, p), dtype=np.float64)
        for j in range(k):
            m = labels == j
            if m.sum() > 1:
                d = X[m] - means[j]
                covs[j] = (d.T @ d) / m.sum() + reg_covar * np.eye(p)
            else:
                covs[j] = np.eye(p)
    return {
        "labels": labels,
        "bic": float(bic),
        "ll": float(ll),
        "converged": bool(conv),
        "n_params": n_params,
        "weights": weights,
        "means": means,
        "covariances": covs,
        "cov_type": cov_type,
    }


def _sample_from_gmm_params(gmm_fit: Dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Gera amostra paramétrica sintética a partir de um GMM/LPA ajustado sob H0."""
    weights = gmm_fit["weights"]
    means = gmm_fit["means"]
    covs = gmm_fit["covariances"]
    cov_type = gmm_fit["cov_type"]
    k, p = means.shape
    comps = rng.choice(k, size=n, p=weights)
    X_sim = np.empty((n, p), dtype=np.float64)
    if cov_type == "tied":
        L = np.linalg.cholesky(0.5 * (covs + covs.T) + 1e-6 * np.eye(p))
        for j in range(k):
            m = comps == j
            if np.any(m):
                X_sim[m] = means[j] + rng.standard_normal((int(m.sum()), p)) @ L.T
    elif cov_type == "diag":
        for j in range(k):
            m = comps == j
            if np.any(m):
                X_sim[m] = means[j] + rng.standard_normal((int(m.sum()), p)) * np.sqrt(np.maximum(covs[j], 1e-6))
    else:
        for j in range(k):
            m = comps == j
            if np.any(m):
                c = 0.5 * (covs[j] + covs[j].T) + 1e-6 * np.eye(p)
                L = np.linalg.cholesky(c)
                X_sim[m] = means[j] + rng.standard_normal((int(m.sum()), p)) @ L.T
    return X_sim


def _lpa_blrt_lmr_single_rep(args: Tuple) -> Dict:
    """Uma réplica de LPA (diag e tied) com BLRT para K=1 vs 2 e K=2 vs 3.

    v1.0.1: o ajuste observado e os ajustes nas reamostras usam a mesma função e as mesmas
    configurações (n_init, max_iter, tol, reg_covar). O LMR-LRT foi retirado: a versão anterior
    comparava a estatística ajustada a um qui-quadrado com gl = diferença de parâmetros, o que
    não é a distribuição de referência de Lo, Mendell e Rubin (2001)."""
    scenario, rep_seed, n_obs, B_blrt, n_init = args
    item_meta, crit_meta = build_item_metadata()
    data = generate_scenario_data(scenario, item_meta, crit_meta, n=n_obs, seed=rep_seed)
    _, dims_raw = recode_and_aggregate(data["df_raw"], item_meta)
    Z, _, _ = zscore_fit_transform(dims_raw.to_numpy(dtype=np.float64))
    rng = np.random.default_rng(rep_seed + 44000)

    out = {}
    for cov_t in ("diag", "tied"):
        fits = {
            k: _fit_gmm_with_sampler(Z, k=k, cov_type=cov_t, n_init=n_init, max_iter=300, seed=rep_seed + 100 * k)
            for k in (1, 2, 3)
        }
        cov_res = {}
        for k0, k1 in ((1, 2), (2, 3)):
            lrt_obs = max(0.0, 2.0 * (fits[k1]["ll"] - fits[k0]["ll"]))
            # BLRT (McLachlan, 1987; Nylund et al., 2007): reamostras ajustadas exatamente como o observado
            exceed = 0
            for b in range(B_blrt):
                Zb = _sample_from_gmm_params(fits[k0], n_obs, rng)
                ll0_b = _fit_gmm_with_sampler(Zb, k=k0, cov_type=cov_t, n_init=n_init, max_iter=300,
                                              seed=rep_seed + 5000 + b * 10 + k0)["ll"]
                ll1_b = _fit_gmm_with_sampler(Zb, k=k1, cov_type=cov_t, n_init=n_init, max_iter=300,
                                              seed=rep_seed + 5000 + b * 10 + k1)["ll"]
                lrt_b = max(0.0, 2.0 * (ll1_b - ll0_b))
                if lrt_b >= lrt_obs:
                    exceed += 1
            p_blrt = float((1 + exceed) / (B_blrt + 1))
            cov_res[f"{k0}_vs_{k1}"] = {
                "reject_blrt": int(p_blrt < 0.05),
                "lrt_obs": float(lrt_obs),
                "p_blrt": p_blrt,
            }
        # Melhor K sequencial por BLRT
        if cov_res["1_vs_2"]["reject_blrt"] == 0:
            cov_res["selected_k_blrt"] = 1
        elif cov_res["2_vs_3"]["reject_blrt"] == 0:
            cov_res["selected_k_blrt"] = 2
        else:
            cov_res["selected_k_blrt"] = 3
        out[cov_t] = cov_res
    return out


def agregar_lpa_blrt(reps: List[Dict], R: int) -> Dict:
    """Agrega as réplicas de _lpa_blrt_lmr_single_rep (taxas de rejeição, MCSE e K escolhido)."""
    scen_agg = {}
    for cov_t in ("diag", "tied"):
        c_agg = {}
        for pair in ("1_vs_2", "2_vs_3"):
            r_blrt = float(np.mean([x[cov_t][pair]["reject_blrt"] for x in reps]))
            c_agg[pair] = {
                "reject_rate_blrt": r_blrt,
                "mcse_blrt": float(np.sqrt(r_blrt * (1.0 - r_blrt) / R)),
            }
        ks = [x[cov_t]["selected_k_blrt"] for x in reps]
        c_agg["selected_k_blrt_prop"] = {str(k): float(np.mean([v == k for v in ks])) for k in (1, 2, 3)}
        scen_agg[cov_t] = c_agg
    return scen_agg


def run_lpa_blrt_lmr_experiment(R: int = LPA_R, B_blrt: int = LPA_B_BLRT,
                                n_init: int = N_INIT_UNIFIED, n_workers: int = 4) -> Dict:
    """Experimento LPA com BLRT nos 4 cenários (Tabela 3). Nome mantido por compatibilidade."""
    res = {"config": {"R": R, "B_blrt": B_blrt, "n_init": n_init, "n": N_SAMPLES, "p": 22}, "scenarios": {}}
    for s_idx, scen in enumerate(("A", "B", "C", "D")):
        tasks = [(scen, RANDOM_STATE + 80000 + 1000 * s_idx + r, N_SAMPLES, B_blrt, n_init) for r in range(R)]
        reps = _parallel_map(_lpa_blrt_lmr_single_rep, tasks, n_workers, f"LPA/BLRT Cenário {scen}")
        res["scenarios"][scen] = agregar_lpa_blrt(reps, R)
    return res


def run_generalization_ef_experiment(R: int = EF_R, B_ext: int = EF_B_EXT,
                                     n_init: int = N_INIT_UNIFIED, n_workers: int = 4) -> Dict:
    """Tabela Suplementar S2: Cenário E (bimodal 1D) e Cenários F_A / F_B (5% respondentes aleatórios)."""
    res = {"config": {"R": R, "B_ext": B_ext, "n_init": n_init, "n": N_SAMPLES, "p": 22}, "scenarios": {}}
    for s_idx, scen in enumerate(("E", "F_A", "F_B")):
        tasks = [(scen, 90000 + 1000 * (s_idx + 1) + r, N_SAMPLES, None, B_ext, n_init) for r in range(R)]
        reps = _parallel_map(_ademp_single_rep, tasks, n_workers, f"Generalização Cenário {scen}")
        res["scenarios"][scen] = _aggregate_ademp_reps(reps, scen)
    return res


N1000_SEED_BASE = {"A": 95000, "B": 96000, "C": 97000, "D": 98000}  # B, C, D idênticos à v4


def run_n1000_sensitivity(R: int = N1000_R, B_ext: int = N1000_B_EXT,
                          n_init: int = N_INIT_UNIFIED, n_workers: int = 4,
                          rk_scenarios: Tuple[str, ...] = ("D",)) -> Dict:
    """Extensão da Tabela S1: n=1000, p=22 para Cenários A (novo na v5), B, C e D."""
    res = {"config": {"R": R, "B_ext": B_ext, "n_init": n_init, "n": 1000, "p": 22,
                      "seed_base": N1000_SEED_BASE}, "scenarios": {}}
    for scen in ("A", "B", "C", "D"):
        tasks = [(scen, N1000_SEED_BASE[scen] + r, 1000, None, B_ext, n_init, scen in rk_scenarios)
                 for r in range(R)]
        reps = _parallel_map(_ademp_single_rep, tasks, n_workers, f"n=1000 p=22 Cenário {scen}")
        res["scenarios"][scen] = _aggregate_ademp_reps(reps, scen)
    return res


def run_asymmetric_loss_audit(scenarios_raw: Dict, seed: int = RANDOM_STATE) -> Dict:
    """
    Quantificação consequencial simulada (função de perda decisória assimétrica), v5:
    custo esperado sob w_FN : w_FP em {2:1, 3:1, 5:1} entre a partição rígida K-Means (K=2)
    e o modelo dimensional 22D com limiar ótimo de Bayes p* = w_FP / (w_FP + w_FN).
    v5: o modelo 22D principal usa l2 escolhido por CV aninhada (LogisticRegressionCV no fold
    de treino); o l2 = 5,0 fixo da v4 é mantido como referência rastreável (mesmos folds e
    mesmas réplicas bootstrap: reproduz os valores da v4). Inclui inclinação de calibração OOF.
    """
    out = {}
    for scen in ("B", "D"):
        res = scenarios_raw[scen]
        X_raw = res["dims_raw"].to_numpy(dtype=np.float64)
        y = res["dass"]["DASS_Total"].to_numpy(dtype=np.float64)
        n = len(y)
        rng = np.random.default_rng(seed + (10 if scen == "B" else 20))
        folds = np.array_split(rng.permutation(n), 5)

        oof_y_bin = np.zeros(n, dtype=int)
        oof_km_pred = np.zeros(n, dtype=int)
        oof_prob = {"nested": np.zeros(n), "fixed_l2": np.zeros(n)}
        oof_abs_margin = np.zeros(n, dtype=np.float64)
        l2_sel = []

        for fi in range(5):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(5) if j != fi])
            Z_tr, mu_tr, sd_tr = zscore_fit_transform(X_raw[tr])
            Z_te = zscore_transform(X_raw[te], mu_tr, sd_tr)
            lab_tr, cen_tr, _ = kmeans_pp(Z_tr, k=2, n_init=N_INIT_UNIFIED, seed=seed + 300 + fi)
            lab_te = np.argmin(cdist(Z_te, cen_tr, metric="sqeuclidean"), axis=1)
            w_d = 2.0 * (cen_tr[1] - cen_tr[0])
            c_d = float(np.sum(cen_tr[0] ** 2 - cen_tr[1] ** 2))
            m_te = Z_te @ w_d + c_d

            thr_y = float(np.percentile(y[tr], 67))
            yb_tr = (y[tr] >= thr_y).astype(int)
            yb_te = (y[te] >= thr_y).astype(int)
            if y[tr][lab_tr == 0].mean() > y[tr][lab_tr == 1].mean():
                lab_te = 1 - lab_te

            w_fix = fit_logistic_l2(Z_tr, yb_tr.astype(np.float64), l2=L2_FIXED_V4)
            w_cv, l2_f = fit_logistic_cv(Z_tr, yb_tr, seed=seed + 900 + fi)
            l2_sel.append(l2_f)
            oof_y_bin[te] = yb_te
            oof_km_pred[te] = lab_te
            oof_prob["fixed_l2"][te] = predict_logistic_proba(Z_te, w_fix)
            oof_prob["nested"][te] = predict_logistic_proba(Z_te, w_cv)
            oof_abs_margin[te] = np.abs(m_te)

        eps_q20 = float(np.quantile(oof_abs_margin, 0.20))
        border_mask = oof_abs_margin <= eps_q20

        rng_b = np.random.default_rng(seed + 888)
        boot_all = rng_b.integers(0, n, size=(500, n))
        b_idx_pool = np.where(border_mask)[0]
        boot_bor = rng_b.integers(0, len(b_idx_pool), size=(500, len(b_idx_pool)))

        ratios = {}
        for w_fn in (2.0, 3.0, 5.0):
            w_fp = 1.0
            p_star = w_fp / (w_fp + w_fn)

            def loss_vec(y_t, y_p):
                return w_fn * ((y_t == 1) & (y_p == 0)) + w_fp * ((y_t == 0) & (y_p == 1))

            l_km = loss_vec(oof_y_bin, oof_km_pred).astype(np.float64)
            entry = {"w_fn": w_fn, "w_fp": w_fp, "bayes_threshold_p": float(p_star),
                     "overall": {"loss_kmeans": float(np.mean(l_km))},
                     "boundary_q20": {"eps_threshold": eps_q20, "n_boundary": int(len(b_idx_pool)),
                                      "loss_kmeans": float(np.mean(l_km[b_idx_pool]))}}
            for meth, suffix in (("nested", ""), ("fixed_l2", "_fixed_l2")):
                l_22 = loss_vec(oof_y_bin, (oof_prob[meth] >= p_star).astype(int)).astype(np.float64)
                b_all_d = np.mean(l_22[boot_all] - l_km[boot_all], axis=1)
                l_km_b, l_22_b = l_km[b_idx_pool], l_22[b_idx_pool]
                b_bor_d = np.mean(l_22_b[boot_bor] - l_km_b[boot_bor], axis=1)
                entry["overall"].update({
                    f"loss_model_22d{suffix}": float(np.mean(l_22)),
                    f"delta_loss_22d_minus_km{suffix}": float(np.mean(l_22) - np.mean(l_km)),
                    f"delta_loss_ci95{suffix}": [float(np.quantile(b_all_d, 0.025)), float(np.quantile(b_all_d, 0.975))],
                    f"relative_reduction_pct{suffix}": float((np.mean(l_km) - np.mean(l_22)) / max(np.mean(l_km), 1e-12)),
                })
                entry["boundary_q20"].update({
                    f"loss_model_22d{suffix}": float(np.mean(l_22_b)),
                    f"delta_loss_22d_minus_km{suffix}": float(np.mean(l_22_b) - np.mean(l_km_b)),
                    f"delta_loss_ci95{suffix}": [float(np.quantile(b_bor_d, 0.025)), float(np.quantile(b_bor_d, 0.975))],
                    f"relative_reduction_pct{suffix}": float((np.mean(l_km_b) - np.mean(l_22_b)) / max(np.mean(l_km_b), 1e-12)),
                })
            ratios[f"{int(w_fn)}:1"] = entry
        ratios["calibration_oof"] = {
            "cal_slope_nested": compute_calibration_slope(oof_y_bin, oof_prob["nested"]),
            "cal_slope_fixed_l2": compute_calibration_slope(oof_y_bin, oof_prob["fixed_l2"]),
            "brier_nested": float(np.mean((oof_y_bin - oof_prob["nested"]) ** 2)),
            "brier_fixed_l2": float(np.mean((oof_y_bin - oof_prob["fixed_l2"]) ** 2)),
            "logit_l2_selected_per_fold": [float(v) for v in l2_sel],
            "l2_fixed_v4": L2_FIXED_V4,
        }
        out[scen] = ratios
    return out


def run_top5_item_benchmark(surrogates_raw: Dict, item_meta: pd.DataFrame, out_dir: Path) -> Dict:
    """
    Benchmark de explicabilidade nos 5 itens de maior |phi_geom| nos Cenários B e C
    (Spearman rho, Pearson r, MAE e concordância de sinal) + Figura Suplementar S1.
    """
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    item_names = item_meta["item"].tolist()
    out = {}

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8))
    methods = [
        ("linear_ridge", "phi_lin", "Baseline Linear (Ridge)", OKABE_ITO["green"], "phi_exact_full"),
        ("rf_path_dependent", "phi_pd", "RF + TreeSHAP Path-Dep.", OKABE_ITO["blue"], "phi_exact_full"),
        ("rf_interventional", "phi_iv", "RF + TreeSHAP Interv. (ref. 60)", OKABE_ITO["vermilion"], "phi_exact_bg60"),
    ]

    for r_i, scen in enumerate(("B", "C")):
        arrs = surrogates_raw[scen]["_arrays"]["items_74"]
        phi_ex_full = arrs["phi_exact_full"]
        imp_ex = np.mean(np.abs(phi_ex_full), axis=0)
        top5_idx = np.argsort(imp_ex)[::-1][:5]
        top5_names = [item_names[i] for i in top5_idx]

        scen_res = {"top5_items": top5_names, "methods": {}}
        for c_i, (m_key, phi_key, m_lbl, col, ex_key) in enumerate(methods):
            phi_ex = arrs[ex_key][:, top5_idx]
            phi_su = arrs[phi_key][:, top5_idx]
            mae = float(np.mean(np.abs(phi_ex - phi_su)))
            rho_ind = float(stats.spearmanr(phi_ex.ravel(), phi_su.ravel()).statistic)
            r_ind = float(np.corrcoef(phi_ex.ravel(), phi_su.ravel())[0, 1])
            nz = (np.abs(phi_ex) > 1e-12) & (np.abs(phi_su) > 1e-12)
            sign_ag = float(np.mean(np.sign(phi_ex[nz]) == np.sign(phi_su[nz])))
            scen_res["methods"][m_key] = {
                "mae_top5": mae,
                "spearman_rho_top5": rho_ind,
                "pearson_r_top5": r_ind,
                "sign_agreement_top5": sign_ag,
            }

            ax = axes[r_i, c_i]
            x_v = phi_ex.ravel()
            y_v = phi_su.ravel()
            lo = min(float(x_v.min()), float(y_v.min())) * 1.08
            hi = max(float(x_v.max()), float(y_v.max())) * 1.08
            ax.plot([lo, hi], [lo, hi], linestyle="--", color="#64748B", linewidth=1.1)
            ax.scatter(x_v, y_v, s=12, alpha=0.45, color=col, edgecolors="none")
            ax.set_title(f"Cenário {scen} (Top-5 Itens) — {m_lbl}\nρ = {rho_ind:.3f} | MAE = {mae:.3f}", fontsize=8.5)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            if r_i == 1:
                ax.set_xlabel("φ_geom exato (individual)")
            if c_i == 0:
                ax.set_ylabel("φ_substituto (individual)")
            ax.grid(alpha=0.22, linestyle="--")

        out[scen] = scen_res

    fig.tight_layout(pad=1.2)
    p_svg = fig_dir / "figS1_top5_benchmark.svg"
    fig.savefig(p_svg, format="svg", bbox_inches="tight")
    fig.savefig(fig_dir / "figS1_top5_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    out["figure"] = p_svg.name
    return out


# =============================================================================
# 14. MÓDULOS v5: PIPELINE UNIFICADO (A-D, B K=3, G K=3), ORÁCULO DE BAYES,
#     MULTI-RÉPLICA DOS ESTÁGIOS 4 E 5, CALIBRAÇÃO DA CÓPULA, SANEAMENTO E TESTES
# =============================================================================

def _summ(vals, seed: int = RANDOM_STATE, n_boot: int = 1000) -> Dict:
    """Mediana [IIQ], média, MCSE da média (sd/sqrt(R)) e MCSE da mediana (bootstrap das réplicas)."""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    R = len(v)
    if R == 0:
        return {"R": 0}
    out = {
        "R": int(R),
        "median": float(np.median(v)),
        "q25": float(np.quantile(v, 0.25)),
        "q75": float(np.quantile(v, 0.75)),
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)) if R > 1 else 0.0,
        "mcse_mean": float(np.std(v, ddof=1) / np.sqrt(R)) if R > 1 else None,
    }
    if R > 1:
        rng = np.random.default_rng(seed)
        meds = np.median(v[rng.integers(0, R, size=(n_boot, R))], axis=1)
        out["mcse_median"] = float(np.std(meds, ddof=1))
    else:
        out["mcse_median"] = None
    return out


def _prop(vals, cond) -> Dict:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return {"prop": None, "mcse": None}
    pr = float(np.mean(cond(v)))
    return {"prop": pr, "mcse": float(np.sqrt(pr * (1.0 - pr) / len(v)))}


def _strip_private(d):
    if isinstance(d, dict):
        return {k: _strip_private(v) for k, v in d.items() if not str(k).startswith("_")}
    if isinstance(d, list):
        return [_strip_private(x) for x in d]
    return d


def _json_clean(obj):
    """Remove chaves privadas ('_...'), converte tipos NumPy e NaN/Inf -> null."""
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return [_json_clean(x) for x in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


# ---------------------------------------------------------------------------
# 14.1 Saneamento de dados psicométricos reais (vírgula decimal brasileira)
# ---------------------------------------------------------------------------

_NA_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", ".", "?", "sem resposta", "ns", "nr"}


def _parse_br_number(x) -> Tuple[float, str]:
    """Converte um valor textual para float aceitando vírgula decimal e ponto de milhar (pt-BR)."""
    if x is None:
        return np.nan, "na"
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        return float(x), "numeric"
    t = str(x).replace(" ", " ").strip().strip('"').strip("'").strip()
    if t.lower() in _NA_TOKENS:
        return np.nan, "na"
    t = t.replace(" ", "")
    kind = "numeric_text"
    if "," in t:
        if "." in t:  # 1.234,5 -> 1234.5
            if t.rfind(",") > t.rfind("."):
                t = t.replace(".", "").replace(",", ".")
            else:      # 1,234.5 (formato en-US)
                t = t.replace(",", "")
        else:
            t = t.replace(",", ".")
        kind = "decimal_comma"
    try:
        return float(t), kind
    except ValueError:
        return np.nan, "unparseable"


def sanitize_psychometric_dataframe(df: pd.DataFrame, item_meta: Optional[pd.DataFrame] = None,
                                    id_col: str = "id_registro",
                                    enforce_integer: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """
    Saneamento auditável de bancos psicométricos (antes da recodificação/agregação):
    - remove espaços (inclusive NBSP) e aspas; tokens de ausência ('', NA, '-', 'sem resposta'...) -> NaN;
    - aceita vírgula decimal brasileira ('3,0' -> 3.0) e ponto de milhar ('1.234,5' -> 1234.5);
    - valores não interpretáveis -> NaN (contabilizados);
    - com item_meta: valores fora de [scale_min, scale_max] -> NaN; valores não inteiros em
      itens Likert -> NaN (enforce_integer=True);
    - verifica IDs duplicados/ausentes.
    Retorna (df_saneado, relatório). Em dados já limpos é a identidade (n_cells_changed = 0).
    """
    out = df.copy()
    rep = {"n_decimal_comma_converted": 0, "n_numeric_text_converted": 0, "n_na_tokens": 0,
           "n_unparseable": 0, "n_out_of_range": 0, "n_non_integer": 0,
           "n_cells_changed": 0, "columns_out_of_range": {}, "duplicate_ids": [], "missing_ids": 0}
    bounds = {}
    if item_meta is not None:
        bounds = {r["item"]: (float(r["scale_min"]), float(r["scale_max"])) for _, r in item_meta.iterrows()}
    for col in out.columns:
        if col == id_col:
            continue
        ser = out[col]
        if ser.dtype == object or pd.api.types.is_string_dtype(ser):
            vals = np.empty(len(ser), dtype=np.float64)
            for i, x in enumerate(ser.tolist()):
                v, kind = _parse_br_number(x)
                vals[i] = v
                if kind == "decimal_comma":
                    rep["n_decimal_comma_converted"] += 1
                elif kind == "numeric_text":
                    rep["n_numeric_text_converted"] += 1
                elif kind == "na":
                    rep["n_na_tokens"] += 1
                elif kind == "unparseable":
                    rep["n_unparseable"] += 1
                    rep["n_cells_changed"] += 1
            out[col] = vals
        else:
            out[col] = pd.to_numeric(ser, errors="coerce")
        if col in bounds:
            lo, hi = bounds[col]
            v = out[col].to_numpy(dtype=np.float64)
            oor = np.isfinite(v) & ((v < lo) | (v > hi))
            nonint = np.isfinite(v) & ~oor & (np.abs(v - np.round(v)) > 1e-9) if enforce_integer else np.zeros(len(v), bool)
            if oor.any() or nonint.any():
                v = v.copy()
                v[oor | nonint] = np.nan
                out[col] = v
                rep["n_out_of_range"] += int(oor.sum())
                rep["n_non_integer"] += int(nonint.sum())
                rep["n_cells_changed"] += int(oor.sum() + nonint.sum())
                if oor.any():
                    rep["columns_out_of_range"][col] = int(oor.sum())
    if id_col in out.columns:
        ids = out[id_col]
        rep["missing_ids"] = int(ids.isna().sum())
        dup = ids[ids.duplicated(keep=False) & ids.notna()]
        rep["duplicate_ids"] = sorted({int(x) if float(x).is_integer() else x for x in dup.tolist()}) if len(dup) else []
    return out, rep


# ---------------------------------------------------------------------------
# 14.2 Pipeline unificado de validade incremental (A-D K=2, B K=3, G K=3)
# ---------------------------------------------------------------------------

IV_BASE_KEYS = ("r2_base", "auc_base", "brier_base", "cal_slope_base")


def _assert_base_invariance(iv_k2: Dict, iv_k3: Dict, tag: str) -> Dict:
    """Os modelos-base não usam o cluster: Brier/AUC/R²/slope-base devem ser idênticos entre K=2 e K=3."""
    diffs = {}
    for comp in IV_COMPARATORS:
        if comp not in iv_k2 or comp not in iv_k3:
            continue
        for key in IV_BASE_KEYS:
            d = abs(iv_k2[comp][key] - iv_k3[comp][key])
            diffs[f"{comp}.{key}"] = float(d)
            assert d < 1e-12, f"[{tag}] {comp}.{key} difere entre K=2 e K=3 ({d:.3e}): erro de pipeline"
    return {"max_abs_diff": float(max(diffs.values())) if diffs else 0.0, "n_checked": len(diffs)}


def _g_descriptives(data_g: Dict, y_g: np.ndarray, dims_raw: pd.DataFrame, delta: float) -> Dict:
    tl = data_g["true_labels"]
    lat0 = data_g["lat"][:, 0]
    means = {str(k): float(np.mean(y_g[tl == k])) for k in (0, 1, 2)}
    lat_means = {str(k): float(np.mean(lat0[tl == k])) for k in (0, 1, 2)}
    order_lat = sorted((0, 1, 2), key=lambda k: lat_means[str(k)])
    crit_in_lat_order = [means[str(k)] for k in order_lat]
    return {
        "delta": float(delta),
        "criterion_mean_by_true_class": means,
        "lat0_mean_by_true_class": lat_means,
        "non_monotonic_in_lat0": bool(not (crit_in_lat_order[0] <= crit_in_lat_order[1] <= crit_in_lat_order[2])),
        "kruskal_p_true_classes": float(stats.kruskal(*[y_g[tl == k] for k in (0, 1, 2)]).pvalue),
    }


def run_unified_incremental_validity(scenarios_raw: Dict, item_meta: pd.DataFrame,
                                     crit_meta: pd.DataFrame, seed: int = RANDOM_STATE) -> Dict:
    """
    Pipeline unificado (amostra observada, n=300): MESMA partição de folds e MESMA regra intrafold
    de y_bin para A-D (K=2), B (K=3) e G (K=3, delta em G_DELTA_GRID; G K=2 como contraste).
    """
    n = N_SAMPLES
    folds = make_cv_folds(n, 5, seed)
    configs = {}
    for s in ("A", "B", "C", "D"):
        configs[f"{s}_K2"] = scenarios_raw[s]["incremental_validity"]
    res_b = scenarios_raw["B"]
    y_b = res_b["dass"]["DASS_Total"].to_numpy(dtype=np.float64)
    _log("   Validade incremental unificada: B (K=3)...")
    configs["B_K3"] = incremental_validity_audit_leakfree(res_b["dims_raw"], y_b, k=3, seed=seed, folds=folds)
    inv = _assert_base_invariance(configs["B_K2"], configs["B_K3"], "B K=2 vs K=3")

    g_desc = {}
    for delta in sorted(set(G_DELTA_GRID) | {G_DELTA_MAIN}):
        data_g = generate_scenario_data("G", item_meta, crit_meta, n=n, seed=seed, g_delta=delta)
        assert data_g["df_raw"].equals(res_b["df_raw"]), "Cenário G deve ter matriz de entrada idêntica a B"
        y_g = compute_dass_dims(data_g["df_crit"], crit_meta)["DASS_Total"].to_numpy(dtype=np.float64)
        tag = f"G_K3_delta{delta:.1f}"
        _log(f"   Validade incremental unificada: G (K=3, delta={delta:.1f})...")
        configs[tag] = incremental_validity_audit_leakfree(res_b["dims_raw"], y_g, k=3, seed=seed, folds=folds)
        g_desc[f"delta{delta:.1f}"] = _g_descriptives(data_g, y_g, res_b["dims_raw"], delta)
        if delta == G_DELTA_MAIN:
            configs["G_K3"] = configs[tag]
            _log(f"   Validade incremental unificada: G (K=2, delta={delta:.1f}) [contraste]...")
            configs["G_K2"] = incremental_validity_audit_leakfree(res_b["dims_raw"], y_g, k=2, seed=seed, folds=folds)
            _assert_base_invariance(configs["G_K2"], configs["G_K3"], "G K=2 vs K=3")
            # Associação externa do K-Means K=3 em G (mesmos rótulos de B, critério diferente)
            lab3 = res_b["labels_km3"]
            g_desc["kmeans_k3_kruskal_p"] = float(stats.kruskal(*[y_g[lab3 == k] for k in range(3)]).pvalue)
            g_desc["kmeans_k3_ari_vs_gt"] = float(adjusted_rand_score_exact(data_g["true_labels"], lab3))
    configs_json = {k: _strip_private(v) for k, v in configs.items()}
    return {
        "config": {
            "n": n, "n_folds": 5, "fold_seed": seed, "y_bin_rule": "percentil 67 de y[treino] em cada fold",
            "cluster_coding": "K=2: 0/1; K=3: one-hot (2 colunas)",
            "g_delta_main": G_DELTA_MAIN, "g_delta_grid": list(G_DELTA_GRID),
            "comparators": list(IV_COMPARATORS),
            "fold_sizes": [int(len(f)) for f in folds],
        },
        "brier_base_invariance_B_K2_vs_K3": inv,
        "G_descriptives": g_desc,
        "configs": configs_json,
    }


# ---------------------------------------------------------------------------
# 14.3 Oráculo de Bayes em três níveis (B e C)
# ---------------------------------------------------------------------------

_B_DIM_GROUPS = {
    "low": ("LESS_04_Visao_Simplista", "LESS_08_Racionalidade"),
    "g1": ("DERS_01_Nao_Aceitacao", "DERS_05_Estrategias", "DERS_06_Clareza",
           "LESS_01_Invalidacao", "LESS_02_Incompreensibilidade", "LESS_03_Culpa_Vergonha"),
    "g2": ("ERQ_02_Supressao", "LESS_07_Entorpecimento", "LESS_12_Ruminacao", "LESS_06_Perda_Controle"),
}


def dgp_true_parameters(scenario: str, item_meta: pd.DataFrame, n: int = N_SAMPLES) -> Dict:
    """
    Parâmetros verdadeiros do DGP (espelham generate_scenario_data):
    lat | classe k ~ N(mu_k, Sigma_k); itens contínuos z = A lat + e, e ~ N(0, sigma^2 I)
    (A já incorpora a inversão dos itens reversos).
    """
    p_in = len(item_meta)
    if scenario in ("B", "G"):
        counts = np.array([n // 3, n // 3, n - 2 * (n // 3)], dtype=np.float64)
        priors = counts / counts.sum()
        means = np.array([[-1.35, -0.40, 0.95], [1.45, 1.25, -1.05], [0.25, -1.25, 0.15]])
        covs = np.stack([0.52 ** 2 * np.eye(3)] * 3)
        A = np.zeros((p_in, 3))
        for j, row in item_meta.iterrows():
            dim = row["dim"]
            if dim in _B_DIM_GROUPS["low"]:
                a = [0.05, 0.0, 0.0]
            elif dim in _B_DIM_GROUPS["g1"]:
                a = [0.76, 0.25, 0.0]
            elif dim in _B_DIM_GROUPS["g2"]:
                a = [0.45, -0.65, 0.0]
            elif dim == "ERQ_01_Reavaliacao":
                a = [-0.25, 0.0, -0.68]
            elif not row["maladaptive"]:
                a = [-0.55, 0.0, 0.30]
            else:
                a = [0.62, 0.0, 0.0]
            A[j] = np.array(a) * (-1.0 if row["is_reverse"] else 1.0)
        sigma = 0.45
    elif scenario == "C":
        priors = np.array([0.5, 0.5])
        means = np.array([[-0.45, 0.20], [0.45, -0.20]])
        covs = np.stack([np.array([[1.0, 0.2], [0.2, 0.8]]), np.array([[1.2, -0.3], [-0.3, 1.1]])])
        A = np.zeros((p_in, 2))
        for j, row in item_meta.iterrows():
            if row["dim"] in _B_DIM_GROUPS["low"]:
                a = [0.05, 0.0]
            elif not row["maladaptive"]:
                a = [-0.50, 0.25]
            else:
                a = [0.62, 0.20]
            A[j] = np.array(a) * (-1.0 if row["is_reverse"] else 1.0)
        sigma = 0.60
    else:
        raise ValueError(f"Oráculo definido apenas para B, G e C: {scenario}")
    return {"priors": priors, "means": means, "covs": covs, "A": A, "sigma": sigma}


def _gaussian_bayes_labels(X: np.ndarray, priors: np.ndarray, means: np.ndarray,
                           covs: np.ndarray) -> np.ndarray:
    """Regra de Bayes (MAP) para mistura gaussiana com parâmetros conhecidos."""
    K = len(priors)
    logp = np.empty((X.shape[0], K))
    for k in range(K):
        logp[:, k] = np.log(priors[k]) + stats.multivariate_normal(mean=means[k], cov=covs[k],
                                                                    allow_singular=False).logpdf(X)
    return np.argmax(logp, axis=1)


def _qda_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """QDA plug-in (médias, covariâncias e priors estimados com rótulos verdadeiros)."""
    classes = np.unique(ytr)
    p = Xtr.shape[1]
    pri = np.array([np.mean(ytr == c) for c in classes])
    mus = np.array([Xtr[ytr == c].mean(axis=0) for c in classes])
    cvs = np.array([np.cov(Xtr[ytr == c], rowvar=False) + reg * np.trace(np.cov(Xtr[ytr == c], rowvar=False)) / p * np.eye(p)
                    for c in classes])
    return classes[_gaussian_bayes_labels(Xte, pri, mus, cvs)]


def _lda_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """LDA plug-in (covariância intraclasse combinada; regra correta sob homocedasticidade, como em B)."""
    classes = np.unique(ytr)
    pri = np.array([np.mean(ytr == c) for c in classes])
    mus = np.array([Xtr[ytr == c].mean(axis=0) for c in classes])
    resid = np.vstack([Xtr[ytr == c] - mus[i] for i, c in enumerate(classes)])
    S = resid.T @ resid / (len(ytr) - len(classes))
    return classes[_gaussian_bayes_labels(Xte, pri, mus, np.stack([S] * len(classes)))]


def _accuracy_aligned(true_l: np.ndarray, pred_l: np.ndarray) -> float:
    return float(np.mean(align_labels(true_l, pred_l) == true_l))


def compute_bayes_oracle_ari(scenario: str, seed: int, item_meta: pd.DataFrame, crit_meta: pd.DataFrame,
                             n: int = N_SAMPLES, n_train: int = ORACLE_N_TRAIN,
                             n_init: int = N_INIT_UNIFIED, km_seed: Optional[int] = None,
                             gmm_seed: Optional[int] = None) -> Dict:
    """
    Teto de ARI (oráculo de Bayes) com os parâmetros verdadeiros do DGP, em três níveis:
      (i)  latente: regra de Bayes em lat com (pi_k, mu_k, Sigma_k) verdadeiros;
      (ii) itens contínuos pré-Likert: N(A mu_k, A Sigma_k A' + sigma^2 I) nos 74 itens;
      (iii) prático: QDA plug-in nas 22 dimensões Likert observadas, treinada com rótulos
           verdadeiros numa amostra INDEPENDENTE (n_train) do mesmo DGP.
    Comparadores na mesma amostra: K-Means (K verdadeiro) e GMM (tied/full/diag, K verdadeiro).
    """
    k_true = 3 if scenario in ("B", "G") else 2
    km_seed = seed + 20000 if km_seed is None else km_seed
    gmm_seed = seed + 30000 + k_true if gmm_seed is None else gmm_seed
    prm = dgp_true_parameters(scenario, item_meta, n=n)
    data = generate_scenario_data(scenario, item_meta, crit_meta, n=n, seed=seed)
    tl = data["true_labels"]
    _, dims_raw = recode_and_aggregate(data["df_raw"], item_meta)
    X_obs = dims_raw.to_numpy(dtype=np.float64)
    Z, _, _ = zscore_fit_transform(X_obs)

    lab_lat = _gaussian_bayes_labels(data["lat"], prm["priors"], prm["means"], prm["covs"])
    A, s2 = prm["A"], prm["sigma"] ** 2
    m_items = prm["means"] @ A.T
    c_items = np.stack([A @ prm["covs"][k] @ A.T + s2 * np.eye(A.shape[0]) for k in range(len(prm["priors"]))])
    lab_items = _gaussian_bayes_labels(data["z_items"], prm["priors"], m_items, c_items)

    data_tr = generate_scenario_data(scenario, item_meta, crit_meta, n=n_train, seed=seed + 7_000_003)
    _, dims_tr = recode_and_aggregate(data_tr["df_raw"], item_meta)
    X_tr = dims_tr.to_numpy(dtype=np.float64)
    y_tr = data_tr["true_labels"]
    lab_qda = _qda_fit_predict(X_tr, y_tr, X_obs)
    lab_lda = _lda_fit_predict(X_tr, y_tr, X_obs)

    lab_km, _, _ = kmeans_pp(Z, k=k_true, n_init=n_init, seed=km_seed)
    out = {
        "k_true": k_true,
        "ari_bayes_latent": adjusted_rand_score_exact(tl, lab_lat),
        "ari_bayes_items_continuous": adjusted_rand_score_exact(tl, lab_items),
        "ari_qda_plugin_likert": adjusted_rand_score_exact(tl, lab_qda),
        "ari_lda_plugin_likert": adjusted_rand_score_exact(tl, lab_lda),
        "ari_kmeans": adjusted_rand_score_exact(tl, lab_km),
        "acc_bayes_latent": _accuracy_aligned(tl, lab_lat),
        "acc_bayes_items_continuous": _accuracy_aligned(tl, lab_items),
        "acc_qda_plugin_likert": _accuracy_aligned(tl, lab_qda),
        "acc_lda_plugin_likert": _accuracy_aligned(tl, lab_lda),
        "acc_kmeans": _accuracy_aligned(tl, lab_km),
    }
    for cov_t in ("tied", "full", "diag"):
        lg, _, _, _ = fit_gmm(Z, k=k_true, cov_type=cov_t, n_init=n_init, max_iter=300, seed=gmm_seed)
        out[f"ari_gmm_{cov_t}"] = adjusted_rand_score_exact(tl, lg)
    return out


def _oracle_single_rep(args: Tuple) -> Dict:
    scen, rep_seed, n_train = args
    item_meta, crit_meta = build_item_metadata()
    return compute_bayes_oracle_ari(scen, rep_seed, item_meta, crit_meta, n=N_SAMPLES, n_train=n_train)


ORACLE_KEYS = ("ari_bayes_latent", "ari_bayes_items_continuous", "ari_qda_plugin_likert",
               "ari_lda_plugin_likert", "ari_kmeans", "ari_gmm_tied", "ari_gmm_full", "ari_gmm_diag")


def run_bayes_oracle(item_meta: pd.DataFrame, crit_meta: pd.DataFrame, scenarios_raw: Dict,
                     R: int = ORACLE_R, n_train: int = ORACLE_N_TRAIN, n_workers: int = 4) -> Dict:
    """Oráculo na amostra observada (seed 42) e nas réplicas ADEMP (mesmas sementes de B e C)."""
    out = {"config": {"R": R, "n": N_SAMPLES, "n_train_qda": n_train,
                      "levels": {"ari_bayes_latent": "(i) latente, parâmetros verdadeiros",
                                 "ari_bayes_items_continuous": "(ii) 74 itens contínuos pré-Likert",
                                 "ari_qda_plugin_likert": "(iii) QDA plug-in nas 22 dimensões Likert (teto prático, heterocedástico)",
                                 "ari_lda_plugin_likert": "(iii-b) LDA plug-in nas 22 dimensões Likert (teto prático, homocedástico)"},
                      "seeds": "ADEMP: RANDOM_STATE + 1000*(idx+1) + r (B: idx=1; C: idx=2)"},
           "observed": {}, "replicates": {}}
    for scen, s_idx in (("B", 1), ("C", 2)):
        obs = compute_bayes_oracle_ari(scen, RANDOM_STATE, item_meta, crit_meta, n=N_SAMPLES, n_train=n_train,
                                       km_seed=RANDOM_STATE, gmm_seed=RANDOM_STATE)
        # Consistência com o Estágio 2 (mesma semente e mesmos rótulos K-Means da amostra observada)
        km_ref = scenarios_raw[scen]["gt_ari_k3" if scen == "B" else "gt_ari_k2"]
        assert abs(obs["ari_kmeans"] - km_ref) < 1e-12, "ARI K-Means do oráculo difere do Estágio 2"
        ordered = obs["ari_bayes_latent"] + 0.05 >= obs["ari_qda_plugin_likert"]
        obs["ceiling_order_latent_ge_practical"] = bool(ordered)
        out["observed"][scen] = obs
        tasks = [(scen, RANDOM_STATE + 1000 * (s_idx + 1) + r, n_train) for r in range(R)]
        reps = _parallel_map(_oracle_single_rep, tasks, n_workers, f"Oráculo de Bayes Cenário {scen}")
        agg = {k: _summ([r[k] for r in reps], seed=RANDOM_STATE + 5) for k in ORACLE_KEYS}
        agg["gap_qda_minus_kmeans"] = _summ([r["ari_qda_plugin_likert"] - r["ari_kmeans"] for r in reps])
        agg["gap_lda_minus_kmeans"] = _summ([r["ari_lda_plugin_likert"] - r["ari_kmeans"] for r in reps])
        agg["gap_latent_minus_kmeans"] = _summ([r["ari_bayes_latent"] - r["ari_kmeans"] for r in reps])
        out["replicates"][scen] = agg
    return out


# ---------------------------------------------------------------------------
# 14.4 Multi-réplica do Estágio 4 (validade incremental) e do Estágio 5 (m(x))
# ---------------------------------------------------------------------------

S4_CONFIGS = ("A_K2", "B_K2", "C_K2", "D_K2", "B_K3", "G_K3", "G_K3_delta0.0", "G_K3_delta1.0")
S4_METRICS = ("delta_r2", "delta_auc", "delta_brier", "cal_slope_base", "cal_slope_plus",
              "brier_base", "auc_base", "r2_base")


def _stage4_single_rep(args: Tuple) -> Dict:
    """Uma réplica do pipeline unificado (mesma semente em A-D e G: A/D e B/G pareados como na amostra observada)."""
    rep_seed, include_hgb = args
    item_meta, crit_meta = build_item_metadata()
    n = N_SAMPLES
    folds = make_cv_folds(n, 5, rep_seed)
    dims = {}
    ys = {}
    for s in ("A", "B", "C", "D"):
        d = generate_scenario_data(s, item_meta, crit_meta, n=n, seed=rep_seed)
        _, dims[s] = recode_and_aggregate(d["df_raw"], item_meta)
        ys[s] = compute_dass_dims(d["df_crit"], crit_meta)["DASS_Total"].to_numpy(dtype=np.float64)
    for delta, tag in ((G_DELTA_MAIN, "G"), (0.0, "G0"), (1.0, "G1")):
        d = generate_scenario_data("G", item_meta, crit_meta, n=n, seed=rep_seed, g_delta=delta)
        ys[tag] = compute_dass_dims(d["df_crit"], crit_meta)["DASS_Total"].to_numpy(dtype=np.float64)
    plan = {"A_K2": ("A", "A", 2), "B_K2": ("B", "B", 2), "C_K2": ("C", "C", 2), "D_K2": ("D", "D", 2),
            "B_K3": ("B", "B", 3), "G_K3": ("B", "G", 3), "G_K3_delta0.0": ("B", "G0", 3),
            "G_K3_delta1.0": ("B", "G1", 3)}
    out = {}
    full = {}
    for cfg, (sx, sy, k) in plan.items():
        iv = incremental_validity_audit_leakfree(dims[sx], ys[sy], k=k, seed=rep_seed, folds=folds,
                                                 n_boot_ci=0, include_hgb=include_hgb)
        full[cfg] = iv
        out[cfg] = {comp: {m: iv[comp][m] for m in S4_METRICS} for comp in IV_COMPARATORS if comp in iv}
        out[cfg]["ridge_alpha_median_plus"] = float(np.median(iv["nested_cv_selection"]["ridge_alpha_selected_plus"]))
        out[cfg]["logit_l2_median_plus"] = float(np.median(iv["nested_cv_selection"]["logit_l2_selected_plus"]))
    _assert_base_invariance(full["B_K2"], full["B_K3"], f"réplica {rep_seed} B")
    return out


def run_stage4_multireplica(R: int = MULTI_R_STAGE4, n_workers: int = 4, include_hgb: bool = True,
                            seed_base: int = 200000) -> Dict:
    tasks = [(seed_base + r, include_hgb) for r in range(R)]
    reps = _parallel_map(_stage4_single_rep, tasks, n_workers, "Estágio 4 multi-réplica")
    agg = {}
    for cfg in S4_CONFIGS:
        agg[cfg] = {}
        for comp in IV_COMPARATORS:
            if comp not in reps[0][cfg]:
                continue
            agg[cfg][comp] = {m: _summ([r[cfg][comp][m] for r in reps]) for m in S4_METRICS}
            agg[cfg][comp]["prop_delta_auc_gt0"] = _prop([r[cfg][comp]["delta_auc"] for r in reps], lambda v: v > 0)
            agg[cfg][comp]["prop_delta_r2_gt0"] = _prop([r[cfg][comp]["delta_r2"] for r in reps], lambda v: v > 0)
            agg[cfg][comp]["prop_delta_brier_lt0"] = _prop([r[cfg][comp]["delta_brier"] for r in reps], lambda v: v < 0)
        agg[cfg]["ridge_alpha_median_plus"] = _summ([r[cfg]["ridge_alpha_median_plus"] for r in reps])
        agg[cfg]["logit_l2_median_plus"] = _summ([r[cfg]["logit_l2_median_plus"] for r in reps])
    return {"config": {"R": R, "n": N_SAMPLES, "seed_base": seed_base, "configs": list(S4_CONFIGS),
                       "comparators": list(IV_COMPARATORS), "bootstrap_ci_per_rep": False,
                       "base_invariance_asserted_each_rep": True,
                       "pairing": "mesma semente em A-D e G por réplica (A/D e B/G pareados)"},
            "configs": agg}


S5_METHODS = ("linear_ridge", "rf_path_dependent", "rf_interventional")
S5_ALIGN = ("rho_magnitude", "r_signed", "sign_agreement", "mae")


def _stage5_single_rep(args: Tuple) -> Dict:
    scen, rep_seed = args
    item_meta, crit_meta = build_item_metadata()
    d = generate_scenario_data(scen, item_meta, crit_meta, n=N_SAMPLES, seed=rep_seed)
    df_rec, dims_raw = recode_and_aggregate(d["df_raw"], item_meta)
    Z, mu_z, sd_z = zscore_fit_transform(dims_raw.to_numpy(dtype=np.float64))
    _, centers, _ = kmeans_pp(Z, k=2, n_init=N_INIT_UNIFIED, seed=rep_seed + 20000)
    surr = run_surrogate_and_geometry_audit({"Z": Z, "centers_km2": centers, "df_rec": df_rec, "sd_z": sd_z},
                                            item_meta)
    out = {"exact_err_dim": surr["exact_margin_max_err_dim"], "exact_err_item": surr["exact_margin_max_err_item"]}
    for lvl in ("dims_22", "items_74"):
        for meth in S5_METHODS:
            blk = surr[lvl][meth]
            key = f"{lvl}.{meth}"
            out[f"{key}.r2_cv5_fidelity"] = blk["r2_cv5_fidelity"]
            out[f"{key}.additivity_max_err"] = blk["additivity"]["max_err"]
            for a in S5_ALIGN:
                out[f"{key}.full_ref.{a}"] = blk["alignment_full_ref"][a]
            if meth == "rf_interventional":
                for a in S5_ALIGN:
                    out[f"{key}.bg60_ref.{a}"] = blk["alignment_bg60_ref"][a]
    return out


def run_stage5_multireplica(R: int = MULTI_R_STAGE5, n_workers: int = 4, seed_base: int = 300000) -> Dict:
    res = {"config": {"R": R, "n": N_SAMPLES, "seed_base": seed_base,
                      "rf": {"n_estimators": 80, "max_depth": 5, "min_samples_leaf": 5}, "n_bg": 60},
           "scenarios": {}}
    for s_idx, scen in enumerate(("A", "B", "C", "D")):
        tasks = [(scen, seed_base + 1000 * s_idx + r) for r in range(R)]
        reps = _parallel_map(_stage5_single_rep, tasks, n_workers, f"Estágio 5 multi-réplica Cenário {scen}")
        keys = [k for k in reps[0].keys()]
        agg = {k: _summ([r[k] for r in reps]) for k in keys if not k.endswith("max_err") and not k.startswith("exact_err")}
        agg["max_additivity_err_all_reps"] = float(max(max(r[k] for k in keys if k.endswith("additivity_max_err")) for r in reps))
        agg["max_exact_margin_err_all_reps"] = float(max(max(r["exact_err_dim"], r["exact_err_item"]) for r in reps))
        assert agg["max_additivity_err_all_reps"] < 1e-9
        assert agg["max_exact_margin_err_all_reps"] < 1e-12
        res["scenarios"][scen] = agg
    return res


def summarize_copula_calibration(ademp: Dict, sens_np: Dict) -> Dict:
    """Tabela de calibração (Erro Tipo I) da cópula em D: Spearman vs. Ruscio & Kaczetow (mesmas réplicas)."""
    srcs = {"n300": (ademp["scenarios"]["D"], ademp["config"]),
            "n600": (sens_np["conditions"]["n600_p22"]["D"], sens_np["config"]),
            "n1000": (sens_np["conditions"]["n1000_p22"]["D"], sens_np.get("config_n1000", {}))}
    out = {"scenario": "D", "nominal_alpha": 0.05, "rows": {}}
    for nm, (blk, cfg) in srcs.items():
        out["rows"][nm] = {
            "R": blk["R"],
            "B_ext": cfg.get("B_ext"),
            "type1_spearman_copula": blk["reject_rate_copula"],
            "mcse_spearman_copula": blk["mcse_copula"],
            "type1_rk_copula": blk.get("reject_rate_copula_rk"),
            "mcse_rk_copula": blk.get("mcse_copula_rk"),
            "type1_gaussian": blk["reject_rate_gauss"],
            "rk_rmsr_final_median": blk.get("rk_rmsr_final_median"),
            "rk_rmsr_spearman_approx_median": blk.get("rk_rmsr_spearman_approx_median"),
        }
    return out


# ---------------------------------------------------------------------------
# 14.5 Suíte de testes (--run-tests)
# ---------------------------------------------------------------------------

V4_REGRESSION = {  # valores oficiais de audit_results_v4.json (caminho l2 fixo preservado)
    ("B", "linear", "brier_base"): 0.12833429925475262,
    ("B", "model_22d_fixed_l2", "brier_base"): 0.1361223105629779,
    ("B", "model_22d_fixed_l2", "cal_slope_base"): 0.8026526714867502,
    ("D", "linear", "brier_base"): 0.16839609608673,
    ("D", "model_22d_fixed_l2", "brier_base"): 0.1767352795498539,
    ("D", "model_22d_fixed_l2", "cal_slope_base"): 0.7237362582411063,
}


def run_unit_tests(verbose: bool = True) -> Tuple[int, List[Dict]]:
    """Executa a suíte de testes. Retorna (n_falhas, registros)."""
    item_meta, crit_meta = build_item_metadata()
    records: List[Dict] = []
    cache: Dict = {}

    def get_b():
        if "B" not in cache:
            d = generate_scenario_data("B", item_meta, crit_meta, n=N_SAMPLES, seed=RANDOM_STATE)
            df_rec, dims = recode_and_aggregate(d["df_raw"], item_meta)
            dass = compute_dass_dims(d["df_crit"], crit_meta)
            Z, mu, sd = zscore_fit_transform(dims.to_numpy(dtype=np.float64))
            lab, cen, _ = kmeans_pp(Z, k=2, n_init=N_INIT_UNIFIED, seed=RANDOM_STATE)
            cache["B"] = dict(data=d, df_rec=df_rec, dims=dims, dass=dass, Z=Z, sd=sd, lab=lab, cen=cen)
        return cache["B"]

    def t_mx_additivity():
        b = get_b()
        bg = np.sort(np.random.default_rng(1).choice(N_SAMPLES, 60, replace=False))
        e1 = exact_kmeans_margin_decomposition(b["Z"], b["cen"], b["df_rec"], item_meta, b["sd"])
        e2 = exact_kmeans_margin_decomposition(b["Z"], b["cen"], b["df_rec"], item_meta, b["sd"], ref_idx=bg)
        err = max(e1["max_err_dim"], e1["max_err_item"], e2["max_err_dim"], e2["max_err_item"])
        assert err < 1e-12, err
        return f"max_err = {err:.2e} (< 1e-12; 22 dims e 74 itens; ref. completa e 60 obs.)"

    def t_treeshap():
        b = get_b()
        e1 = exact_kmeans_margin_decomposition(b["Z"], b["cen"], b["df_rec"], item_meta, b["sd"])
        rf = ExactRandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=5, seed=RANDOM_STATE)
        rf.fit(b["Z"], e1["m_x"])
        _, _, a_pd = compute_treeshap(rf, b["Z"], mode="tree_path_dependent")
        _, _, a_iv = compute_treeshap(rf, b["Z"], X_bg=b["Z"][:60], mode="interventional")
        err = max(a_pd["max_err"], a_iv["max_err"])
        assert err < 1e-9, err
        return f"path-dependent {a_pd['max_err']:.2e}; interventional {a_iv['max_err']:.2e} (< 1e-9)"

    def t_mice():
        b = get_b()
        df_miss = b["df_rec"].copy()
        rng = np.random.default_rng(3)
        erq_cols = item_meta.loc[item_meta["block"] == "ERQ", "item"].tolist()
        miss = rng.random(N_SAMPLES) < 0.15
        df_miss.loc[miss, erq_cols] = np.nan
        bounds = [(float(r["scale_min"]), float(r["scale_max"])) for _, r in item_meta.iterrows()]
        imps, oor = mice_pmm_impute(df_miss.to_numpy(dtype=np.float64), bounds, m=2, n_iter=3, donors=5, seed=5)
        lo = np.array([x[0] for x in bounds]); hi = np.array([x[1] for x in bounds])
        for M in imps:
            assert not np.isnan(M).any()
            assert np.all((M >= lo) & (M <= hi)), "valor fora da escala"
            assert np.all(np.abs(M - np.round(M)) < 1e-12), "valor não inteiro"
        assert oor == 0.0, oor
        return f"{int(miss.sum())} casos com ERQ ausente; fora da escala = {100 * oor:.1f}%; m=2 imputações inteiras"

    def t_sanitize():
        meta = item_meta[item_meta["item"].isin(["LESS_1", "LESS_2", "ERQ_1"])]
        df = pd.DataFrame({
            "id_registro": [1, 2, 3, 3, 5, 6],
            "LESS_1": ["3,0", " 4 ", "", "NA", "abc", "7"],
            "LESS_2": ["2,5", "1.234,5", "6", "1", "sem resposta", " 5 "],
            "ERQ_1": [1.0, 7.0, 0.0, 3.0, np.nan, 4.0],
            "escore_total": ["1.234,5", "12,25", "3", "", "x", "1,5"],
        })
        out, rep = sanitize_psychometric_dataframe(df, meta)
        exp_less1 = [3.0, 4.0, np.nan, np.nan, np.nan, np.nan]
        exp_less2 = [np.nan, np.nan, 6.0, 1.0, np.nan, 5.0]
        exp_erq1 = [1.0, 7.0, np.nan, 3.0, np.nan, 4.0]
        exp_tot = [1234.5, 12.25, 3.0, np.nan, np.nan, 1.5]
        for col, exp in (("LESS_1", exp_less1), ("LESS_2", exp_less2), ("ERQ_1", exp_erq1), ("escore_total", exp_tot)):
            np.testing.assert_allclose(out[col].to_numpy(dtype=np.float64), np.array(exp), equal_nan=True)
        assert rep["n_out_of_range"] == 3, rep  # LESS_1='7', LESS_2=1234.5, ERQ_1=0
        assert rep["n_non_integer"] == 1, rep   # LESS_2='2,5'
        assert rep["n_unparseable"] == 2, rep   # 'abc', 'x'
        assert rep["duplicate_ids"] == [3], rep
        assert rep["n_decimal_comma_converted"] == 6, rep
        b = get_b()
        df_raw = b["data"]["df_raw"]
        same, rep2 = sanitize_psychometric_dataframe(df_raw, item_meta)
        assert same.equals(df_raw) and rep2["n_cells_changed"] == 0
        return ("'3,0'->3; '1.234,5'->1234,5; '12,25'->12,25; fora da escala=3; não inteiro=1; "
                "não interpretável=2; ID duplicado=[3]; identidade em dados limpos")

    def t_edge_unique():
        b = get_b()
        n = N_SAMPLES
        # Caso adversarial: o mesmo índice é ótimo para fronteira, discordância e instabilidade
        lab = b["lab"].copy()
        j = int(np.where(lab == 1)[0][0])
        dass_tot = b["dass"]["DASS_Total"].to_numpy().copy()
        dass_tot[j] = -1.0
        m_x = np.linspace(1.0, 2.0, n); m_x[j] = 0.0
        flip = np.zeros(n); flip[j] = 1.0
        res = {"Z": b["Z"], "labels_km2": lab, "dass": pd.DataFrame({"DASS_Total": dass_tot}),
               "df_raw": b["data"]["df_raw"], "oob_flip_rate": flip}
        cases = extract_edge_cases(res, {"_arrays": {"m_x": m_x}})
        ids = [c["id_registro"] for c in cases]
        assert len(set(ids)) == 4, ids
        border = [c for c in cases if c["profile"].startswith("Caso de Fronteira")][0]
        assert border["id_registro"] == int(b["data"]["df_raw"]["id_registro"].iloc[j]), "fronteira não escolhida primeiro"
        return f"IDs únicos {ids} (fronteira escolhida primeiro no caso adversarial)"

    def t_skew_d():
        out = {}
        for s in ("A", "D"):
            d = generate_scenario_data(s, item_meta, crit_meta, n=N_SAMPLES, seed=RANDOM_STATE)
            df_rec, _ = recode_and_aggregate(d["df_raw"], item_meta)
            mal = item_meta[item_meta["maladaptive"]]
            sk = float(np.mean([stats.skew(df_rec[c].to_numpy()) for c in mal["item"]]))
            floor = float(np.mean([np.mean(df_rec[r["item"]] == r["scale_min"]) for _, r in mal.iterrows()]))
            ceil = float(np.mean([np.mean(df_rec[r["item"]] == r["scale_max"]) for _, r in mal.iterrows()]))
            out[s] = (sk, floor, ceil)
        assert out["D"][0] > 0.5 and out["D"][1] > 3.0 * out["D"][2], out["D"]
        assert abs(out["A"][0]) < 0.25, out["A"]
        return (f"D: assimetria média = {out['D'][0]:+.3f}, piso = {out['D'][1]:.3f}, teto = {out['D'][2]:.3f}; "
                f"A: assimetria = {out['A'][0]:+.3f}")

    def t_g_isolation():
        b = get_b()
        y_b = b["dass"]["DASS_Total"].to_numpy()
        g = generate_scenario_data("G", item_meta, crit_meta, n=N_SAMPLES, seed=RANDOM_STATE, g_delta=G_DELTA_MAIN)
        assert g["df_raw"].equals(b["data"]["df_raw"]), "entrada de G difere de B"
        assert np.array_equal(g["true_labels"], b["data"]["true_labels"])
        y_g = compute_dass_dims(g["df_crit"], crit_meta)["DASS_Total"].to_numpy()
        desc = _g_descriptives(g, y_g, None, G_DELTA_MAIN)
        assert desc["non_monotonic_in_lat0"], desc
        assert not np.array_equal(y_g, y_b)
        return f"entrada idêntica a B; médias do critério por classe = {desc['criterion_mean_by_true_class']}"

    def t_base_invariance():
        b = get_b()
        y = b["dass"]["DASS_Total"].to_numpy(dtype=np.float64)
        folds = make_cv_folds(N_SAMPLES, 5, RANDOM_STATE)
        iv2 = incremental_validity_audit_leakfree(b["dims"], y, k=2, folds=folds, n_boot_ci=0)
        iv3 = incremental_validity_audit_leakfree(b["dims"], y, k=3, folds=folds, n_boot_ci=0)
        inv = _assert_base_invariance(iv2, iv3, "teste")
        cache["iv2_B"] = iv2
        return f"{inv['n_checked']} métricas-base idênticas entre K=2 e K=3 (máx. |dif| = {inv['max_abs_diff']:.1e})"

    def t_v4_regression():
        msgs = []
        for scen in ("B", "D"):
            if scen == "B" and "iv2_B" in cache:
                iv = cache["iv2_B"]
            else:
                d = generate_scenario_data(scen, item_meta, crit_meta, n=N_SAMPLES, seed=RANDOM_STATE)
                _, dims = recode_and_aggregate(d["df_raw"], item_meta)
                y = compute_dass_dims(d["df_crit"], crit_meta)["DASS_Total"].to_numpy(dtype=np.float64)
                iv = incremental_validity_audit_leakfree(dims, y, k=2, folds=make_cv_folds(N_SAMPLES, 5, RANDOM_STATE),
                                                         n_boot_ci=0, include_hgb=False)
            for (s, comp, key), ref in V4_REGRESSION.items():
                if s != scen:
                    continue
                v = iv[comp][key]
                assert abs(v - ref) < 1e-6, (s, comp, key, v, ref)
                msgs.append(f"{s}.{comp}.{key}={v:.4f}")
        return "reproduz a referência: " + "; ".join(msgs)

    def t_omega():
        rng = np.random.default_rng(11)
        lam = np.array([0.8, 0.7, 0.7, 0.6, 0.6, 0.5])
        f = rng.standard_normal(40000)
        X = f[:, None] * lam[None, :] + rng.standard_normal((40000, 6)) * np.sqrt(1 - lam ** 2)[None, :]
        om = omega_total_paf(pd.DataFrame(X), n_factors=1)
        theo = lam.sum() ** 2 / (lam.sum() ** 2 + np.sum(1 - lam ** 2))
        ev, evec = np.linalg.eigh(np.corrcoef(X, rowvar=False))
        l_pca = evec[:, -1] * np.sqrt(ev[-1]); l_pca *= np.sign(l_pca.sum())
        om_pca = l_pca.sum() ** 2 / (l_pca.sum() ** 2 + np.sum(1 - l_pca ** 2))
        assert om["converged"] and abs(om["omega_t"] - theo) < 0.01, (om, theo)
        assert om_pca > om["omega_t"] + 0.01, "PCA deveria inflar ômega"
        return f"omega_t(PAF) = {om['omega_t']:.4f} vs teórico {theo:.4f}; PCA (inflado) = {om_pca:.4f}"

    def t_rk():
        d = generate_scenario_data("D", item_meta, crit_meta, n=1000, seed=98000)
        _, dims = recode_and_aggregate(d["df_raw"], item_meta)
        rk = ruscio_kaczetow_intermediate_corr(dims.to_numpy(dtype=np.float64), n_pop=10000, seed=7)
        assert rk["rmsr_final"] <= rk["rmsr_target_as_input"] + 1e-12
        assert rk["rmsr_final"] < rk["rmsr_spearman_approx"], rk
        return (f"RMSR da correlação reproduzida: Spearman 2sin(pi*rho/6) = {rk['rmsr_spearman_approx']:.4f}; "
                f"R&K (2008) = {rk['rmsr_final']:.4f} em {rk['n_iter']} iterações")

    def t_oracle():
        b = get_b()
        prm = dgp_true_parameters("B", item_meta)
        lat = b["data"]["lat"]
        resid = b["data"]["z_items"] - lat @ prm["A"].T
        sd_ratio = float(np.std(resid) / prm["sigma"])
        max_corr = float(np.max(np.abs(np.corrcoef(np.column_stack([resid, lat]), rowvar=False)[:-3, -3:])))
        assert abs(sd_ratio - 1.0) < 0.05 and max_corr < 0.25, (sd_ratio, max_corr)
        prm_c = dgp_true_parameters("C", item_meta)
        dc = generate_scenario_data("C", item_meta, crit_meta, n=N_SAMPLES, seed=RANDOM_STATE)
        resid_c = dc["z_items"] - dc["lat"] @ prm_c["A"].T
        assert abs(np.std(resid_c) / prm_c["sigma"] - 1.0) < 0.05
        o = compute_bayes_oracle_ari("B", RANDOM_STATE, item_meta, crit_meta, n_train=1500,
                                     km_seed=RANDOM_STATE, gmm_seed=RANDOM_STATE)
        assert o["ari_bayes_latent"] >= o["ari_kmeans"] - 0.05
        return (f"A·lat reproduz o DGP (sd resid/sigma = {sd_ratio:.3f}); B: ARI latente = {o['ari_bayes_latent']:.3f}, "
                f"itens contínuos = {o['ari_bayes_items_continuous']:.3f}, QDA = {o['ari_qda_plugin_likert']:.3f}, "
                f"LDA = {o['ari_lda_plugin_likert']:.3f}, "
                f"K-Means = {o['ari_kmeans']:.3f}")

    tests = [
        ("T01 aditividade exata de m(x)", t_mx_additivity),
        ("T02 aditividade TreeSHAP < 1e-9", t_treeshap),
        ("T03 MICE-PMM 0% fora da escala", t_mice),
        ("T04 sanitize_psychometric_dataframe (vírgula decimal pt-BR)", t_sanitize),
        ("T05 unicidade dos 4 IDs de casos-limite", t_edge_unique),
        ("T06 direção da assimetria em D (efeito piso)", t_skew_d),
        ("T07 Cenário G: entrada idêntica a B e critério não monotônico", t_g_isolation),
        ("T08 invariância do Brier-base entre K=2 e K=3", t_base_invariance),
        ("T09 regressão: caminho l2 fixo reproduz os valores de referência da versão anterior", t_v4_regression),
        ("T10 ômega total via PAF iterada (não PCA)", t_omega),
        ("T11 Ruscio & Kaczetow reduz o RMSR da correlação reproduzida", t_rk),
        ("T12 parâmetros do DGP e oráculo de Bayes", t_oracle),
    ]
    n_fail = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            detail = fn()
            status = "PASS"
        except Exception as e:  # registra e continua: o código de saída reflete as falhas
            detail = f"{type(e).__name__}: {e}"
            status = "FAIL"
            n_fail += 1
        dt = time.time() - t0
        records.append({"test": name, "status": status, "seconds": round(dt, 2), "detail": detail})
        if verbose:
            print(f"[{status}] {name} ({dt:.1f} s) — {detail}", flush=True)
    if verbose:
        print(f"[auditoria] Testes: {len(tests) - n_fail}/{len(tests)} aprovados.", flush=True)
    return n_fail, records


def main():
    global B_MC, N_BOOT
    parser = argparse.ArgumentParser(description="Auditoria da Clusterização em Dados Psicométricos (v1.0.1)")
    parser.add_argument("--out-dir", type=str, default=".", help="Diretório de saída (JSON, figuras, SCHEMA.md, requirements.txt)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Número de processos paralelos")
    parser.add_argument("--smoke-test", action="store_true", help="Validação rápida de todos os módulos (réplicas mínimas)")
    parser.add_argument("--run-tests", action="store_true", help="Executa apenas a suíte de testes (T01–T12) e encerra")
    parser.add_argument("--stage5-r", type=int, default=MULTI_R_STAGE5,
                        help="Réplicas do Estágio 5 multi-réplica (padrão 100; use 50 se o TreeSHAP for custoso)")
    parser.add_argument("--skip-tests", action="store_true", help="Não executa a suíte de testes antes da auditoria")
    args = parser.parse_args()

    if args.run_tests:
        _log("Executando a suíte de testes (--run-tests)...")
        n_fail, _ = run_unit_tests(verbose=True)
        sys.exit(1 if n_fail else 0)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke_test)

    b_mc_run = 20 if smoke else B_MC
    n_boot_run = 10 if smoke else N_BOOT
    ademp_r, ademp_b = (2, 10) if smoke else (ADEMP_R, ADEMP_B_EXT)
    sens_r, sens_b = (2, 10) if smoke else (SENS_R, SENS_B_EXT)
    lpa_r, lpa_b = (2, 5) if smoke else (LPA_R, LPA_B_BLRT)
    ef_r, ef_b = (2, 10) if smoke else (EF_R, EF_B_EXT)
    n1000_r, n1000_b = (2, 10) if smoke else (N1000_R, N1000_B_EXT)
    s4_r = 2 if smoke else MULTI_R_STAGE4
    s5_r = 2 if smoke else int(args.stage5_r)
    oracle_r, oracle_ntr = (2, 600) if smoke else (ORACLE_R, ORACLE_N_TRAIN)
    B_MC, N_BOOT = b_mc_run, n_boot_run

    item_meta, crit_meta = build_item_metadata()
    backend_info = {
        "gmm_backend": "sklearn.mixture.GaussianMixture" if HAS_SKLEARN else "numpy_exact_em",
        "rf_backend": "sklearn.ensemble.RandomForestRegressor" if HAS_SKLEARN else "numpy_exact_cart_rf",
        "ridge_backend": "sklearn.linear_model.Ridge" if HAS_SKLEARN else "numpy_exact_ridge",
        "treeshap_backend": "shap.TreeExplainer" if (HAS_SHAP and HAS_SKLEARN) else "numpy_exact_lundberg2020_alg2_alg3",
        "nested_cv_backend": "sklearn RidgeCV + LogisticRegressionCV" if HAS_SKLEARN else "numpy_inner_cv",
        "nonlinear_backend": "sklearn HistGradientBoosting" if HAS_SKLEARN else "numpy_exact_cart_rf",
    }
    timing: Dict[str, float] = {}

    def tic():
        return time.time()

    def toc(name, t0):
        timing[name] = round(time.time() - t0, 1)
        _log(f"Bloco '{name}' concluído em {timing[name]:.0f} s")

    _log(f"Iniciando auditoria v1.0.1 (random_state={RANDOM_STATE}, workers={args.workers}, smoke_test={smoke})")
    _log(f"Backends ativos: {backend_info}")

    test_records = []
    if not args.skip_tests:
        t0 = tic()
        _log("[0/12] Suíte de testes (T01–T12)...")
        n_fail, test_records = run_unit_tests(verbose=True)
        if n_fail:
            _log(f"ABORTADO: {n_fail} teste(s) falharam.")
            sys.exit(1)
        toc("unit_tests", t0)

    scenarios_raw, scenarios_json, surrogates_raw, surrogates_json = {}, {}, {}, {}
    t0 = tic()
    for scen in ("A", "B", "C", "D"):
        ts = tic()
        _log(f"[1/12] Estágios 1–5 no banco observado: Cenário {scen}...")
        res = run_scenario_audit(scen, item_meta, crit_meta)
        scenarios_raw[scen] = res
        scenarios_json[scen] = {
            k: v for k, v in res.items()
            if k not in ("df_raw", "df_rec", "df_crit", "dims_raw", "dass", "Z", "mu_z", "sd_z", "lat", "z_items",
                         "true_labels", "labels_km2", "centers_km2", "labels_km3", "centers_km3", "oob_flip_rate")
        }
        surr = run_surrogate_and_geometry_audit(res, item_meta)
        surrogates_raw[scen] = surr
        surrogates_json[scen] = {k: v for k, v in surr.items() if k != "_arrays"}
        _log(f"   Cenário {scen} concluído ({time.time() - ts:.0f} s)")
    toc("observed_scenarios_A_D", t0)

    t0 = tic()
    _log("[2/12] Validade incremental unificada (A–D K=2, B K=3, G K=3; mesmos folds e y_bin)...")
    iv_unified = run_unified_incremental_validity(scenarios_raw, item_meta, crit_meta)
    toc("incremental_validity_unified", t0)

    t0 = tic()
    _log("[3/12] Perturbações controladas (MAR + MICE-PMM; erro de recodificação) e casos-limite únicos...")
    perturb = run_perturbations(scenarios_raw["A"], scenarios_raw["B"], item_meta)
    edge_cases_b = extract_edge_cases(scenarios_raw["B"], surrogates_raw["B"])
    toc("perturbations_edge_cases", t0)

    t0 = tic()
    _log("[4/12] Perda decisória assimétrica (B e D; 2:1, 3:1, 5:1; CV aninhada vs. l2 fixo)...")
    asym_loss = run_asymmetric_loss_audit(scenarios_raw, seed=RANDOM_STATE)
    toc("asymmetric_loss", t0)

    t0 = tic()
    _log("[5/12] Benchmark Top-5 itens (B e C) + Figura S1...")
    top5_bench = run_top5_item_benchmark(surrogates_raw, item_meta, out_dir)
    toc("top5_benchmark", t0)

    t0 = tic()
    _log(f"[6/12] ADEMP n=300 (R={ademp_r}, B_ext={ademp_b}; nulo R&K em D)...")
    ademp = run_ademp_experiment(R=ademp_r, B_ext=ademp_b, n_init=N_INIT_UNIFIED, n_workers=args.workers)
    toc("ademp", t0)

    t0 = tic()
    _log(f"[7/12] LPA com BLRT (R={lpa_r}, B_BLRT={lpa_b})...")
    lpa_blrt = run_lpa_blrt_lmr_experiment(R=lpa_r, B_blrt=lpa_b, n_init=N_INIT_UNIFIED, n_workers=args.workers)
    toc("lpa_blrt_lmr", t0)

    t0 = tic()
    _log(f"[8/12] Sensibilidade n/p (R={sens_r}) e n=1000, p=22 com A–D (R={n1000_r}); R&K em D...")
    sens_np = run_sensitivity_np(R=sens_r, B_ext=sens_b, n_init=N_INIT_UNIFIED, n_workers=args.workers)
    sens_n1000 = run_n1000_sensitivity(R=n1000_r, B_ext=n1000_b, n_init=N_INIT_UNIFIED, n_workers=args.workers)
    sens_np["conditions"]["n1000_p22"] = sens_n1000["scenarios"]
    sens_np["config_n1000"] = sens_n1000["config"]
    copula_cal = summarize_copula_calibration(ademp, sens_np)
    toc("sensitivity_np_n1000", t0)

    t0 = tic()
    _log(f"[9/12] Cenários E, F_A e F_B (R={ef_r})...")
    gen_ef = run_generalization_ef_experiment(R=ef_r, B_ext=ef_b, n_init=N_INIT_UNIFIED, n_workers=args.workers)
    toc("generalization_ef", t0)

    t0 = tic()
    _log(f"[10/12] Oráculo de Bayes em 3 níveis (B e C; observado + R={oracle_r})...")
    oracle = run_bayes_oracle(item_meta, crit_meta, scenarios_raw, R=oracle_r, n_train=oracle_ntr,
                              n_workers=args.workers)
    toc("bayes_oracle", t0)

    t0 = tic()
    _log(f"[11/12] Estágio 4 multi-réplica (R={s4_r}; 8 configurações x 5 comparadores)...")
    stage4 = run_stage4_multireplica(R=s4_r, n_workers=args.workers)
    toc("stage4_multireplica", t0)

    t0 = tic()
    _log(f"[12/12] Estágio 5 multi-réplica (R={s5_r}; A–D; 22 dims e 74 itens; TreeSHAP)...")
    stage5 = run_stage5_multireplica(R=s5_r, n_workers=args.workers)
    toc("stage5_multireplica", t0)

    summary = {
        "metadata": {
            "version": "1.0.1",
            "smoke_test": smoke,
            "random_state": RANDOM_STATE,
            "python_version": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "workers": int(args.workers),
            "backends": backend_info,
            "parameters": {
                "n_samples": N_SAMPLES, "B_mc": b_mc_run, "n_boot": n_boot_run, "n_init_unified": N_INIT_UNIFIED,
                "ademp_R": ademp_r, "ademp_B_ext": ademp_b, "lpa_R": lpa_r, "lpa_B_blrt": lpa_b,
                "sens_R": sens_r, "sens_B_ext": sens_b, "n1000_R": n1000_r, "n1000_B_ext": n1000_b,
                "ef_R": ef_r, "ef_B_ext": ef_b, "stage4_R": s4_r, "stage5_R": s5_r,
                "stage5_R_justification": ("R=100 (padrão); custo do TreeSHAP medido no smoke-test permite R=100"
                                           if s5_r >= 100 else f"R={s5_r} definido via --stage5-r"),
                "oracle_R": oracle_r, "oracle_n_train": oracle_ntr,
                "g_delta_main": G_DELTA_MAIN, "g_delta_grid": list(G_DELTA_GRID),
                "ridge_alpha_grid": [float(a) for a in RIDGE_ALPHA_GRID],
                "logit_C_grid": [float(c) for c in LOGIT_C_GRID], "inner_folds": INNER_FOLDS,
                "l2_fixed_v4": L2_FIXED_V4, "hgb_params": dict(HGB_PARAMS),
                "rk_n_pop": RK_N_POP, "rk_max_trials": RK_MAX_TRIALS, "rk_max_iter": RK_MAX_ITER,
            },
            "unit_tests": test_records,
        },
        "scenarios": scenarios_json,
        "surrogates": surrogates_json,
        "incremental_validity_unified": iv_unified,
        "perturbations": perturb,
        "edge_cases_B": edge_cases_b,
        "asymmetric_loss": asym_loss,
        "top5_item_benchmark": top5_bench,
        "ademp": ademp,
        "lpa_blrt_lmr": lpa_blrt,
        "sensitivity_np": sens_np,
        "copula_calibration": copula_cal,
        "generalization_ef": gen_ef,
        "bayes_oracle": oracle,
        "stage4_multireplica": stage4,
        "stage5_multireplica": stage5,
    }

    t0 = tic()
    _log("Gerando figuras 1–5 (Okabe-Ito) e exportando artefatos...")
    fig_paths = generate_figures(summary, {"scenarios": scenarios_raw, "surrogates": surrogates_raw}, out_dir)
    summary["metadata"]["figures"] = {k: Path(v).name for k, v in fig_paths.items()}
    summary["metadata"]["figures"]["figS1"] = top5_bench["figure"]
    summary["metadata"]["artifacts"] = export_open_science_artifacts(out_dir, backend_info, smoke=smoke)
    toc("figures_artifacts", t0)
    summary["metadata"]["timing_seconds"] = dict(timing)
    summary["metadata"]["timing_seconds"]["total"] = round(time.time() - _T0, 1)

    json_name = "audit_results_smoke.json" if smoke else "audit_results.json"
    json_path = out_dir / json_name
    json_path.write_text(json.dumps(_json_clean(summary), indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    _log(f"Concluído com sucesso. Artefatos em: {out_dir}")
    _log(f" - JSON: {json_path.name}")
    _log(f" - {summary['metadata']['artifacts']['schema']} e {summary['metadata']['artifacts']['requirements']}")
    _log(f" - Figuras: {list(summary['metadata']['figures'].values())}")


if __name__ == "__main__":
    main()