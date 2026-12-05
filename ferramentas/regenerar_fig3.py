# -*- coding: utf-8 -*-
"""Regenera a fig3 (ADEMP operacional) a partir de audit_results.json,
sem rodar a auditoria de novo. Versão corrigida: o Cenário D mostra também
o nulo de cópula Ruscio & Kaczetow (R&K).

Uso:  python regenerar_fig3.py --json .\\saida\\audit_results.json --out-dir .\\saida\\figures
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_GAUSS = "#D55E00"
C_COP = "#0072B2"
C_RK = "#56B4E9"
C_POWER = "#009E73"


def err(p, mcse):
    lo = max(0.0, p - 1.96 * mcse)
    hi = min(1.0, p + 1.96 * mcse)
    return [[p - lo], [hi - p]]


def bar(ax, x, p, mcse, color, width, label=None, hatch=None):
    ax.bar(x, p, width, color=color, label=label, hatch=hatch,
           edgecolor="white" if hatch else None, linewidth=0)
    ax.errorbar(x, p, yerr=err(p, mcse), fmt="none", ecolor="black",
                capsize=6, elinewidth=1.6, capthick=1.6)
    top = min(1.0, p + 1.96 * mcse)
    ax.text(x, top + 0.03, f"{100 * p:.1f}%", ha="center", va="bottom",
            fontsize=12, fontweight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="audit_results.json")
    ap.add_argument("--out-dir", default="figures")
    a = ap.parse_args()
    with open(a.json, encoding="utf-8") as f:
        d = json.load(f)
    sc = d["ademp"]["scenarios"]
    R = d["ademp"]["config"]["R"]
    alpha = d.get("copula_calibration", {}).get("nominal_alpha", 0.05)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8.3),
                                   gridspec_kw={"width_ratios": [1.1, 1]})

    # Painel esquerdo: Erro Tipo I (A e D, sem classes)
    w = 0.26
    A, D = sc["A"], sc["D"]
    bar(ax1, 0 - w / 2, A["reject_rate_gauss"], A["mcse_gauss"], C_GAUSS, w, "Nulo Gaussiano")
    bar(ax1, 0 + w / 2, A["reject_rate_copula"], A["mcse_copula"], C_COP, w, "Nulo Cópula Empírica (Spearman)")
    bar(ax1, 1 - w, D["reject_rate_gauss"], D["mcse_gauss"], C_GAUSS, w)
    bar(ax1, 1, D["reject_rate_copula"], D["mcse_copula"], C_COP, w)
    bar(ax1, 1 + w, D["reject_rate_copula_rk"], D["mcse_copula_rk"], C_RK, w,
        "Nulo Cópula Ruscio & Kaczetow", hatch="//")
    ax1.axhline(alpha, ls="--", color="black", lw=1.6,
                label=f"α nominal = {alpha:.2f}".replace(".", ","))
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Cenário A\n(Contínuo Simétrico)", "Cenário D\n(Contínuo Assimétrico)"], fontsize=14)
    ax1.set_ylabel("Taxa de Rejeição (p < 0,05)", fontsize=14)
    ax1.set_title(f"Erro Tipo I Empírico (R = {R})", fontsize=16, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=12)

    # Painel direito: poder e recuperação (B e C) — igual ao original
    w2 = 0.34
    for i, k in enumerate(["B", "C"]):
        s = sc[k]
        bar(ax2, i - w2 / 2, s["reject_rate_gauss"], s["mcse_gauss"], C_GAUSS, w2,
            "Nulo Gaussiano" if i == 0 else None)
        bar(ax2, i + w2 / 2, s["reject_rate_copula"], s["mcse_copula"], C_COP, w2,
            "Nulo Cópula Empírica" if i == 0 else None)
        ax2.text(i, 0.55 if k == "B" else 0.42,
                 f"ARI recuperação:\n{s['ari_gt_median']:.3f} [{s['ari_gt_q25']:.3f}; {s['ari_gt_q75']:.3f}]",
                 ha="center", va="center", fontsize=11,
                 bbox=dict(boxstyle="round,pad=0.4", fc="#F5F7FA", ec="#7A8BA6"))
    ax2.axhline(0.8, ls=":", color=C_POWER, lw=1.8, label="Poder referência = 80%")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Cenário B\n(3 Táxons Separados)", "Cenário C\n(2 Classes Sobrepostas)"], fontsize=14)
    ax2.set_title(f"Poder Empírico e Recuperação (R = {R})", fontsize=16, fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, fontsize=12)

    for ax in (ax1, ax2):
        ax.set_ylim(0, 1.24)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelleft=False)

    fig.tight_layout()
    os.makedirs(a.out_dir, exist_ok=True)
    for ext in ("svg", "png"):
        out = os.path.join(a.out_dir, f"fig3_ademp_operacional.{ext}")
        fig.savefig(out, dpi=200 if ext == "png" else None, bbox_inches="tight")
        print("salvo:", out)


if __name__ == "__main__":
    main()
