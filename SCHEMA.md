# SCHEMA — `audit_results.json`

Documentação de todos os campos exportados por `auditoria_clusterizacao_psicometrica_v5.py`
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
- `version` (`"v5"`), `smoke_test` (`bool`), `random_state` (42), `python_version`, `platform`.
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
- `artifacts` (`dict`): nomes de `SCHEMA_v5.md` e `requirements_v5.txt`.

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
- `mar`: 15,7% de casos com ausência MAR na ERQ (47 de 300; Cenário B, seed 42; ver `n_missing_cases` e `pct_missing_cases`); `pct_out_of_range_*` = 0,0 (MICE-PMM Tipo 1);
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
  `rk_n_iter_median` (nulo de Ruscio & Kaczetow nas MESMAS réplicas; fluxo aleatório separado). A fig3 mostra as três barras de D (gaussiano, cópula Spearman, cópula R&K).

## 10. `lpa_blrt_lmr`
- `config`: `R` (100), `B_blrt` (100), `n_init`, `n`, `p`.
- `scenarios.{A|B|C|D}.{diag|tied}`: `{1_vs_2|2_vs_3}.{reject_rate_blrt, mcse_blrt, reject_rate_lmr, mcse_lmr}`,
  `selected_k_{blrt,lmr}_prop`.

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
