# validar_lpa_mclust.R
# Compara o BLRT da LPA `tied` (K = 1 vs. 2) calculado em Python com o do mclust.
# Pré-requisito: rodar antes  python validacao/validar_implementacoes.py
# Uso (PowerShell, na pasta do repositório):  Rscript validacao/validar_lpa_mclust.R
# Pacotes: install.packages(c("mclust", "tidyLPA"))

suppressPackageStartupMessages({ library(mclust); library(tidyLPA) })
set.seed(42)
args <- commandArgs(trailingOnly = FALSE)
arq <- sub("--file=", "", args[grep("--file=", args)])
pasta <- file.path(dirname(normalizePath(arq)), "dados_mclust")
py <- read.csv(file.path(pasta, "blrt_python.csv"))
res <- data.frame()
for (f in py$arquivo) {
  X <- as.matrix(read.csv(file.path(pasta, f)))
  n <- nrow(X)
  # "EEE" = covariância partilhada (equivalente ao `tied` do sklearn)
  b <- mclustBootstrapLRT(X, modelName = "EEE", maxG = 1, nboot = 100, verbose = FALSE)
  m1 <- Mclust(X, G = 1, modelNames = "EEE", verbose = FALSE)
  m2 <- Mclust(X, G = 2, modelNames = "EEE", verbose = FALSE)
  lmr <- calc_lrt(n, m1$loglik, m1$df, 1, m2$loglik, m2$df, 2)
  res <- rbind(res, data.frame(arquivo = f, p_blrt_mclust = b$p.value[1], lr_obs_mclust = b$obs[1],
                               p_lmr_tidyLPA = as.numeric(lmr[["lmr_p"]])))
  cat(f, "ok\n")
}
m <- merge(py, res, by = "arquivo")
write.csv(m, file.path(pasta, "comparacao_blrt.csv"), row.names = FALSE)
dec_py <- m$p_blrt_python < 0.05
dec_r <- m$p_blrt_mclust < 0.05
cat("\nConcordância da decisão (alfa = 0,05):", mean(dec_py == dec_r), "\n")
cat("Correlação de Spearman entre p-valores:", cor(m$p_blrt_python, m$p_blrt_mclust, method = "spearman"), "\n")
cat("Diferença absoluta máxima na estatística LR observada:", max(abs(m$lr_obs_python - m$lr_obs_mclust)), "\n")
cat("Resultados em", file.path(pasta, "comparacao_blrt.csv"), "\n")
