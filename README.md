# Auditoria de clusterização em dados psicométricos

Código, resultados e roteiro de reprodução do artigo *"Quando os clusters enganam: um tutorial
reproduzível de auditoria da clusterização em dados psicométricos"*.

Todos os dados são sintéticos e gerados por semente fixa (`random_state = 42`). Não há dados de
participantes humanos.

## Conteúdo

| Arquivo | O que faz |
|---|---|
| `auditoria_clusterizacao_psicometrica.py` | Protocolo em cinco estágios e todas as simulações das Tabelas 1–8 e S1–S4 e das Figuras 1–5 e S1. |
| `auditoria_extensoes.py` | Simulações complementares da Seção 3.6 (Erro Tipo I com R = 500, contínuos multifatoriais, curva de poder por separação, LPA Likert vs. contínuo, perda replicada, cortes de `y_bin` em G e análogo do CCFI). |
| `validacao/validar_implementacoes.py` | Compara K-Means, silhueta e logística L2 próprios com o scikit-learn e exporta bancos para o R (Material Suplementar S5). |
| `validacao/validar_lpa_mclust.R` | Compara o BLRT da LPA com o `mclustBootstrapLRT` do mclust. |
| `ferramentas/checar_manuscrito.py` | Confere rastros de versão, tamanho do resumo, DOIs, micro-blocos idênticos ao código e marcas pendentes. |
| `ferramentas/regenerar_fig3.py` | Refaz a Figura 3 a partir do JSON, sem rodar a auditoria. |
| `resultados/audit_results.json` | Resultados da execução completa (6.357 s, 8 processos, 12/12 testes). |
| `resultados/figuras/` | Figuras em SVG e PNG. |
| `resultados/extensoes/` | Resultados das simulações complementares com o gerador da extensão (`tabelas_extensoes.md` e `resultados_extensoes.json`). |
| `resultados/extensoes_principal/` | Mesmos blocos com o gerador principal e a Tabela 3 refeita (bloco `lpa_principal`). |
| `SCHEMA.md` | Descrição de cada campo do JSON. |
| `requirements.txt` | Versões exatas dos pacotes. |

## Instalação

Python 3.15 (testado em Windows 11). No PowerShell, dentro desta pasta:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"
```

## Reprodução (comando → resultado)

| Resultado | Comando | Tempo (8 processos) |
|---|---|---|
| Testes unitários do protocolo | `python auditoria_clusterizacao_psicometrica.py --run-tests` | < 1 min |
| Checagem rápida | `python auditoria_clusterizacao_psicometrica.py --smoke-test --out-dir saida_teste` | minutos |
| Tabelas 1–8, S1–S4; Figuras 1–5, S1 | `python auditoria_clusterizacao_psicometrica.py --workers 8 --out-dir saida` | ~1 h 46 min |
| Figura 3 a partir do JSON | `python ferramentas/regenerar_fig3.py --json saida/audit_results.json --out-dir saida/figures` | segundos |
| Testes das simulações complementares | `python auditoria_extensoes.py --run-tests` | segundos |
| Seção 3.6, Tabelas 9–12, S7 e S8 | `python auditoria_extensoes.py --workers 8 --out-dir saida_extensoes` | ~1 h 50 min |
| Mesmos blocos com o gerador do script principal e Tabela 3 (LPA com BLRT corrigido) | `python auditoria_extensoes.py --gerador principal --blocos tipo1,lpa_cont,lpa_principal,perda,g_cortes --workers 8 --out-dir saida_extensoes_principal` | ~3 h 30 min |
| Validação contra o scikit-learn (S5) | `python validacao/validar_implementacoes.py` | alguns minutos |
| Validação do BLRT contra o mclust (S5) | `Rscript validacao/validar_lpa_mclust.R` | ~10 min |

Um bloco isolado das simulações complementares pode ser rodado com `--blocos`, por exemplo
`python auditoria_extensoes.py --blocos tipo1,lpa_cont --workers 8 --out-dir saida_extensoes`
(os blocos já gravados no mesmo `--out-dir` são preservados).

Cada execução grava um JSON e, nas simulações complementares, `tabelas_extensoes.md` com as
tabelas no formato do artigo.

## Mudanças na versão 1.1.0

- **LMR-LRT retirado.** A versão 1.0.0 comparava a estatística ajustada a um qui-quadrado com gl igual à
  diferença de parâmetros, que não é a distribuição de referência de Lo, Mendell e Rubin (2001).
- **BLRT simétrico.** O ajuste observado e os ajustes nas reamostras agora usam a mesma função e as mesmas
  configurações (`n_init = 10`, `max_iter = 300`). Antes, as reamostras usavam `n_init = 5` e `max_iter = 200`.
- Novo bloco `lpa_principal` em `auditoria_extensoes.py`, que refaz a Tabela 3 com o código corrigido.
- `resultados/audit_results.json` foi gerado pela versão de desenvolvimento anterior à 1.0.0; por isso traz
  nomes internos antigos (por exemplo, `version: v5`, `requirements_v5.txt`). Os números são os do artigo;
  apenas os nomes dos arquivos mudaram. A Tabela 3 do artigo vem agora do bloco `lpa_principal`.

## Como citar

Veja `CITATION.cff`. Arquivo no Zenodo: https://doi.org/10.5281/zenodo.24853662

## Licença

Código sob licença MIT (arquivo `LICENSE`). Resultados e figuras sob CC BY 4.0.
