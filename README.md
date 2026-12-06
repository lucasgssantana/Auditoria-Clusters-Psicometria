# Auditoria de clusterização em dados psicométricos

Código, resultados e roteiro de reprodução do artigo *"Protocolo computacional reproduzível para
auditoria de aprendizado de máquina não supervisionado: estudo de simulação ADEMP com dados
psicométricos sintéticos em escalas Likert"* (versão anterior: *"Quando os clusters enganam"*).

Todos os dados são sintéticos e gerados por semente fixa (`random_state = 42`). Não há dados de
participantes humanos.

## Conteúdo

| Arquivo | O que faz |
|---|---|
| `auditoria_clusterizacao_psicometrica.py` | Protocolo em cinco estágios e todas as simulações das Tabelas 1–8 e S1–S4 e das Figuras 1–5 e S1. |
| `auditoria_extensoes.py` | Simulações complementares da Seção 3.6 (Erro Tipo I com R = 500, contínuos multifatoriais, curva de poder por separação, LPA Likert vs. contínuo, perda replicada, cortes de `y_bin` em G e análogo do CCFI). |
| `rodadas_parecer.py` | Rodadas complementares pedidas na revisão (versão 1.1.0). Importa os dois scripts acima sem alterá-los e usa as mesmas sementes; nenhum número já publicado muda. Blocos descritos abaixo. |
| `validacao/validar_implementacoes.py` | Compara K-Means, silhueta e logística L2 próprios com o scikit-learn e exporta bancos para o R (Material Suplementar S5). |
| `validacao/validar_lpa_mclust.R` | Compara o BLRT da LPA com o `mclustBootstrapLRT` do mclust. |
| `ferramentas/checar_manuscrito.py` | Confere rastros de versão, tamanho do resumo, DOIs, micro-blocos idênticos ao código e marcas pendentes. |
| `ferramentas/regenerar_fig3.py` | Refaz a Figura 3 a partir do JSON, sem rodar a auditoria. |
| `resultados/audit_results.json` | Resultados da execução completa (6.357 s, 8 processos, 12/12 testes). |
| `resultados/figuras/` | Figuras em SVG e PNG. |
| `resultados/extensoes/` | Resultados das simulações complementares com o gerador da extensão (`tabelas_extensoes.md` e `resultados_extensoes.json`). |
| `resultados/extensoes_principal/` | Mesmos blocos com o gerador principal e a Tabela 3 refeita (bloco `lpa_principal`). |
| `resultados/rodadas_parecer/` | Saídas de `rodadas_parecer.py`: `brutos_<bloco>.json` (um registro por réplica), `resumo_<bloco>.json` e `manifesto.json` (comando, versões, CPU, BLAS e SHA-256 do código e das saídas). `saida/` foi rodada em Linux (4 processos); `saida_m6_prescott/`, em Linux com `OPENBLAS_CORETYPE=Prescott`; `saida_pc/`, em Windows 11 (8 processos). |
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

### Rodadas da revisão (`rodadas_parecer.py`, versão 1.1.0)

| Bloco | O que estima | Onde está no artigo | Tempo medido |
|---|---|---|---|
| `m1` | Estabilidade bootstrap (ARI in-bag/OOB) e associação externa nas 100 réplicas ADEMP de A–D | Seção 3.2 | ~20 s (4 processos) |
| `m6` | Estágio 2 (MAR + MICE-PMM e erro de recodificação) em 100 réplicas de B | Seção 3.5 | ~3 min (4 processos) |
| `m9` | Tabela 7 (casos-limite) com K = 3 | Seção 3.5 | ~5 s |
| `m10` | Análogo do CCFI e separação dos indicadores do MAMBAC | Seção 3.6 | ~10 s |
| `forma` | Assimetria e curtose das marginais nos dois geradores | Seções 3.6 e 4.1 | segundos |
| `c4` | Grade de separação com Δ = 0 (R = 500) e poder ajustado ao tamanho | Seção 3.6 (Tabela 10) | ~31 min (4 processos) |
| `m4` | RF classificador sobre o rótulo rígido e decomposição exata (Shapley intervencional) do GMM `tied`/`full` | Seção 3.4 | ~30 min (4 processos) |
| `c2` | Sensibilidade e especificidade da regra de decisão integrada | Seção 4.1 | ~33 min (4 processos) |
| `forma_fator` | Forma da marginal como fator (16 formas × A e A2; 6.400 bancos) | Seção 3.6 | ~2 h 28 min (8 processos) |
| `m3` | Estágio 4 com HistGradientBoosting sintonizado por CV aninhada | Seção 3.3 | ~2 h 36 min (8 processos) |

```powershell
python rodadas_parecer.py --workers 8 --out-dir saida_rodadas --blocos m9,m1,m10,forma,c4,m4,c2
$env:OPENBLAS_CORETYPE = "Prescott"; python rodadas_parecer.py --workers 8 --out-dir saida_m6 --blocos m6; Remove-Item Env:OPENBLAS_CORETYPE
python rodadas_parecer.py --workers 8 --out-dir saida_pc --blocos forma_fator,m3
```

`--smoke-test` roda todos os blocos com poucas réplicas, para checar a instalação. O cabeçalho do script
descreve só os cinco primeiros blocos; a tabela acima vale para todos. O script não foi editado depois das
rodadas, para que o SHA-256 em `manifesto.json` continue conferindo.

**Reprodutibilidade entre plataformas.** Em Linux (Python 3.13) e Windows 11 (Python 3.15.2), com as mesmas
versões de numpy, scipy, pandas e scikit-learn, os bancos ilustrativos, o experimento ADEMP de A e D, o
análogo do CCFI e o Estágio 4 replicado reproduziram os valores publicados. A exceção é o MICE-PMM
(bloco `m6` e Perturbação 1 do script principal): o arredondamento depende do *kernel* do OpenBLAS, e os
valores publicados só se reproduzem bit a bit com `OPENBLAS_CORETYPE=Prescott`; com outros *kernels*, a média
imputada da Supressão varia de 4,285 a 4,290 e o ARI na amostra integral, de 0,862 a 0,871.

Um bloco isolado das simulações complementares pode ser rodado com `--blocos`, por exemplo
`python auditoria_extensoes.py --blocos tipo1,lpa_cont --workers 8 --out-dir saida_extensoes`
(os blocos já gravados no mesmo `--out-dir` são preservados).

Cada execução grava um JSON e, nas simulações complementares, `tabelas_extensoes.md` com as
tabelas no formato do artigo.

## Mudanças na versão 1.1.0

- Novo script `rodadas_parecer.py`, com dez blocos de simulação pedidos na revisão (tabela acima), e suas
  saídas em `resultados/rodadas_parecer/`. Os scripts da versão 1.0.1 não mudaram.
- Recomendação do artigo atualizada: o nulo é sempre a cópula de Ruscio e Kaczetow; o nulo gaussiano fica
  como análise de sensibilidade (bloco `forma_fator`).
- Título do artigo atualizado.

## Mudanças na versão 1.0.1

- **LMR-LRT retirado.** A versão 1.0.0 comparava a estatística ajustada a um qui-quadrado com gl igual à
  diferença de parâmetros, que não é a distribuição de referência de Lo, Mendell e Rubin (2001).
- **BLRT simétrico.** O ajuste observado e os ajustes nas reamostras agora usam a mesma função e as mesmas
  configurações (`n_init = 10`, `max_iter = 300`). Antes, as reamostras usavam `n_init = 5` e `max_iter = 200`.
- Novo bloco `lpa_principal` em `auditoria_extensoes.py`, que refaz a Tabela 3 com o código corrigido.
- `resultados/audit_results.json` foi gerado pela versão de desenvolvimento anterior à 1.0.0; por isso traz
  nomes internos antigos (por exemplo, `version: v5`, `requirements_v5.txt`). Os números são os do artigo;
  apenas os nomes dos arquivos mudaram. A Tabela 3 do artigo vem agora do bloco `lpa_principal`.

## Como citar

Veja `CITATION.cff`. Arquivo no Zenodo: https://doi.org/10.5281/zenodo.24906568

## Licença

Código sob licença MIT (arquivo `LICENSE`). Resultados e figuras sob CC BY 4.0.
