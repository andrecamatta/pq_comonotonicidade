# pq_comonotonicidade

Código de apoio ao artigo "Atuária para quants, parte 4: comonotonicidade e o pior caso na agregação de capital", da publicação [Pílulas de Quant](https://pilulasdequant.com.br).

O repositório mede a dependência entre segmentos de risco (setores de crédito no SCR.data do Banco Central, grupos de ações da B3 por setor econômico) em janelas de calma e de estresse (recessão de 2015-2016, pandemia de 2020), e traduz essa dependência em capital agregado (Expected Shortfall e VaR a 99%) sob quatro hipóteses: independência, dependência calibrada, comonotonicidade e o pior caso de VaR via rearrangement algorithm.

## O que o código faz

`src/Comonotonicidade.jl` é o módulo numérico central. Implementa:
- Medidas de dependência: matriz de Kendall's tau par a par, e a medida de dependência ρc de Dhaene, Linders, Schoutens e Vyncke (2014), ρc = (Var(S) - ΣVar(Xᵢ)) / (Var(Sᶜ) - ΣVar(Xᵢ)). Var(Sᶜ) é calculada a partir de `comonotonic_rearrangement`, que ordena cada coluna de forma ascendente e soma linha a linha, não pela aproximação (Σσᵢ)² (que só é exata quando a correlação par a par sob comonotonicidade é exatamente 1, caso de marginais ligadas por transformação linear). ρc=1 corresponde ao rearranjo já estar na configuração comonotônica (dependência máxima compatível com as marginais observadas); ρc=0, a covariância par a par nula em média, não a independência (covariância nula não implica independência fora do caso Gaussiano); ρc pode ser negativo.
- `first_differences`: primeiras diferenças por coluna, usadas para estacionarizar a taxa de inadimplência setorial antes de medir dependência (ver "Fonte e limitações").
- `empirical_tail_dependence` e `mean_tail_dependence`: dependência de cauda empírica (λ superior e inferior) por contagem de postos. `gaussian_copula_tail_dependence`: a mesma medida, em forma exata, sob uma cópula Gaussiana calibrada num dado Kendall's tau, para comparar com o valor empírico.
- `independent_var_es`: VaR e ES exatos da soma sob independência, pela inversão numérica da função característica (o produto das funções características das marginais).
- `gaussian_copula_var_es`: simulação da soma sob uma cópula Gaussiana calibrada numa matriz de correlação (via a transformação ρ=sin(πτ/2) a partir de Kendall's tau, corrigida para positiva definida pela projeção de Higham (2002) para a matriz de correlação mais próxima, `nearest_corr_higham`, em `aggregate_capital.jl`; a versão anterior usava corte de autovalores com renormalização, ainda disponível em `nearest_psd`). `diagnostico_psd.jl` reporta a positividade da matriz sin(πτ/2) por janela, a alteração causada por cada correção e a comparação com equicorrelação no τ médio (resultados em `data/output/psd_diagnostico.csv` e `*_capital_equicorrelacao.csv`).
- `rearrange_worst_var`: o rearrangement algorithm de Puccetti e Rüschendorf (2012) e Embrechts, Puccetti e Rüschendorf (2013), que aproxima o pior caso de VaR sob só as marginais conhecidas, discretizando a cauda de cada marginal e rearranjando iterativamente cada coluna de uma matriz N×d para minimizar a variância da soma das linhas. Por teoria (ARTZNER et al., 1999; EMBRECHTS; PUCCETTI; RÜSCHENDORF, 2013), VaR(S) ≤ ES(S) ≤ Σ ES marginal para qualquer soma S: o pior VaR encontrado nunca deve superar esse teto.
- `expected_shortfall` e `comonotonic_var_es`: ES exato de cada marginal (Gama e t de Student) e VaR e ES exatos da soma comonotônica, por aditividade. O teto Σ ES marginal e o pior VaR saem assim da mesma base, os quantis exatos das marginais.
- `block_bootstrap_ci`: bootstrap em bloco circular sobre observações temporais (20.000 réplicas), para intervalos de confiança que preservam a autocorrelação serial. Reporta o erro-padrão de Monte Carlo de cada limite.
- `semente_bloco`: semente própria para cada bloco de simulação e cada réplica de bootstrap (ver "Reprodutibilidade").

`test/runtests.jl` testa o módulo em casos com resultado conhecido: ρc=1 em construção comonotônica exata, ρc≈0 sob independência, ρc fortemente negativo sob contramonotonicidade exata (d=2, não necessariamente -1 exato com a fórmula de Dhaene et al., ver comentário no teste), aditividade de quantis da soma comonotônica contra marginais conhecidas, a relação VaR(S) ≤ ES(S) ≤ Σ ES marginal para o pior caso via rearrangement algorithm, primeiras diferenças, dependência de cauda em dados comonotônicos por construção, o rearranjo comonotônico em si, a cauda da cópula Gaussiana em casos de forma fechada, a independência exata contra a soma de Gamas de mesma escala e contra simulação, a simulação da cópula contra os dois extremos exatos dentro de 4 erros-padrão, e valores de referência que fixam a sequência de sorteios entre versões do Julia.

`prepare_credit_panel.jl` lê os arquivos de fim de trimestre do SCR.data (2012Q3-2025Q4, já baixados para a Parte 2 da série) e constrói o painel setor CNAE × trimestre de taxa de inadimplência (vencido acima de 90 dias / carteira ativa), com o mesmo recorte da Parte 2 (pessoa jurídica, modalidade Empréstimos). Esse painel fornece as marginais do capital e a versão trimestral de sensibilidade.

`extract_scr_mensal.sh` extrai os 12 CSVs mensais de cada ZIP anual do SCR.data (2012-07 a 2025-12, 162 arquivos) e `prepare_credit_panel_mensal.jl` constrói o painel mensal setor × mês (`scr_painel_mensal.csv`), com o mesmo recorte e rótulo AAAA-MM. O painel trimestral usava só os fins de trimestre, e a função `quarter_label` rotula como Q4 todo mês que não seja 3, 6 ou 9, o que daria datas duplicadas com 12 arquivos por ano. Por isso o painel mensal não usa trimestres, e o código dá erro se um rótulo se repete.

`prepare_b3_panel.jl` lê os arquivos COTAHIST (2005-2025, já baixados para a Parte 1 da série) e constrói um painel de retornos diários agregados por setor econômico, usando um mapeamento ticker-setor curado manualmente (classificação B3/CVM vigente aplicada de forma retroativa, não point-in-time).

`dependence_credit.jl` mede Kendall's tau médio e ρc por janela de calendário (série completa, calma 2017-01 a 2019-12 com 36 diferenças, estresse 2015-01 a 2016-12 com 24, estresse 2020 com 12) sobre **primeiras diferenças mensais** da taxa de inadimplência, não sobre o nível (ver "Fonte e limitações"), com intervalos de confiança por bootstrap em bloco de 12 meses quando a janela tem 24 observações ou mais (dois blocos), e dependência de cauda empírica (e sua versão via cópula Gaussiana) na série completa. Com `CREDITO_FREQ=trimestral`, o mesmo script usa as diferenças de fim de trimestre (janelas de 12, 8 e 4 observações, bloco de 4) e grava `credito_trimestral_*.csv`.

`dependence_b3.jl` faz o mesmo para a trilha de ações, sobre o retorno diário (já estacionário por construção, sem necessidade de diferenciação adicional).

`aggregate_capital.jl` ajusta marginais no nível (Gama para a taxa de inadimplência setorial, t de Student com 5 graus de liberdade para a perda de retorno setorial, cauda mais pesada que a Normal) na série completa de cada trilha, calibra a estrutura de dependência de cada janela sobre a série estacionária, e traduz em Expected Shortfall e VaR agregados a 99%, comparando com independência, comonotonicidade e o pior caso via rearrangement algorithm. Para o crédito, a dependência vem das diferenças mensais do SCR.data nas três janelas (36, 24 e 12 observações), e a tradução em capital exige 12 observações ou mais. O Cholesky de sin(πτ/2) é testado em cada janela e a projeção de Higham só é aplicada quando ele falha (na janela calma a matriz é positiva definida e entra sem correção; nas duas de estresse falha e é corrigida). As marginais Gama e o horizonte do capital continuam os do painel trimestral, o que supõe que a dependência medida em variações mensais vale para o horizonte do capital. A versão trimestral (12 diferenças na calma) fica como sensibilidade em `credito_trimestral_*.csv`, e `sensibilidade_credito.jl` compara a calibração mensal com diferenças trimestrais não sobrepostas em três fases de calendário e com equicorrelação.

`diagnostico_teto.jl` compara o pior VaR do RA com o teto Σ ES marginal e separa o erro amostral, o erro de discretização e a folga do rearranjo (resultados em `data/output/teto_pior_var.csv`). Até dezembro de 2026 o teto vinha de uma simulação de 300 mil sorteios, com erro-padrão de 0,4% no crédito e 0,7% nas ações, e saiu 1,6384 no crédito, abaixo do pior VaR de 1,6389, o que a teoria não permite. Com o ES em forma fechada o teto é 1,6404 no crédito e 0,7289 nas ações, e o pior VaR fica 0,09% e 0,15% abaixo dele.

## Reprodutibilidade

- Independência, comonotonicidade, pior VaR e dependência de cauda da cópula Gaussiana são calculados sem números aleatórios.
- A dependência calibrada usa 2^30 sorteios por matriz (cerca de 1 bilhão), com erro-padrão de 2e-5 a 5e-5, gravado nas colunas `ep_var99` e `ep_es99` de `*_capital_agregado.csv`. `diagnostico_semente.jl` repete a simulação com outras quatro sementes (`data/output/capital_sementes.csv`). Dos 14 valores de VaR e ES, 13 têm a mesma terceira casa nas cinco sementes. A exceção é o VaR das ações em 2020, que fica na fronteira do arredondamento (0,39951 na semente publicada, de 0,39944 a 0,39953 nas outras) e pode aparecer como 0,399 ou 0,400.
- Os sorteios vêm do `StableRNG`, cuja sequência não muda entre versões do Julia. O gerador padrão e os métodos `rand` do Distributions.jl, usados até dezembro de 2026, não têm essa garantia, e por isso a terceira casa mudava em outro ambiente.
- Cada bloco de 2^20 sorteios e cada réplica de bootstrap tem semente própria, derivada de `SEED = 20261102`, e os resultados são reunidos na ordem dos blocos. O resultado não depende do número de threads.
- `Manifest.toml` fixa as versões dos pacotes para o Julia 1.13 e `Manifest-v1.10.toml` para o Julia 1.10 (1.10.8 ou mais recente, que lê manifestos por versão).
- Os CSVs são gravados com 6 casas decimais. Os limites dos intervalos de bootstrap têm erro-padrão de Monte Carlo próprio, impresso por `dependence_credit.jl` e `dependence_b3.jl`, e com outra semente a terceira casa deles pode mudar.

## Como reproduzir

Os dados brutos (SCR.data e COTAHIST) não são baixados por este repositório. Aponte as variáveis de ambiente para os repositórios das Partes 1 e 2 da série (ou copie os dados localmente):

```bash
export PANJER_RAW_DIR=/caminho/para/pq_panjer/data/raw
export BETA_DATA_DIR=/caminho/para/pq_credibilidade_beta/data/b3
export SCR_MENSAL_DIR=/caminho/para/scr/mensal   # saída de ./extract_scr_mensal.sh <pasta dos ZIPs> <pasta mensal>

julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl
julia --project=. prepare_credit_panel.jl
./extract_scr_mensal.sh /caminho/para/zips_scr $SCR_MENSAL_DIR
julia --project=. prepare_credit_panel_mensal.jl
julia --project=. prepare_b3_panel.jl
THREADS=auto ./reproduzir.sh                     # todos os CSVs de resultado, a partir dos painéis
```

`reproduzir.sh` chama, nesta ordem, `dependence_credit.jl` (mensal e, com `CREDITO_FREQ=trimestral`, a sensibilidade trimestral), `dependence_b3.jl`, `aggregate_capital.jl`, `sensibilidade_credito.jl`, `diagnostico_psd.jl`, `diagnostico_teto.jl` e `diagnostico_semente.jl`. Leva cerca de 20 minutos num processador de 6 núcleos.

Os CSVs de resultado final (`data/output/*_dependencia_*.csv`, `data/output/*_capital_agregado.csv`) estão versionados neste repositório. Os painéis intermediários construídos a partir do dado bruto (`scr_painel_setorial.csv`, `scr_painel_mensal.csv`, `b3_painel_setorial.csv`) não estão, por tamanho e por serem reconstruíveis a partir dos scripts acima.

## Fonte e limitações

A trilha de crédito usa o SCR.data do Banco Central, segmento pessoa jurídica, modalidade Empréstimos, agregado por CNAE. As marginais usam 2012Q3-2025Q4 (54 trimestres) e a dependência usa o painel mensal de 2012-07 a 2025-12 (162 meses), com os mesmos 19 setores presentes em todos os períodos. A trilha de ações usa o COTAHIST da B3, 2005-2025, com uma classificação setorial curada manualmente para 59 tickers líquidos, agrupados em 10 setores.

A taxa de inadimplência setorial tem nível com tendência comum entre setores (por exemplo, queda conjunta em 2020), o que infla qualquer medida de dependência calculada sobre o nível da série. Por isso, a dependência entre setores de crédito é medida sobre primeiras diferenças (`first_differences`), não sobre o nível. O retorno diário de ações já é, por definição, a variação período a período do preço, e não precisa dessa transformação.

Com diferenças mensais, a janela de estresse de 2020 no crédito tem 12 observações, menos que os 2 blocos de 12 meses que o bootstrap em bloco exige para produzir um intervalo informativo. O ponto estimado de Kendall's tau e de ρc é reportado para essa janela, sem intervalo de confiança. A janela de 2015-2016 (24 observações, 2 blocos) tem intervalo indicativo, não uma inferência com a mesma força da calma (36). Em 2020, com 12 observações e 19 setores, a matriz tem posto no máximo 11 e é necessariamente indefinida, e a projeção de Higham é obrigatória. As diferenças mensais da taxa setorial têm autocorrelação de primeira ordem média de −0,15 na janela calma, o que sugere ruído de medida mensal, e a dependência mensal pode diferir da trimestral (a janela calma dá ES calibrado de 0,802 com diferenças mensais e 0,886 com diferenças trimestrais de fim de trimestre, e as três fases possíveis de fim de trimestre dão de 0,78 a 0,92).

A unidade de capital da trilha de crédito é a soma não ponderada das taxas de inadimplência setoriais, não uma soma de saldo em reais nem uma métrica ponderada por exposição de carteira. A marginal Gama de cada setor de crédito é ajustada sobre o nível da taxa de inadimplência ao longo de 54 trimestres com tendência e quebras de regime, não sobre uma série estacionária. A cópula Gaussiana usada para a dependência calibrada captura a correlação de postos medida por Kendall's tau; comparada com a dependência de cauda empírica (via `gaussian_copula_tail_dependence`), essa aproximação se mostrou razoável nesta amostra, com só um pequeno excesso na cauda inferior das ações. A calibração da cópula de crédito mistura escalas (correlação em diferenças mensais, marginais em nível trimestral) e calibra 171 correlações par a par com 36 observações na janela calma (24 e 12 nas de estresse), uma limitação declarada no artigo. O rearrangement algorithm é uma heurística numérica sem prova formal de convergência, não um método com garantia matemática. Não existe nenhum indicador público do Banco Central de correlação de inadimplência entre setores contra o qual validar a matriz estimada aqui.

Qualquer leitura numérica deste código vale para a amostra, o período e o método aqui descritos, não como propriedade geral de crises ou de mercados brasileiros.

## Referências centrais

ARTZNER, P.; DELBAEN, F.; EBER, J.-M.; HEATH, D. Coherent measures of risk. *Mathematical Finance*, v. 9, n. 3, p. 203-228, 1999.

DHAENE, J.; DENUIT, M.; GOOVAERTS, M. J.; KAAS, R.; VYNCKE, D. The concept of comonotonicity in actuarial science and finance: theory. *Insurance: Mathematics and Economics*, v. 31, n. 1, p. 3-33, 2002.

DHAENE, J.; LINDERS, D.; SCHOUTENS, W.; VYNCKE, D. A multivariate dependence measure for aggregating risks. *Journal of Computational and Applied Mathematics*, v. 263, p. 78-87, 2014.

EMBRECHTS, P.; PUCCETTI, G.; RÜSCHENDORF, L. Model uncertainty and VaR aggregation. *Journal of Banking & Finance*, v. 37, n. 8, p. 2750-2764, 2013.

PUCCETTI, G.; RÜSCHENDORF, L. Computation of sharp bounds on the distribution of a function of dependent risks. *Journal of Computational and Applied Mathematics*, v. 236, n. 7, p. 1833-1840, 2012.
