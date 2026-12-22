# sensibilidade_credito.jl
#
# Sensibilidade da calibração da cópula de crédito à frequência das diferenças.
# O painel mensal permite formar diferenças TRIMESTRAIS NÃO SOBREPOSTAS em três
# fases (níveis de fim de trimestre em mar/jun/set/dez, em jan/abr/jul/out ou em
# fev/mai/ago/nov). A fase 0 reproduz o painel trimestral usado até a versão
# anterior (12 diferenças na janela calma). Marginais Gama, horizonte do capital e
# semente são os de aggregate_capital.jl, com os mesmos sorteios em todas as matrizes
# (números aleatórios comuns), então as diferenças refletem só a matriz de dependência.
#
# Saída: data/output/credito_sensibilidade.csv e na tela.
using Printf, Random, Statistics, LinearAlgebra, Distributions
include(joinpath(@__DIR__, "aggregate_capital.jl"))

"Matriz da cópula (Higham só se o Cholesky falha) e equicorrelação de uma janela de diferenças."
function calibra(nome, Xw)
    T = kendall_tau_matrix(Xw)
    R = tau_to_raw_corr(T)
    E, tbar, _ = equicorr_from_tau(T)
    return (; nome, n=size(Xw, 1), tbar, lam=minimum(eigvals(Symmetric(R))), ok=cholesky_ok(R), C=tau_to_gaussian_corr(T; metodo=:auto), E)
end

function main_sens()
    Xc, setores, _ = load_credit()
    Xm, meses = load_credit_mensal(setores)
    marg = fit_marginals_credit(Xc)
    ein = independent_var_es(marg, ALPHA)
    eco = comonotonic_var_es(marg, ALPHA)
    na_janela(p) = [t >= "2017-01" && t <= "2019-12" for t in p]
    casos = NamedTuple[]
    # Fase = resto da divisão do mês por 3. Fase 0: mar, jun, set, dez; fase 1: jan, abr, jul, out; fase 2: fev, mai, ago, nov
    for fase in 0:2
        idx = [i for (i, m) in enumerate(meses) if parse(Int, m[6:7]) % 3 == fase]
        push!(casos, calibra("nao_sobrepostas_fase$fase", first_differences(Xm[idx, :])[na_janela(meses[idx][2:end]), :]))
    end
    # Mensal (36 diferenças) com os mesmos números aleatórios, para a comparação direta
    push!(casos, calibra("mensal", first_differences(Xm)[na_janela(meses[2:end]), :]))

    sims = gaussian_copula_var_es(marg, [M for c in casos for M in (c.C, c.E)], ALPHA; nsim=NSIM, seed=SEED)
    frac(e) = (e.es - ein.es) / (eco.es - ein.es)
    linhas = map(enumerate(casos)) do (i, c)
        cg, ce = sims[2i-1], sims[2i]
        @printf("%s: n=%d tau_medio=%.4f menor autovalor=%+.4f Cholesky=%s | VaR=%.6f ES=%.6f (ep %.1e) frac=%.4f | equicorr VaR=%.6f ES=%.6f (ep %.1e) frac=%.4f\n",
                c.nome, c.n, c.tbar, c.lam, c.ok, cg.var, cg.es, cg.ep_es, frac(cg), ce.var, ce.es, ce.ep_es, frac(ce))
        (diferencas=c.nome, n=c.n, tau_medio=c.tbar, menor_autovalor=c.lam, cholesky_bruto=c.ok, var99=cg.var, es99=cg.es, fracao=frac(cg),
         var99_equi=ce.var, es99_equi=ce.es, fracao_equi=frac(ce))
    end
    grava_csv("credito_sensibilidade.csv", linhas)
end

main_sens()
