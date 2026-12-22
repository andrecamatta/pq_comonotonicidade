# diagnostico_psd.jl
#
# Crédito: diferenças mensais (trilha "credito") e trimestrais ("credito_trimestral").
#
# Positividade da matriz sin(πτ/2) por janela e trilha (antes de qualquer
# correção), efeito da correção por corte de autovalores (versão anterior) e
# da projeção de Higham, e comparação de capital com equicorrelação calibrada
# no τ médio. Usa números aleatórios comuns (os mesmos sorteios em todas
# as matrizes da trilha) para que as diferenças de capital reflitam só a matriz.
using Printf, Random, Statistics, LinearAlgebra, Distributions
include(joinpath(@__DIR__, "aggregate_capital.jl"))

function ispd(M)
    try
        cholesky(Symmetric(Matrix(M))); return true
    catch
        return false
    end
end

function diag_track(nome, X_marg, X_corr, periodos, janelas, fit_fun, min_n)
    marg = fit_fun(X_marg)
    d = length(marg)
    ein = independent_var_es(marg, ALPHA); eco = comonotonic_var_es(marg, ALPHA)
    casos = NamedTuple[]
    for (jn, ini, fim) in janelas
        sel = periodos isa Vector{String} ? window_select(periodos, ini, fim) : [p >= ini && p <= fim for p in periodos]
        Xf = X_corr[sel, :]
        Xw = Xf[[all(!isnan, Xf[i, :]) for i in 1:size(Xf, 1)], :]
        n = size(Xw, 1); n < min_n && continue
        T = kendall_tau_matrix(Xw)
        R = tau_to_raw_corr(T)
        lam = eigvals(Symmetric(R))
        C = Matrix(nearest_psd(R)); H = nearest_corr_higham(R)
        E, tbar, rho = equicorr_from_tau(T)
        @printf("\n[%s %s] n=%d d=%d  rank(dados)<=%d  tau_medio=%.4f rho_equi=%.4f\n", nome, jn, n, d, min(n - 1, d), tbar, rho)
        @printf("  menor autovalor sin(pi*tau/2) = %.6f ; autovalores negativos = %d ; Cholesky passa = %s\n", minimum(lam), count(<(0), lam), ispd(R))
        @printf("  clip : ||.||_F=%.4f  max|dij|=%.4f  menor autovalor=%.2e  Cholesky=%s\n", norm(C - R), maximum(abs.(C - R)), minimum(eigvals(Symmetric(C))), ispd(C))
        @printf("  Higham: ||.||_F=%.4f  max|dij|=%.4f  menor autovalor=%.2e  Cholesky=%s  diag max desvio=%.1e\n", norm(H - R), maximum(abs.(H - R)), minimum(eigvals(Symmetric(H))), ispd(H), maximum(abs.(diag(H) .- 1)))
        @printf("  ||clip-Higham||_F=%.4f\n", norm(C - H))
        push!(casos, (; jn, n, tbar, rho, lam, R, C, H, E))
    end
    sims = gaussian_copula_var_es(marg, [M for c in casos for M in (c.C, c.H, c.E)], ALPHA; nsim=NSIM, seed=SEED)
    frac(e) = (e.es - ein.es) / (eco.es - ein.es)
    return map(enumerate(casos)) do (i, c)
        cc, ch, ce = sims[3i-2:3i]
        println("\n[$nome $(c.jn)]")
        for (rot, e) in (("clip", cc), ("Higham", ch), ("equi", ce))
            @printf("  %-6s: VaR=%.6f ES=%.6f (ep %.1e) frac=%.4f\n", rot, e.var, e.es, e.ep_es, frac(e))
        end
        (trilha=nome, janela=c.jn, n=c.n, d=d, menor_autovalor_bruto=minimum(c.lam), n_autovalores_negativos=count(<(0), c.lam),
         cholesky_bruto=ispd(c.R), frob_clip=norm(c.C - c.R), maxabs_clip=maximum(abs.(c.C - c.R)), frob_higham=norm(c.H - c.R),
         maxabs_higham=maximum(abs.(c.H - c.R)), var_clip=cc.var, es_clip=cc.es, frac_clip=frac(cc), var_higham=ch.var, es_higham=ch.es,
         frac_higham=frac(ch), var_equi=ce.var, es_equi=ce.es, frac_equi=frac(ce), tau_medio=c.tbar, rho_equi=c.rho)
    end
end

function main_diag()
    Xc, setores, tri = load_credit(); Xd = first_differences(Xc)
    Xm, meses = load_credit_mensal(setores); Xmd = first_differences(Xm)
    r0 = diag_track("credito", Xc, Xmd, meses[2:end],
        [("calma_2017_2019", "2017-01", "2019-12"), ("estresse_2015_2016", "2015-01", "2016-12"), ("estresse_2020", "2020-01", "2020-12")],
        fit_marginals_credit, 12)
    r1 = diag_track("credito_trimestral", Xc, Xd, tri[2:end],
        [("calma_2017_2019", "2017Q1", "2019Q4"), ("estresse_2015_2016", "2015Q1", "2016Q4"), ("estresse_2020", "2020Q1", "2020Q4")],
        fit_marginals_credit, 12)
    Xb, _, datas = load_b3()
    r2 = diag_track("b3", Xb, Xb, datas,
        [("calma_2017_2019", 20170101, 20191231), ("estresse_2015_2016", 20150101, 20161231), ("estresse_2020", 20200101, 20201231)],
        fit_marginals_b3, 30)
    grava_csv("psd_diagnostico.csv", vcat(r0, r1, r2))
end

main_diag()
