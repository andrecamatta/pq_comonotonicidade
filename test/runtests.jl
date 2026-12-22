# test/runtests.jl
#
# Testes de unidade do módulo Comonotonicidade.jl, em casos com resultado
# conhecido analiticamente ou por construção: coeficiente de dependência ρc
# em dados comonotônicos e independentes, limites teóricos do rearrangement
# algorithm (RA), primeiras diferenças, e dependência de cauda em dados
# comonotônicos. Reproduzir: `julia --project=. test/runtests.jl`.

using Test, Random, Statistics, Distributions, LinearAlgebra, StableRNGs
include(joinpath(@__DIR__, "..", "src", "Comonotonicidade.jl"))
using .Comonotonicidade

@testset "Comonotonicidade.jl" begin

    @testset "ρc em construção comonotônica exata" begin
        # Colunas são transformações afins crescentes do mesmo vetor base:
        # por construção, comonotônicas, correlação par a par = 1.
        rng = StableRNG(1)
        u = randn(rng, 500)
        X = hcat(u, 2.0 .* u .+ 3.0, 0.5 .* u .- 1.0, 4.0 .* u)
        @test comonotonicity_coefficient(X) ≈ 1.0 atol=1e-8
        @test mean_kendall_tau(X) ≈ 1.0 atol=1e-8
    end

    @testset "ρc perto de 0 sob independência" begin
        rng = StableRNG(2)
        X = randn(rng, 200_000, 4)  # colunas independentes por construção
        @test abs(comonotonicity_coefficient(X)) < 0.02
        @test abs(mean_kendall_tau(X)) < 0.02
    end

    @testset "ρc negativo sob dependência negativa" begin
        rng = StableRNG(3)
        u = randn(rng, 2000)
        X = hcat(u, -u)  # contramonotônico exato em d=2: Var(S) = 0 em toda observação
        # ρc não é necessariamente exatamente -1 com a fórmula de Dhaene et al. (o
        # denominador usa a variância do rearranjo comonotônico empírico, não a
        # aproximação (Σσᵢ)² de correlação linear perfeita), mas fica fortemente
        # negativo, já que a soma observada tem variância zero.
        @test comonotonicity_coefficient(X) < -0.9
    end

    @testset "Soma comonotônica: aditividade de quantis (fórmula fechada)" begin
        marg = [Gamma(2.0, 1.0), Gamma(3.0, 1.5), Exponential(2.0)]
        Scomon = comonotonic_sum_sample(marg, 500_000; rng=StableRNG(10))
        alpha = 0.95
        var_soma = quantile(Scomon, alpha)
        var_marginal_somado = sum(quantile(m, alpha) for m in marg)
        @test isapprox(var_soma, var_marginal_somado; rtol=0.01)
    end

    @testset "Rearrangement algorithm: VaR(S) ≤ ES(S) ≤ Σ ES marginal" begin
        rng = StableRNG(4)
        marg = [Gamma(2.0, 1.0) for _ in 1:5]
        alpha = 0.95
        var_comon, es_comon = comonotonic_var_es(marg, alpha)  # ES = Σ ES marginal, teto teórico
        pior_var, X = rearrange_worst_var(marg, alpha, 3000)
        # O pior VaR nunca supera o teto, sem folga: mínimo ≤ média da matriz ≤ Σ ES exato.
        @test pior_var <= sum(X) / size(X, 1) <= es_comon
        # E, nesta classe de marginais homogêneas, fica igual ou acima do VaR comonotônico,
        # a motivação central do artigo: a soma de VaRs não é garantidamente o pior caso.
        @test pior_var >= var_comon * 0.99
    end

    @testset "ES em forma fechada contra integração do quantil" begin
        alpha = 0.99
        n = 20_000
        for m in (Gamma(2.0, 1.0), Gamma(7.5, 0.01), TDist(5.0), 0.001 + 0.02 * TDist(5.0))
            # ES = ∫₀¹ F⁻¹(1-(1-α)v) dv, com v = w² para suavizar a singularidade em v = 0
            w = ((1:n) .- 0.5) ./ n
            num = mean(2 .* w .* cquantile.(m, (1 - alpha) .* w .^ 2))
            @test isapprox(expected_shortfall(m, alpha), num; rtol=1e-6)
        end
    end

    @testset "Teto exato contra simulação e desigualdade para vários N" begin
        rng = StableRNG(9)
        alpha = 0.99
        for marg in ([Gamma(k, 0.02) for k in 1.0:6.0], [0.001 * i + 0.01 * i * TDist(5.0) for i in 1:5])
            c = comonotonic_var_es(marg, alpha)
            S = comonotonic_sum_sample(marg, 500_000; rng)
            e = es_var(S, alpha)
            @test isapprox(e.es, c.es; rtol=0.03)
            # Na mesma amostra a desigualdade VaR ≤ ES é exata
            @test e.var <= e.es
            for N in (50, 500, 2000)
                pior, X = rearrange_worst_var(marg, alpha, N)
                @test pior <= sum(X) / N <= c.es
            end
        end
    end

    @testset "CSVs versionados: pior VaR não supera o teto e erro-padrão da simulação" begin
        dir = joinpath(@__DIR__, "..", "data", "output")
        for trilha in ("credito", "credito_trimestral", "b3")
            v = Dict(split(l, ',')[1] => split(l, ',') for l in readlines(joinpath(dir, "$(trilha)_capital_agregado.csv"))[2:end])
            x(k, c) = parse(Float64, v[k][c])
            @test x("pior_caso_RA", 3) <= x("comonotonicidade", 4)
            # Toda dependência simulada fica entre independência e comonotonicidade em ES, com erro-padrão pequeno
            for k in setdiff(keys(v), ("pior_caso_RA", "independencia", "comonotonicidade"))
                @test x("independencia", 4) < x(k, 4) < x("comonotonicidade", 4)
                @test 0 < x(k, 6) < 2e-4
            end
        end
    end

    @testset "Primeiras diferenças" begin
        X = Float64[1 10; 2 20; 4 40; 7 70]
        D = first_differences(X)
        @test size(D) == (3, 2)
        @test D == Float64[1 10; 2 20; 3 30]
    end

    @testset "Dependência de cauda empírica em dados comonotônicos" begin
        rng = StableRNG(5)
        u = rand(rng, 2000)
        x = quantile.(Normal(), u)
        y = quantile.(Exponential(1.0), u)  # comonotônico com x, marginal diferente
        r = empirical_tail_dependence(x, y; q=0.9)
        @test r.lambda_u > 0.9
        @test r.lambda_l > 0.9
    end

    @testset "block_bootstrap_ci: intervalo cobre a estimativa pontual" begin
        rng = StableRNG(6)
        X = randn(rng, 60, 3)
        b = block_bootstrap_ci(X, mean_kendall_tau; nboot=500, block_len=4, seed=6)
        @test b.ic_lo <= b.ponto <= b.ic_hi
    end

    @testset "comonotonic_rearrangement: cada coluna sai ordenada" begin
        rng = StableRNG(7)
        X = randn(rng, 50, 3)
        Xc = comonotonic_rearrangement(X)
        @test all(issorted(Xc[:, j]) for j in 1:3)
        # mesmos valores por coluna, só reordenados
        @test all(sort(X[:, j]) == Xc[:, j] for j in 1:3)
    end

    @testset "gaussian_copula_tail_dependence: casos exatos e simulação" begin
        @test gaussian_copula_tail_dependence(0.0, 0.8).lambda_u ≈ 0.2
        @test gaussian_copula_tail_dependence(1.0, 0.8).lambda_u ≈ 1.0
        # h = 0 (q = 0,5) tem forma fechada: P(U > ½, V > ½) = ¼ + asin(ρ)/2π
        @test gaussian_copula_tail_dependence(0.3, 0.5).lambda_u ≈ 2 * (0.25 + 0.3 / 4)
        rng = StableRNG(8)
        rho = sin(pi * 0.3 / 2)
        z = randn(rng, 500_000); w = rho .* z .+ sqrt(1 - rho^2) .* randn(rng, 500_000)
        @test isapprox(gaussian_copula_tail_dependence(0.3, 0.8).lambda_u, empirical_tail_dependence(z, w; q=0.8).lambda_u; atol=0.01)
    end

    @testset "Independência exata: soma de Gamas de mesma escala é Gama, marginal única e simulação" begin
        for a in (0.95, 0.99)
            r = independent_var_es([Gamma(2.0, 0.3), Gamma(5.0, 0.3)], a)
            @test isapprox(r.var, quantile(Gamma(7.0, 0.3), a); rtol=1e-8)
            @test isapprox(r.es, expected_shortfall(Gamma(7.0, 0.3), a); rtol=1e-7)
            t = 0.001 + 0.02 * TDist(5.0)
            r = independent_var_es([t], a)
            @test isapprox(r.var, quantile(t, a); rtol=1e-8)
            @test isapprox(r.es, expected_shortfall(t, a); rtol=1e-7)
        end
        for marg in ([Gamma(k, 0.02) for k in 1.0:6.0], [0.001 * i + 0.01 * i * TDist(5.0) for i in 1:5])
            r = independent_var_es(marg, 0.99)
            e = es_var(independent_sum_sample(marg, 500_000; rng=StableRNG(13)), 0.99)
            @test isapprox(r.var, e.var; rtol=0.01)
            @test isapprox(r.es, e.es; rtol=0.015)
        end
    end

    @testset "Simulação da cópula: extremos exatos, erro-padrão e repetição idêntica" begin
        ident(d) = Matrix{Float64}(I, d, d)
        for marg in ([Gamma(k, 0.02) for k in 1.0:6.0], [0.001 * i + 0.01 * i * TDist(5.0) for i in 1:5])
            d = length(marg)
            quase1 = [i == j ? 1.0 : 1 - 1e-10 for i in 1:d, j in 1:d]
            roda() = gaussian_copula_var_es(marg, [ident(d), quase1], 0.99; nsim=2^22, seed=1)
            r = roda()
            for (sim, exato) in zip(r, (independent_var_es(marg, 0.99), comonotonic_var_es(marg, 0.99)))
                @test abs(sim.var - exato.var) < 4 * sim.ep_var
                @test abs(sim.es - exato.es) < 4 * sim.ep_es
            end
            @test r == roda()
        end
    end

    @testset "Sorteios fixos entre versões do Julia e números de threads" begin
        @test semente_bloco(20261102, 0) == 0x41dbc988592a1d6c
        @test randn(StableRNG(semente_bloco(20261102, 1)), 3) == [0.09119620097816118, -0.0649051889914139, 1.2733408533533705]
        # Resultado de referência gravado no teste; a tolerância cobre só o último bit
        marg = [Gamma(k, 0.02) for k in 1.0:6.0]
        C = [i == j ? 1.0 : 0.3 for i in 1:6, j in 1:6]
        r = only(gaussian_copula_var_es(marg, [C], 0.99; nsim=2^21, seed=20261102))
        @test isapprox(r.var, 0.8115756405826731; rtol=1e-11)
        @test isapprox(r.es, 0.889012024578241; rtol=1e-11)
        b = block_bootstrap_ci(randn(StableRNG(14), 60, 3), mean_kendall_tau; nboot=500, block_len=4, seed=20261102)
        @test isapprox(b.ic_lo, -0.05440788679203856; atol=1e-12)
        @test isapprox(b.ic_hi, 0.122441169328871; atol=1e-12)
    end

    @testset "fmt: 6 casas, sem zero negativo" begin
        @test fmt(0.1234567) == "0.123457"
        @test fmt(-1e-9) == "0.000000"
        @test fmt(-0.5) == "-0.500000"
        @test fmt(NaN) == "NaN"
        @test fmt(12) == "12" && fmt(true) == "true"
    end

end

# Funções de calibração e de painel dos scripts do crédito (painel mensal, projeção de Higham, escolha da correção).
# Os scripts reincluem o módulo, o que só gera um aviso de redefinição.
include(joinpath(@__DIR__, "..", "aggregate_capital.jl"))
include(joinpath(@__DIR__, "..", "prepare_credit_panel_mensal.jl"))

@testset "Painel mensal e calibração da cópula" begin
    @testset "rótulo AAAA-MM e datas duplicadas" begin
        @test month_label("201712") == "2017-12"
        @test month_label("201201") == "2012-01"
        @test assert_unique_labels(["2017-01", "2017-02", "2017-03"])
        @test_throws ErrorException assert_unique_labels(["2017-01", "2017-02", "2017-01"])
        # quarter_label (painel trimestral) colapsa meses em Q4, por isso não serve para 12 arquivos por ano
        @test quarter_label("201710") == quarter_label("201711") == quarter_label("201712")
    end

    @testset "window_select em rótulos mensais e trimestrais" begin
        meses = ["2016-12", "2017-01", "2019-12", "2020-01"]
        @test window_select(meses, "2017-01", "2019-12") == [false, true, true, false]
        tri = ["2016Q4", "2017Q1", "2019Q4", "2020Q1"]
        @test window_select(tri, "2017Q1", "2019Q4") == [false, true, true, false]
    end

    @testset "Higham: correlação PD inalterada, indefinida vira PD com diagonal 1" begin
        rng = StableRNG(11)
        A = randn(rng, 30, 5); R = cor(A)
        H = nearest_corr_higham(R)
        @test maximum(abs.(H - R)) < 1e-6
        # τ de 4 observações para 6 variáveis: posto baixo, sin(πτ/2) indefinida
        X = randn(rng, 4, 6)
        T = Comonotonicidade.kendall_tau_matrix(X)
        Rraw = tau_to_raw_corr(T)
        Hh = nearest_corr_higham(Rraw)
        @test cholesky_ok(Hh)
        @test all(isapprox.(diag(Hh), 1.0; atol=1e-10))
        @test issymmetric(Hh)
    end

    @testset ":auto só corrige quando o Cholesky falha" begin
        rng = StableRNG(12)
        Xpd = randn(rng, 200, 4)
        Tpd = Comonotonicidade.kendall_tau_matrix(Xpd)
        @test cholesky_ok(tau_to_raw_corr(Tpd))
        @test tau_to_gaussian_corr(Tpd; metodo=:auto) == tau_to_raw_corr(Tpd)
        Xbad = randn(rng, 5, 9)
        Tbad = Comonotonicidade.kendall_tau_matrix(Xbad)
        if !cholesky_ok(tau_to_raw_corr(Tbad))
            @test tau_to_gaussian_corr(Tbad; metodo=:auto) == tau_to_gaussian_corr(Tbad; metodo=:higham)
            @test cholesky_ok(tau_to_gaussian_corr(Tbad; metodo=:auto))
        end
    end

    @testset "equicorrelação: τ médio e ρ=sin(πτ̄/2)" begin
        T = [1.0 0.2 0.4; 0.2 1.0 0.6; 0.4 0.6 1.0]
        E, tbar, rho = equicorr_from_tau(T)
        @test tbar ≈ 0.4
        @test rho ≈ sin(pi * 0.4 / 2)
        @test all(E[i, j] == rho for i in 1:3 for j in 1:3 if i != j)
        @test cholesky_ok(E)
    end
end
