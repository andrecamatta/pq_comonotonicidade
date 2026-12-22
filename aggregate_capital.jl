# aggregate_capital.jl
#
# Tradução das medidas de dependência em capital (ES/VaR a 99%) sobre
# distribuições CALIBRADAS: marginais ajustadas no NÍVEL da série completa de
# cada trilha (crédito, ações), combinadas com a estrutura de dependência
# estimada em cada janela a partir de dados ESTACIONÁRIOS (primeiras
# diferenças no crédito, retorno diário já estacionário nas ações), sob
# quatro hipóteses: independência (VaR e ES exatos, por inversão da função
# característica), dependência calibrada (simulação com semente fixa e
# erro-padrão reportado), comonotonicidade (VaR e ES exatos, por aditividade)
# e pior caso de VaR via rearrangement algorithm dado só as marginais.
#
# Teoria de referência (ARTZNER et al., 1999; EMBRECHTS; PUCCETTI;
# RÜSCHENDORF, 2013): VaR_α(S) ≤ ES_α(S) ≤ Σᵢ ES_α(Xᵢ) para qualquer soma S
# de marginais Xᵢ conhecidas. O pior VaR via rearrangement algorithm aproxima
# o teto dessa cadeia, Σᵢ ES_α(Xᵢ) = ES_α(Sᶜ) (a soma comonotônica), não um
# valor além dele.
#
# Limitações declaradas: (1) a "unidade de capital" da trilha de crédito é a
# soma NÃO PONDERADA das taxas de inadimplência setoriais, não uma soma de
# saldo em reais nem uma métrica ponderada por exposição. É uma grandeza
# relativa para comparar os quatro cenários entre si, não uma estimativa de
# capital regulatório. (2) A marginal Gama de cada setor de crédito é
# ajustada sobre o NÍVEL da taxa de inadimplência (54 trimestres, 2012-2025),
# uma série com tendência e quebras de regime, não estacionária; a marginal
# descreve a dispersão agregada da série, não uma distribuição estacionária
# "verdadeira" de um processo gerador único. (3) A tradução em capital por
# janela só é calculada quando a janela tem observações suficientes para
# calibrar uma matriz de correlação de d dimensões (d=19 para crédito, d=10
# para ações); para o crédito, isso exclui as duas janelas de estresse
# (2015-2016, n=8; 2020, n=4), calculadas só via medidas de dependência
# (dependence_credit.jl), não traduzidas em capital aqui.

using Printf, Random, Statistics, LinearAlgebra, Distributions
include("src/Comonotonicidade.jl")
using .Comonotonicidade

const OUT = joinpath(@__DIR__, "data", "output")
const NSIM = 2^30        # sorteios por matriz de correlação (cerca de 1 bilhão), erro-padrão na faixa de 1e-5 a 1e-4
const SEED = 20261102    # semente única, a mesma em todos os scripts (números aleatórios comuns)
const ALPHA = 0.99
const TDIST_NU = 5.0  # graus de liberdade da t de Student usada para a perda de retorno (cauda mais pesada que a Normal)

"Split de linha CSV que respeita campos entre aspas duplas (podem conter vírgulas)."
function split_csv_line(line::AbstractString)
    fields = String[]
    buf = IOBuffer()
    inquotes = false
    for c in line
        if c == '"'
            inquotes = !inquotes
        elseif c == ',' && !inquotes
            push!(fields, String(take!(buf)))
        else
            print(buf, c)
        end
    end
    push!(fields, String(take!(buf)))
    return fields
end

function load_credit()
    lines = readlines(joinpath(OUT, "scr_painel_setorial.csv"))
    rows = NamedTuple[]
    for l in lines[2:end]
        cols = split_csv_line(l)
        push!(rows, (trimestre = cols[1], cnae = cols[3], taxa = parse(Float64, cols[7])))
    end
    cnt = Dict{String,Int}()
    for r in rows; cnt[r.cnae] = get(cnt, r.cnae, 0) + 1; end
    tcount = length(unique(r.trimestre for r in rows))
    setores = sort([s for (s, c) in cnt if c == tcount])
    trimestres = sort(unique(r.trimestre for r in rows))  # AAAAQn ordena lexicograficamente
    idx = Dict(t => i for (i, t) in enumerate(trimestres))
    jdx = Dict(s => j for (j, s) in enumerate(setores))
    X = fill(NaN, length(trimestres), length(setores))
    for r in rows
        haskey(jdx, r.cnae) || continue
        X[idx[r.trimestre], jdx[r.cnae]] = r.taxa
    end
    return X, setores, trimestres
end

"""
Painel MENSAL de inadimplência (scr_painel_mensal.csv, rótulo AAAA-MM), nos
mesmos setores do painel trimestral. Erro se algum setor falta em algum mês.
"""
function load_credit_mensal(setores::Vector{String})
    lines = readlines(joinpath(OUT, "scr_painel_mensal.csv"))
    rows = NamedTuple[]
    for l in lines[2:end]
        cols = split_csv_line(l)
        push!(rows, (mes = cols[1], cnae = cols[2], taxa = parse(Float64, cols[6])))
    end
    meses = sort(unique(r.mes for r in rows))
    idx = Dict(t => i for (i, t) in enumerate(meses))
    jdx = Dict(s => j for (j, s) in enumerate(setores))
    X = fill(NaN, length(meses), length(setores))
    for r in rows
        haskey(jdx, r.cnae) || continue
        X[idx[r.mes], jdx[r.cnae]] = r.taxa
    end
    any(isnan, X) && error("painel mensal incompleto para os setores do painel trimestral")
    return X, meses
end

function load_b3()
    lines = readlines(joinpath(OUT, "b3_painel_setorial.csv"))
    rows = NamedTuple[]
    for l in lines[2:end]
        cols = split(l, ',')
        push!(rows, (data = parse(Int, cols[1]), setor = replace(cols[2], "\"" => ""), ret = parse(Float64, cols[3])))
    end
    datas = sort(unique(r.data for r in rows))
    setores = sort(unique(r.setor for r in rows))
    idx = Dict(d => i for (i, d) in enumerate(datas))
    jdx = Dict(s => j for (j, s) in enumerate(setores))
    X = fill(NaN, length(datas), length(setores))
    for r in rows
        X[idx[r.data], jdx[r.setor]] = r.ret
    end
    return X, setores, datas
end

"""
Projeta uma matriz simétrica para a matriz de correlação positiva semidefinida
mais próxima: clip de autovalores negativos, seguido de normalização
D^(-1/2) M D^(-1/2) para restaurar diagonal = 1. Sem a normalização, o clip de
autovalores por si só desloca a diagonal para fora de 1 (ex. 1,01 a 1,10 numa
matriz 19×19 quase indefinida), o que infla artificialmente a variância das
marginais quando a matriz é usada como correlação de uma cópula Gaussiana.
"""
function nearest_psd(M::AbstractMatrix{<:Real})
    S = Symmetric((M + M') / 2)
    F = eigen(S)
    vals = max.(F.values, 1e-8)
    Mpsd = Symmetric(F.vectors * Diagonal(vals) * F.vectors')
    d = sqrt.(diag(Mpsd))
    Dinv = Diagonal(1.0 ./ d)
    return Symmetric(Dinv * Mpsd * Dinv)
end

"""
Projeção de Higham (2002) para a matriz de correlação mais próxima (norma de
Frobenius), por projeções alternadas com a correção de Dykstra entre o cone
semidefinido positivo (piso `delta` nos autovalores, para a matriz ficar
estritamente positiva definida e admitir Cholesky na simulação) e o conjunto
de matrizes simétricas de diagonal 1.
"""
function nearest_corr_higham(A::AbstractMatrix{<:Real}; tol::Float64=1e-12, maxiter::Int=2000, delta::Float64=1e-8)
    d = size(A, 1)
    Y = Matrix{Float64}((A + A') / 2)
    dS = zeros(d, d)
    X = copy(Y)
    for _ in 1:maxiter
        R = Y - dS
        F = eigen(Symmetric(R))
        Xn = F.vectors * Diagonal(max.(F.values, delta)) * F.vectors'
        Xn = (Xn + Xn') / 2
        dS = Xn - R
        Yn = copy(Xn)
        for i in 1:d
            Yn[i, i] = 1.0
        end
        conv = norm(Yn - Y, Inf) / norm(Yn, Inf)
        Y = Yn
        X = Xn
        conv < tol && break
    end
    Dinv = Diagonal(1.0 ./ sqrt.(diag(X)))
    return Matrix(Symmetric(Dinv * X * Dinv))
end

"Verdadeiro se a matriz admite fatoração de Cholesky (positiva definida)."
function cholesky_ok(M::AbstractMatrix{<:Real})
    try
        cholesky(Symmetric(Matrix{Float64}(M))); return true
    catch
        return false
    end
end

"Matriz sin(πτ/2) com diagonal 1, SEM correção de positividade."
function tau_to_raw_corr(T::AbstractMatrix{<:Real})
    d = size(T, 1)
    return [i == j ? 1.0 : sin(pi * T[i, j] / 2) for i in 1:d, j in 1:d]
end

"Equicorrelação calibrada no τ médio: ρ = sin(π τ̄/2) em todos os pares (positiva definida por construção se ρ > -1/(d-1))."
function equicorr_from_tau(T::AbstractMatrix{<:Real})
    d = size(T, 1)
    tbar = sum(T[i, j] for i in 1:d for j in 1:d if i != j) / (d * (d - 1))
    rho = sin(pi * tbar / 2)
    return [i == j ? 1.0 : rho for i in 1:d, j in 1:d], tbar, rho
end

"""
Converte matriz de Kendall's tau em matriz de correlação de cópula Gaussiana (ρ=sin(πτ/2)),
corrigida para positiva definida. `metodo`: :higham (padrão, correlação mais próxima de
Higham), :auto (Higham só se a fatoração de Cholesky da matriz sin(πτ/2) falha; senão a
própria matriz) ou :clip (corte de autovalores com renormalização, o método usado numa
versão anterior deste código).
"""
function tau_to_gaussian_corr(T::AbstractMatrix{<:Real}; metodo::Symbol=:higham)
    R = tau_to_raw_corr(T)
    metodo == :clip && return Matrix(nearest_psd(R))
    metodo == :higham && return nearest_corr_higham(R)
    metodo == :auto && return cholesky_ok(R) ? R : nearest_corr_higham(R)
    error("metodo desconhecido: $metodo")
end

"Marginal de 'perda' por setor de crédito = taxa de inadimplência trimestral (NÍVEL), ajustada a uma Gama por método dos momentos na série completa."
function fit_marginals_credit(X::AbstractMatrix{<:Real})
    d = size(X, 2)
    marg = Vector{Gamma}(undef, d)
    for i in 1:d
        col = filter(!isnan, X[:, i])
        m, v = mean(col), var(col)
        theta = v / m
        k = m / theta
        marg[i] = Gamma(k, theta)
    end
    return marg
end

"Marginal de 'perda' por setor de ações = retorno diário negado, ajustada a uma t de Student de localização-escala (ν=5, cauda mais pesada que a Normal) por método dos momentos na série completa."
function fit_marginals_b3(X::AbstractMatrix{<:Real})
    d = size(X, 2)
    marg = Vector{Any}(undef, d)
    for i in 1:d
        perdas = filter(!isnan, -X[:, i])
        m, s = mean(perdas), std(perdas)
        scale = s * sqrt((TDIST_NU - 2) / TDIST_NU)
        marg[i] = m + scale * TDist(TDIST_NU)
    end
    return identity.(marg)
end

"Seleciona períodos rotulados AAAAQn ou AAAA-MM (a ordem lexicográfica é a cronológica)."
function window_select(periodos::Vector{String}, ini::String, fim::String)
    return [t >= ini && t <= fim for t in periodos]
end

"Grava uma lista de NamedTuples em data/output, com os nomes dos campos no cabeçalho e números no formato `fmt`."
function grava_csv(arquivo::AbstractString, linhas::Vector{<:NamedTuple})
    open(joinpath(OUT, arquivo), "w") do io
        println(io, join(keys(first(linhas)), ","))
        foreach(l -> println(io, join(fmt.(values(l)), ",")), linhas)
    end
    println("Resultados exportados em ", joinpath("data", "output", arquivo))
end

"""
    run_track(...)

`X_marg` fornece os dados para ajustar as marginais (nível). `X_corr` e
`periodos_corr` fornecem os dados ESTACIONÁRIOS (diferenças, no crédito; o
próprio retorno, nas ações) para calibrar a matriz de correlação por janela.
`min_n_capital` é o número mínimo de observações estacionárias exigido para
calcular a tradução em capital de uma janela (abaixo disso, a janela aparece
só nas medidas de dependência, não aqui).
"""
function run_track(nome_trilha::AbstractString, X_marg::Matrix{Float64}, X_corr::Matrix{Float64},
                    periodos_corr::Vector, janelas::Vector{<:Tuple}, fit_fun::Function, ra_N::Int;
                    min_n_capital::Int=8, psd::Symbol=:higham, write_csv::Bool=true)
    marg = fit_fun(X_marg)
    d = length(marg)
    @printf("\n=== %s (d=%d segmentos) ===\n", nome_trilha, d)

    # Independência e comonotonicidade exatas; o teto Σ ES99 fica na mesma base do RA (quantis exatos).
    es_indep = independent_var_es(marg, ALPHA)
    es_comon = comonotonic_var_es(marg, ALPHA)
    wv, Xra = rearrange_worst_var(marg, ALPHA, ra_N)
    wv <= sum(Xra) / ra_N <= es_comon.es || error("pior VaR acima do teto Σ ES99: base de cálculo inconsistente")

    @printf("Independência:         VaR99=%.6f  ES99=%.6f (exato)\n", es_indep.var, es_indep.es)
    @printf("Comonotonicidade:      VaR99=%.6f  ES99=%.6f (exato, = Σ ES99 marginal, teto teórico)\n", es_comon.var, es_comon.es)
    @printf("Pior caso de VaR (RA, N=%d): %.6f\n", ra_N, wv)
    @printf("  razão RA / VaR comonotônico = %.4f\n", wv / es_comon.var)
    @printf("  razão RA / ES comonotônico (teto teórico Σ ES99) = %.4f  (teoria: VaR(S) ≤ ES(S) ≤ Σ ES99, logo ≤ 1)\n",
            wv / es_comon.es)

    resultados = NamedTuple[]
    push!(resultados, (janela="independencia", n=NaN, var99=es_indep.var, es99=es_indep.es, ep_var99=0.0, ep_es99=0.0))
    push!(resultados, (janela="comonotonicidade", n=NaN, var99=es_comon.var, es99=es_comon.es, ep_var99=0.0, ep_es99=0.0))
    push!(resultados, (janela="pior_caso_RA", n=NaN, var99=wv, es99=NaN, ep_var99=0.0, ep_es99=NaN))

    # Matriz de correlação de cada janela e a equicorrelação calibrada no τ médio, simuladas
    # juntas com os mesmos sorteios, para que a diferença entre elas reflita só a matriz.
    calib = NamedTuple[]
    for (nome, ini, fim) in janelas
        sel = if periodos_corr isa Vector{String}
            window_select(periodos_corr, ini, fim)
        else
            [p >= ini && p <= fim for p in periodos_corr]
        end
        Xw_full = X_corr[sel, :]
        completos = [all(!isnan, Xw_full[i, :]) for i in 1:size(Xw_full, 1)]
        Xw = Xw_full[completos, :]
        n = size(Xw, 1)
        if n < min_n_capital
            @printf("%-22s n=%d (abaixo do mínimo de %d observações estacionárias para calibrar cópula de %d dimensões, não calculado aqui)\n",
                    nome, n, min_n_capital, d)
            continue
        end
        T = kendall_tau_matrix(Xw)
        Rraw = tau_to_raw_corr(T)
        lam_min = minimum(eigvals(Symmetric(Rraw)))
        chol_bruto = cholesky_ok(Rraw)
        corr = tau_to_gaussian_corr(T; metodo=psd)
        corrigida = psd == :higham || (psd == :auto && !chol_bruto)
        Eq, tbar, rho_eq = equicorr_from_tau(T)
        push!(calib, (; nome, n, tbar, rho_eq, lam_min, chol_bruto, corrigida, corr, Eq))
    end

    equi = NamedTuple[]
    diag = NamedTuple[]
    sims = gaussian_copula_var_es(marg, [M for c in calib for M in (c.corr, c.Eq)], ALPHA; nsim=NSIM, seed=SEED)
    amplitude = es_comon.es - es_indep.es
    for (i, c) in enumerate(calib)
        gc, eq = sims[2i-1], sims[2i]
        frac = (gc.es - es_indep.es) / amplitude
        @printf("%-22s n=%-4d VaR99=%.6f (ep %.1e)  ES99=%.6f (ep %.1e)  fração indep->comon em ES: %.4f\n",
                c.nome, c.n, gc.var, gc.ep_var, gc.es, gc.ep_es, frac)
        @printf("%-22s tau_medio=%.4f  menor autovalor sin(pi*tau/2)=%+.4f  Cholesky bruto=%s  correção=%s\n",
                "", c.tbar, c.lam_min, c.chol_bruto, c.corrigida ? "Higham" : "nenhuma")
        push!(resultados, (janela=c.nome, n=c.n, var99=gc.var, es99=gc.es, ep_var99=gc.ep_var, ep_es99=gc.ep_es))
        push!(equi, (janela=c.nome, n=c.n, tau_medio=c.tbar, rho=c.rho_eq, var99=eq.var, es99=eq.es, ep_var99=eq.ep_var, ep_es99=eq.ep_es))
        push!(diag, (janela=c.nome, n=c.n, tau_medio=c.tbar, menor_autovalor=c.lam_min, cholesky_bruto=c.chol_bruto,
                     correcao=c.corrigida ? "Higham" : "nenhuma", var99=gc.var, es99=gc.es, fracao=frac,
                     var99_equi=eq.var, es99_equi=eq.es, fracao_equi=(eq.es - es_indep.es) / amplitude))
    end

    if write_csv
        grava_csv("$(nome_trilha)_capital_agregado.csv", resultados)
        grava_csv("$(nome_trilha)_janelas_capital.csv", diag)
        grava_csv("$(nome_trilha)_capital_equicorrelacao.csv", equi)
    end
    return resultados
end

function main()
    Xc, setores_c, trimestres = load_credit()
    Xc_diff = first_differences(Xc)
    trimestres_diff = trimestres[2:end]

    # Crédito, dependência em diferenças MENSAIS (SCR.data é mensal). As marginais (Gama no
    # nível, 54 trimestres) e o horizonte do capital são os do painel trimestral. A hipótese
    # é que a dependência medida em variações mensais vale para o horizonte do capital, o
    # que ignora diferenças de dependência entre horizontes (efeito Epps e autocorrelação
    # das variações). O Cholesky de sin(πτ/2) é testado em cada janela e a projeção de
    # Higham só entra quando ele falha.
    Xm, meses = load_credit_mensal(setores_c)
    Xm_diff = first_differences(Xm)
    meses_diff = meses[2:end]
    janelas_mensal = [("calma_2017_2019", "2017-01", "2019-12"),
                      ("estresse_2015_2016", "2015-01", "2016-12"),
                      ("estresse_2020", "2020-01", "2020-12")]
    run_track("credito", Xc, Xm_diff, meses_diff, janelas_mensal, fit_marginals_credit, 4000; min_n_capital=12, psd=:auto)

    # Versão trimestral (fins de trimestre, diferenças não sobrepostas), mantida como sensibilidade.
    janelas_credito = [("calma_2017_2019", "2017Q1", "2019Q4"),
                        ("estresse_2015_2016", "2015Q1", "2016Q4"),
                        ("estresse_2020", "2020Q1", "2020Q4")]
    run_track("credito_trimestral", Xc, Xc_diff, trimestres_diff, janelas_credito, fit_marginals_credit, 4000; min_n_capital=12)

    Xb, setores_b, datas = load_b3()
    janelas_b3 = [("calma_2017_2019", 20170101, 20191231),
                  ("estresse_2015_2016", 20150101, 20161231),
                  ("estresse_2020", 20200101, 20201231)]
    run_track("b3", Xb, Xb, datas, janelas_b3, fit_marginals_b3, 4000; min_n_capital=30, psd=:auto)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
