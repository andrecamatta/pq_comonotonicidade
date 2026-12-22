# dependence_credit.jl
#
# Mede a dependência entre setores de crédito (SCR.data) por janela
# (estresse 2015-2016, estresse 2020, calma 2017-2019, série completa),
# em primeiras diferenças MENSAIS do SCR.data (padrão, `CREDITO_FREQ=mensal`,
# painel scr_painel_mensal.csv) ou trimestrais de fim de trimestre
# (`CREDITO_FREQ=trimestral`, painel scr_painel_setorial.csv, saídas com
# prefixo credito_trimestral_), com Kendall's tau médio, a medida de dependência ρ_c
# (DHAENE; LINDERS; SCHOUTENS; VYNCKE, 2014) e, na série completa, a
# dependência de cauda empírica, com intervalos de confiança por bootstrap
# em bloco temporal.
#
# Transformação para estacionariedade: a taxa de inadimplência setorial tem
# NÍVEL com tendência comum entre setores (ex. queda conjunta em 2020), o que
# infla qualquer medida de dependência calculada sobre o nível em vez da
# variação período a período. Todas as medidas de dependência deste script
# são calculadas em primeiras diferenças (Δtaxa_t = taxa_t - taxa_{t-1}),
# não no nível. Declara o número de observações de cada janela ao lado de
# cada estimativa, e suprime bootstrap quando a janela não comporta
# inferência (menos de 2 blocos de um ano).

using Printf, Random, Statistics
include("src/Comonotonicidade.jl")
using .Comonotonicidade

const OUT = joinpath(@__DIR__, "data", "output")
const SEED = 20261102   # cada réplica do bootstrap deriva a sua semente desta
const NBOOT = 20_000
const FREQ = get(ENV, "CREDITO_FREQ", "mensal")
FREQ in ("mensal", "trimestral") || error("CREDITO_FREQ deve ser mensal ou trimestral")
const MENSAL = FREQ == "mensal"
const BLOCK_LEN = MENSAL ? 12 : 4   # um ano de observações (12 meses ou 4 trimestres), fixo em todas as janelas
const MIN_N_BOOTSTRAP = 2 * BLOCK_LEN  # abaixo de 2 blocos (8 trimestres ou 24 meses), o bootstrap em bloco não é informativo
const PREFIXO = MENSAL ? "credito_" : "credito_trimestral_"
const UNIDADE = MENSAL ? "meses" : "trimestres"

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

function load_panel(path::AbstractString)
    lines = readlines(path)
    rows = NamedTuple[]
    for l in lines[2:end]
        cols = split_csv_line(l)
        if MENSAL
            push!(rows, (trimestre = cols[1], cnae = cols[2], taxa = parse(Float64, cols[6])))
        else
            push!(rows, (trimestre = cols[1], cnae = cols[3], taxa = parse(Float64, cols[7])))
        end
    end
    return rows
end

"Pivota para matriz trimestre x setor (só setores balanceados em todos os trimestres do painel completo)."
function pivot_matrix(rows, trimestres::AbstractVector, setores::AbstractVector)
    idx = Dict(t => i for (i, t) in enumerate(trimestres))
    jdx = Dict(s => j for (j, s) in enumerate(setores))
    X = fill(NaN, length(trimestres), length(setores))
    for r in rows
        haskey(idx, r.trimestre) || continue
        haskey(jdx, r.cnae) || continue
        X[idx[r.trimestre], jdx[r.cnae]] = r.taxa
    end
    return X
end

# Rótulos AAAAQn e AAAA-MM ordenam cronologicamente em ordem lexicográfica.
quarter_sort_key(q::AbstractString) = q

function main()
    rows = load_panel(joinpath(OUT, MENSAL ? "scr_painel_mensal.csv" : "scr_painel_setorial.csv"))
    trimestres = sort(unique(r.trimestre for r in rows); by=quarter_sort_key)
    cnae_count = Dict{String,Int}()
    for r in rows
        cnae_count[r.cnae] = get(cnae_count, r.cnae, 0) + 1
    end
    setores = sort([s for (s, c) in cnae_count if c == length(trimestres)])
    @printf("Painel (%s): %d períodos, %d setores balanceados\n\n", FREQ, length(trimestres), length(setores))

    Xniv = pivot_matrix(rows, trimestres, setores)
    @assert all(!isnan, Xniv) "painel balanceado deveria estar completo"

    # Primeiras diferenças, rotuladas pelo trimestre em que a diferença TERMINA
    # (Δ em "2015Q1" = taxa(2015Q1) - taxa(2014Q4)), preservando o painel
    # balanceado de setores.
    Xdiff = first_differences(Xniv)
    trimestres_diff = trimestres[2:end]
    @printf("Painel em primeiras diferenças: %d observações (%s a %s)\n\n",
            length(trimestres_diff), trimestres_diff[1], trimestres_diff[end])

    janelas = MENSAL ? [
        ("serie_completa", trimestres_diff[1], trimestres_diff[end]),
        ("calma_2017_2019", "2017-01", "2019-12"),
        ("estresse_2015_2016", "2015-01", "2016-12"),
        ("estresse_2020", "2020-01", "2020-12"),
    ] : [
        ("serie_completa", trimestres_diff[1], trimestres_diff[end]),
        ("calma_2017_2019", "2017Q1", "2019Q4"),
        ("estresse_2015_2016", "2015Q1", "2016Q4"),
        ("estresse_2020", "2020Q1", "2020Q4"),
    ]

    resultados = NamedTuple[]
    for (nome, ini, fim) in janelas
        sel = [quarter_sort_key(t) >= quarter_sort_key(ini) && quarter_sort_key(t) <= quarter_sort_key(fim)
               for t in trimestres_diff]
        Xw = Xdiff[sel, :]
        n = size(Xw, 1)
        tau = mean_kendall_tau(Xw)
        kappa = comonotonicity_coefficient(Xw)
        @printf("%-22s  n_diferencas=%2d  [%s a %s]\n", nome, n, ini, fim)
        if n >= MIN_N_BOOTSTRAP
            boot_tau = block_bootstrap_ci(Xw, mean_kendall_tau; nboot=NBOOT, block_len=BLOCK_LEN, seed=SEED)
            boot_kappa = block_bootstrap_ci(Xw, comonotonicity_coefficient; nboot=NBOOT, block_len=BLOCK_LEN, seed=SEED)
            @printf("  tau médio = %.4f  IC90%% [%.4f, %.4f] (ep %.1e, %.1e)  (bloco=%d %s)\n",
                    tau, boot_tau.ic_lo, boot_tau.ic_hi, boot_tau.ep_lo, boot_tau.ep_hi, BLOCK_LEN, UNIDADE)
            @printf("  rho_c     = %.4f  IC90%% [%.4f, %.4f] (ep %.1e, %.1e)  (bloco=%d %s)\n",
                    kappa, boot_kappa.ic_lo, boot_kappa.ic_hi, boot_kappa.ep_lo, boot_kappa.ep_hi, BLOCK_LEN, UNIDADE)
            push!(resultados, (janela=nome, n=n, ini=ini, fim=fim, tau=tau,
                                tau_lo=boot_tau.ic_lo, tau_hi=boot_tau.ic_hi,
                                kappa=kappa, kappa_lo=boot_kappa.ic_lo, kappa_hi=boot_kappa.ic_hi,
                                bloco=BLOCK_LEN))
        else
            @printf("  tau médio = %.4f  (n=%d < %d, inferência por bootstrap não reportada)\n", tau, n, MIN_N_BOOTSTRAP)
            @printf("  rho_c     = %.4f  (n=%d < %d, inferência por bootstrap não reportada)\n", kappa, n, MIN_N_BOOTSTRAP)
            push!(resultados, (janela=nome, n=n, ini=ini, fim=fim, tau=tau,
                                tau_lo=NaN, tau_hi=NaN, kappa=kappa, kappa_lo=NaN, kappa_hi=NaN,
                                bloco=0))
        end
        println()
    end

    outpath = joinpath(OUT, PREFIXO * "dependencia_janelas.csv")
    open(outpath, "w") do io
        println(io, "janela,n_diferencas,inicio,fim,tau_medio,tau_ic90_lo,tau_ic90_hi,rho_c,rho_c_ic90_lo,rho_c_ic90_hi,bloco")
        for r in resultados
            println(io, join(fmt.([r.janela, r.n, r.ini, r.fim, r.tau, r.tau_lo, r.tau_hi, r.kappa, r.kappa_lo, r.kappa_hi, r.bloco]), ","))
        end
    end
    @printf("Resultados exportados em %s\n", outpath)

    # Dependência de cauda empírica, só na série completa (única janela com n suficiente),
    # comparada com a cauda implícita de uma cópula Gaussiana calibrada no mesmo tau médio
    # e com a referência teórica de independência (= 1-q, exatamente, para marginais contínuas).
    td = mean_tail_dependence(Xdiff; q=0.8)
    tau_full = mean_kendall_tau(Xdiff)
    gc = gaussian_copula_tail_dependence(tau_full, 0.8)
    lambda_indep = 1 - 0.8
    @printf("\nDependência de cauda (série completa, limiar q=0.8, %d pares de setores):\n", td.n_pairs)
    @printf("  empírica:              lambda_U = %.4f  lambda_L = %.4f\n", td.lambda_u, td.lambda_l)
    @printf("  cópula Gaussiana (τ=%.4f): lambda_U = %.4f  lambda_L = %.4f\n", tau_full, gc.lambda_u, gc.lambda_l)
    @printf("  independência (referência teórica, 1-q): lambda = %.4f\n", lambda_indep)
    open(joinpath(OUT, PREFIXO * "dependencia_cauda.csv"), "w") do io
        println(io, "janela,q,lambda_u,lambda_l,n_pares,lambda_u_copula_gaussiana,lambda_l_copula_gaussiana,lambda_independencia")
        println(io, join(fmt.(["serie_completa", 0.8, td.lambda_u, td.lambda_l, td.n_pairs, gc.lambda_u, gc.lambda_l, lambda_indep]), ","))
    end

    # Matriz de Kendall's tau da série completa (em diferenças), para referência de dispersão par a par
    T = kendall_tau_matrix(Xdiff)
    offdiag = [T[i,j] for i in 1:size(T,1) for j in 1:size(T,1) if i != j]
    @printf("\nMatriz de tau em diferenças (série completa): min=%.3f, mediana=%.3f, max=%.3f\n",
            minimum(offdiag), median(offdiag), maximum(offdiag))
end

main()
