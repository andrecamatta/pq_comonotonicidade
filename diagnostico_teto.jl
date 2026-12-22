# diagnostico_teto.jl
#
# Relação entre o pior VaR do rearrangement algorithm (RA) e o teto Σ ES99 nas
# marginais dos dois painéis. Separa três fontes de diferença numérica:
#   1. erro amostral do teto quando estimado por simulação (REPS réplicas de NSIM_TETO sorteios,
#      o tamanho usado até dez/2026);
#   2. discretização da cauda em N pontos (média da matriz contra Σ ES exato);
#   3. folga do próprio rearranjo (mínimo das somas de linha contra a média da matriz).
#
# Saída: data/output/teto_pior_var.csv e na tela.
include(joinpath(@__DIR__, "aggregate_capital.jl"))
using StableRNGs

const REPS = 400
const NSIM_TETO = 300_000

"Réplicas do ES simulado da soma comonotônica. Só os sorteios da cauda importam; a soma dos quantis é interpolada em grade fina de -log10(1-u)."
function es_mc_replicas(marg, alpha)
    lo, hi, m = 1.9, 10.0, 20_000
    x = range(lo, hi, length=m + 1)
    s = [sum(cquantile(d, 10.0^(-xi)) for d in marg) for xi in x]
    f(v) = (y = (-log10(v) - lo) / (hi - lo) * m; i = clamp(floor(Int, y), 0, m - 1); s[i+1] + (y - i) * (s[i+2] - s[i+1]))
    k = round(Int, NSIM_TETO * (1 - alpha))
    return [mean(f.(partialsort!(rand(StableRNG(semente_bloco(SEED, r)), NSIM_TETO), 1:k))) for r in 1:REPS]  # v = 1-u, os k menores
end

function main_teto()
    Xc, _, _ = load_credit(); Xb, _, _ = load_b3()
    open(joinpath(OUT, "teto_pior_var.csv"), "w") do io
        println(io, "trilha,N,pior_var_ra,media_matriz,soma_es_exata,desvio_ra_pct,erro_discretizacao_pct,folga_rearranjo_pct,soma_es_mc_media,soma_es_mc_dp,prob_mc_abaixo_ra")
        for (nome, marg) in (("credito", fit_marginals_credit(Xc)), ("b3", fit_marginals_b3(Xb)))
            teto = comonotonic_var_es(marg, ALPHA).es
            mc = es_mc_replicas(marg, ALPHA)
            @printf("%s: Σ ES exata=%.6f  simulada (%d réplicas de %d): média=%.6f dp=%.6f\n", nome, teto, REPS, NSIM_TETO, mean(mc), std(mc))
            for N in (500, 1000, 2000, 4000, 8000)
                wv, X = rearrange_worst_var(marg, ALPHA, N)
                mm = sum(X) / N
                p = count(<(wv), mc) / REPS
                @printf("  N=%-5d RA=%.6f média da matriz=%.6f  RA/teto-1=%+.3f%%  P(teto simulado < RA)=%.2f\n", N, wv, mm, 100(wv / teto - 1), p)
                println(io, join(fmt.([nome, N, wv, mm, teto, 100(wv / teto - 1), 100(mm / teto - 1), 100(wv - mm) / teto, mean(mc), std(mc), p]), ","))
            end
        end
    end
end

main_teto()
