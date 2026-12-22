# Comonotonicidade.jl
#
# Módulo numérico central da Parte 4 da série: agregação de risco entre
# segmentos (setores de crédito, grupos de ações) sob diferentes hipóteses de
# dependência, e o pior caso de VaR via rearrangement algorithm.
#
# Referências: DHAENE et al. (2002); DHAENE, LINDERS, SCHOUTENS, VYNCKE
# (2014); EMBRECHTS, PUCCETTI, RÜSCHENDORF (2013); PUCCETTI, RÜSCHENDORF
# (2012).

module Comonotonicidade

using Statistics
using StatsBase
using Random
using Distributions
using LinearAlgebra
using StableRNGs
using Printf

export kendall_tau_matrix, mean_kendall_tau, comonotonicity_coefficient,
       comonotonic_rearrangement, comonotonic_sum_sample, independent_sum_sample,
       independent_var_es, gaussian_copula_var_es, rearrange_worst_var, semente_bloco, fmt, es_var, block_bootstrap_ci,
       first_differences, empirical_tail_dependence, mean_tail_dependence,
       gaussian_copula_tail_dependence, expected_shortfall, comonotonic_var_es

# -----------------------------------------------------------------------
# Medidas de dependência
# -----------------------------------------------------------------------

"Matriz de Kendall's tau par a par entre colunas de X (observações nas linhas, segmentos nas colunas)."
function kendall_tau_matrix(X::AbstractMatrix{<:Real})
    n, d = size(X)
    T = Matrix{Float64}(I, d, d)
    for i in 1:d, j in (i+1):d
        t = corkendall(X[:, i], X[:, j])
        T[i, j] = t
        T[j, i] = t
    end
    return T
end

"Média das entradas fora da diagonal da matriz de Kendall's tau (dependência média par a par)."
function mean_kendall_tau(X::AbstractMatrix{<:Real})
    T = kendall_tau_matrix(X)
    d = size(T, 1)
    d < 2 && return NaN
    s = 0.0
    n = 0
    for i in 1:d, j in (i+1):d
        s += T[i, j]
        n += 1
    end
    return s / n
end

"""
    comonotonic_rearrangement(X)

Rearranjo comonotônico empírico de X: cada coluna é ordenada de forma
ascendente, independentemente das demais, e as colunas ordenadas são
realinhadas pela mesma posição de linha. Essa é a construção empírica padrão
da cópula comonotônica a partir de observações (cada marginal aplicada ao
mesmo "ranking" U), usada para obter Var(Sᶜ) sem assumir correlação linear
perfeita entre pares.
"""
function comonotonic_rearrangement(X::AbstractMatrix{<:Real})
    n, d = size(X)
    Xc = similar(X)
    for i in 1:d
        Xc[:, i] = sort(X[:, i])
    end
    return Xc
end

"""
    comonotonicity_coefficient(X)

Medida de dependência ρ_c(X) de DHAENE, LINDERS, SCHOUTENS e VYNCKE (2014):
ρ_c = (Var(S) - ΣVar(Xᵢ)) / (Var(Sᶜ) - ΣVar(Xᵢ)), com S = ΣXᵢ e Sᶜ a soma
comonotônica das MESMAS observações empíricas, construída ordenando cada
coluna de forma ascendente e somando linha a linha (`comonotonic_rearrangement`).
Diferente de aproximar Var(Sᶜ) por (Σσᵢ)², que só é exato quando a correlação
par a par sob comonotonicidade é exatamente 1 (caso de marginais ligadas por
transformação linear), Var(Sᶜ) aqui é calculado diretamente do rearranjo, válido
para marginais heterogêneas e não linearmente relacionadas.

ρ_c=1 corresponde à soma já estar no rearranjo comonotônico (dependência
máxima compatível com as marginais observadas). ρ_c=0 corresponde a
covariância par a par nula em média, NÃO a independência (covariância nula
não implica independência fora do caso Gaussiano). ρ_c pode ser negativo,
quando a estrutura de dependência observada é, em média, negativamente
correlacionada.
"""
function comonotonicity_coefficient(X::AbstractMatrix{<:Real})
    n, d = size(X)
    S = sum(X, dims=2)[:, 1]
    var_S = var(S)
    sigmas = [std(X[:, i]) for i in 1:d]
    soma_var = sum(sigmas .^ 2)
    Xc = comonotonic_rearrangement(X)
    Sc = sum(Xc, dims=2)[:, 1]
    var_Sc = var(Sc)
    denom = var_Sc - soma_var
    denom <= 0 && return NaN
    return (var_S - soma_var) / denom
end

# -----------------------------------------------------------------------
# Transformação para estacionariedade e dependência de cauda
# -----------------------------------------------------------------------

"Primeiras diferenças por coluna (Δxₜ = xₜ - xₜ₋₁), uma linha a menos que X."
function first_differences(X::AbstractMatrix{<:Real})
    n, d = size(X)
    n < 2 && return X[1:0, :]
    return X[2:end, :] .- X[1:end-1, :]
end

"""
    empirical_tail_dependence(x, y; q=0.9)

Coeficientes empíricos de dependência de cauda superior (λ_U) e inferior
(λ_L) entre duas séries, por contagem de postos (NELSEN; SCHMIDT), no
limiar de quantil `q` (cauda superior) e `1-q` (cauda inferior).
λ_U = P(postoY > nq | postoX > nq), estimado por contagem direta.
"""
function empirical_tail_dependence(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; q::Real=0.9)
    n = length(x)
    rx = StatsBase.ordinalrank(x)
    ry = StatsBase.ordinalrank(y)
    thresh_hi = q * n
    thresh_lo = (1 - q) * n
    nx_hi = count(>(thresh_hi), rx)
    nx_lo = count(<=(thresh_lo), rx)
    lambda_u = nx_hi == 0 ? NaN : count(i -> rx[i] > thresh_hi && ry[i] > thresh_hi, 1:n) / nx_hi
    lambda_l = nx_lo == 0 ? NaN : count(i -> rx[i] <= thresh_lo && ry[i] <= thresh_lo, 1:n) / nx_lo
    return (lambda_u=lambda_u, lambda_l=lambda_l)
end

"Média par a par de λ_U e λ_L entre todas as colunas de X (observações nas linhas)."
function mean_tail_dependence(X::AbstractMatrix{<:Real}; q::Real=0.9)
    n, d = size(X)
    us = Float64[]
    ls = Float64[]
    for i in 1:d, j in (i+1):d
        r = empirical_tail_dependence(X[:, i], X[:, j]; q=q)
        isnan(r.lambda_u) || push!(us, r.lambda_u)
        isnan(r.lambda_l) || push!(ls, r.lambda_l)
    end
    return (lambda_u=mean(us), lambda_l=mean(ls), n_pairs=length(us))
end

"""
    gaussian_copula_tail_dependence(tau, q)

λ = P(V > q | U > q) exato de uma cópula Gaussiana bivariada com correlação
ρ = sin(πτ/2), a mesma medida que `empirical_tail_dependence` estima nos dados.
Pela identidade de Plackett, com h = Φ⁻¹(q),
P(U > q, V > q) = (1-q)² + (1/2π) ∫₀^{πτ/2} exp(-h² / (1 + sin θ)) dθ,
integrada por Simpson. A cópula é simétrica e λ_U = λ_L.
"""
function gaussian_copula_tail_dependence(tau::Real, q::Real; n::Int=2000)
    h2 = quantile(Normal(), q)^2
    f(th) = exp(-h2 / (1 + sin(th)))
    w = (pi * tau / 2) / n
    s = f(0.0) + f(n * w) + 4 * sum(f(k * w) for k in 1:2:n-1) + 2 * sum(f(k * w) for k in 2:2:n-2)
    lambda = ((1 - q)^2 + s * w / 3 / (2pi)) / (1 - q)
    return (lambda_u=lambda, lambda_l=lambda)
end

# -----------------------------------------------------------------------
# Números aleatórios reproduzíveis
# -----------------------------------------------------------------------

"""
    semente_bloco(seed, b)

Semente do bloco `b`, por SplitMix64. Cada bloco de simulação (ou réplica de
bootstrap) abre um `StableRNG` próprio, e o resultado não depende do número de
threads nem da ordem de execução. A mistura é necessária porque o StableRNG é um
gerador multiplicativo, e sementes consecutivas dão sequências linearmente
dependentes entre si.
"""
function semente_bloco(seed::Integer, b::Integer)
    z = (seed % UInt64) + 0x9e3779b97f4a7c15 * ((b + 1) % UInt64)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

"Formato dos números nos CSVs: 6 casas decimais, abaixo das quais ficam só o erro de simulação e o último bit do BLAS."
fmt(x::AbstractFloat) = isnan(x) ? "NaN" : replace(@sprintf("%.6f", x), r"^-(0\.0+)$" => s"\1")
fmt(x) = string(x)

# -----------------------------------------------------------------------
# Distribuição da soma sob diferentes hipóteses de dependência
# -----------------------------------------------------------------------

"Amostra da soma sob independência, por inversão da uniforme. Só para conferência de `independent_var_es`."
function independent_sum_sample(marginais::Vector{<:UnivariateDistribution}, nsim::Int; rng)
    S = zeros(nsim)
    for m in marginais
        S .+= quantile.(m, rand(rng, nsim))
    end
    return S
end

"""
    comonotonic_sum_sample(marginais, nsim; rng)

Amostra da soma comonotônica: um único U~Unif(0,1) é aplicado à inversa de cada
marginal, S^c(U) = Σ Fᵢ⁻¹(U). Só para conferência de `comonotonic_var_es`.
"""
function comonotonic_sum_sample(marginais::Vector{<:UnivariateDistribution}, nsim::Int; rng)
    U = rand(rng, nsim)
    S = zeros(nsim)
    for m in marginais
        S .+= quantile.(m, U)
    end
    return S
end

"Função característica φ(t) = E[exp(itX)] das marginais usadas: Gama, t de Student com ν = 5 e localização-escala."
funcao_caracteristica(g::Gamma, t::Real) = ((k, theta) = params(g); exp(-k * log(complex(1.0, -theta * t))))
function funcao_caracteristica(d::TDist, t::Real)
    dof(d) == 5 || error("função característica implementada só para ν = 5")
    a = sqrt(5.0) * abs(t)
    return complex(exp(-a) * (1 + a + a^2 / 3))
end
funcao_caracteristica(a::Distributions.AffineDistribution, t::Real) = cis(a.μ * t) * funcao_caracteristica(a.ρ, a.σ * t)

"""
    independent_var_es(marginais, alpha; faixa=2000)

VaR e ES da soma de marginais INDEPENDENTES, sem simulação, pela inversão da
função característica φ da soma (o produto das marginais). Com tₙ = (n+½)h,
  P(S ≤ q) = ½ - (1/π) Σₙ h Im(e^{-i tₙ q} φ(tₙ)) / tₙ
  E|S - q| = π/h - (2/π) Σₙ h Re(e^{-i tₙ q} φ(tₙ)) / tₙ²
e ES = q + E(S-q)⁺ / (1-α), com E(S-q)⁺ = (E|S-q| + E[S] - q)/2. As duas séries
são exatas quando |S - q| < π/h. O erro vem só da massa além de `faixa` desvios-padrão.
"""
function independent_var_es(marginais::Vector{<:UnivariateDistribution}, alpha::Real; faixa::Real=2000)
    mu, sd = sum(mean, marginais), sqrt(sum(var, marginais))
    h = pi / (faixa * sd)
    ts, phis = Float64[], ComplexF64[]
    for n in 0:10_000_000
        t = (n + 0.5) * h
        p = prod(funcao_caracteristica(m, t) for m in marginais)
        abs(p) < 1e-18 && break
        push!(ts, t); push!(phis, p)
    end
    cdf_soma(q) = 0.5 - h / pi * sum(imag(cis(-t * q) * p) / t for (t, p) in zip(ts, phis))
    lo, hi = mu, mu + 50sd
    for _ in 1:80
        m = (lo + hi) / 2
        cdf_soma(m) < alpha ? (lo = m) : (hi = m)
    end
    q = (lo + hi) / 2
    desvio = pi / h - 2h / pi * sum(real(cis(-t * q) * p) / t^2 for (t, p) in zip(ts, phis))
    return (var=q, es=q + (desvio + mu - q) / 2 / (1 - alpha))
end

const Z_MAX = 8.5
const Z_POR_UNIDADE = 1024

"Tabela de F⁻¹(Φ(z)) em grade uniforme de z ∈ [-8,5; 8,5], interpolada linearmente na simulação (erro abaixo de 1e-6 da escala da marginal na região que define o VaR)."
function tabela_quantil(m::UnivariateDistribution)
    zs = range(-Z_MAX, Z_MAX; length=Int(2Z_MAX * Z_POR_UNIDADE) + 1)
    return [z <= 0 ? quantile(m, cdf(Normal(), z)) : cquantile(m, ccdf(Normal(), z)) for z in zs]
end

"y = Σⱼ≤ᵢ L[i,j] Z[:,j], quatro colunas por passada. Operação elemento a elemento, com o mesmo resultado em qualquer largura de SIMD."
function combina!(y, Z, L, i::Int)
    B = length(y)
    fill!(y, 0.0)
    j = 1
    while j + 3 <= i
        l1, l2, l3, l4 = L[i, j], L[i, j+1], L[i, j+2], L[i, j+3]
        @inbounds @simd ivdep for b in 1:B
            y[b] = (((y[b] + l1 * Z[b, j]) + l2 * Z[b, j+1]) + l3 * Z[b, j+2]) + l4 * Z[b, j+3]
        end
        j += 4
    end
    for m in j:i
        l = L[i, m]
        @inbounds @simd ivdep for b in 1:B
            y[b] += l * Z[b, m]
        end
    end
    return y
end

"S += F⁻¹(Φ(y)), por interpolação linear na tabela da marginal."
function interpola_soma!(S, tab, y)
    cmax = Int32(length(tab) - 2)
    @inbounds @simd ivdep for b in 1:length(y)
        z = y[b]
        z = ifelse(z < -Z_MAX, -Z_MAX, z)
        z = ifelse(z > Z_MAX, Z_MAX, z)
        x = (z + Z_MAX) * Z_POR_UNIDADE
        c = unsafe_trunc(Int32, x)
        c = ifelse(c > cmax, cmax, c)
        t0, t1 = tab[c+1], tab[c+2]
        S[b] += t0 + (x - c) * (t1 - t0)
    end
    return S
end

"Um bloco de `n` sorteios com semente própria. Para cada matriz k, guarda em `saida[k]` as somas acima de `lim[k]`."
function bloco_copula!(saida, tabs, Ls, lim, n::Int, seed::UInt64)
    B, d = 4096, length(tabs)
    rng = StableRNG(seed)
    Z = Matrix{Float64}(undef, B, d)
    y, S = zeros(B), zeros(B)
    for _ in 1:(n ÷ B)
        randn!(rng, Z)
        for (k, L) in enumerate(Ls)
            fill!(S, 0.0)
            for i in 1:d
                combina!(y, Z, L, i)
                interpola_soma!(S, tabs[i], y)
            end
            for s in S
                s > lim[k] && push!(saida[k], s)
            end
        end
    end
    return saida
end

"""
    gaussian_copula_var_es(marginais, correls, alpha; nsim, seed)

VaR_α e ES_α da soma sob cópula Gaussiana, por simulação, para cada matriz de
correlação positiva definida em `correls`, todas com os mesmos sorteios (números
aleatórios comuns). Aproximação paramétrica para "dependência calibrada", não o
pior caso teórico.

Os `nsim` sorteios (múltiplo de 2^20) são divididos em blocos com semente própria
(`semente_bloco`), distribuídos entre as threads. Só as somas da cauda ficam na
memória. Devolve, por matriz, `var`, `es` e os erros-padrão `ep_var` (intervalo
binomial das estatísticas de ordem) e `ep_es` (desvio de (S-VaR)⁺ sobre (1-α)√n).
"""
function gaussian_copula_var_es(marginais::Vector{<:UnivariateDistribution}, correls::Vector{<:AbstractMatrix{<:Real}},
                                alpha::Real; nsim::Int, seed::Integer)
    TB = 2^20
    nsim % TB == 0 || error("nsim deve ser múltiplo de 2^20")
    tabs = [tabela_quantil(m) for m in marginais]
    Ls = [Matrix(cholesky(Symmetric(Matrix{Float64}(C))).L) for C in correls]
    K = length(Ls)
    # Bloco piloto (índice 0) fixa o limiar a partir do qual as somas são guardadas
    piloto = bloco_copula!([Float64[] for _ in 1:K], tabs, Ls, fill(-Inf, K), TB, semente_bloco(seed, 0))
    lim = [quantile(p, 1 - 1.1 * (1 - alpha)) for p in piloto]
    nb = nsim ÷ TB
    partes = Vector{Vector{Vector{Float64}}}(undef, nb)
    Threads.@threads for b in 1:nb
        partes[b] = bloco_copula!([Float64[] for _ in 1:K], tabs, Ls, lim, TB, semente_bloco(seed, b))
    end
    k = round(Int, nsim * (1 - alpha))
    dk = round(Int, sqrt(nsim * alpha * (1 - alpha)))
    return map(1:K) do m
        cauda = sort!(reduce(vcat, [p[m] for p in partes]); rev=true)
        length(cauda) > k + dk + 1 || error("limiar do piloto alto demais")
        v = cauda[k+1]
        exc = @view(cauda[1:k]) .- v
        media = sum(exc) / nsim
        ep = sqrt(sum(abs2, exc) / nsim - media^2) / sqrt(nsim) / (1 - alpha)
        (var=v, es=v + sum(exc) / k, ep_var=(cauda[k+1-dk] - cauda[k+1+dk]) / 2, ep_es=ep)
    end
end

"""
    rearrange_worst_var(marginais, alpha, N; maxiter=200)

Aproxima o pior caso (maior) de VaR_α(S) sob só as marginais conhecidas, via
rearrangement algorithm (PUCCETTI; RÜSCHENDORF, 2012; EMBRECHTS; PUCCETTI;
RÜSCHENDORF, 2013). Discretiza a região de cauda (α, 1) de cada marginal em N
pontos, e rearranja iterativamente cada coluna da matriz N×d para minimizar a
variância da soma das linhas (tornando-as o mais homogêneas possível, no
espírito de "complete mixability"). O pior VaR estimado é o MÍNIMO das somas
de linha da matriz rearranjada ao final.

O mínimo das somas de linha nunca supera a média delas, que é a soma das médias
das colunas (o rearranjo não muda as colunas). Com quantil convexo na cauda, a
média dos pontos médios de cada coluna fica abaixo de ES_α(Xᵢ), logo o resultado
fica abaixo de Σᵢ ES_α(Xᵢ) exato (`comonotonic_var_es`) para qualquer N.

Sem prova formal de convergência (heurística numérica, não garantida; ver
nota do próprio algoritmo em EMBRECHTS; PUCCETTI; RÜSCHENDORF). Retorna
(pior_var, matriz_rearranjada).
"""
function rearrange_worst_var(marginais::Vector{<:UnivariateDistribution}, alpha::Real, N::Int; maxiter::Int=200)
    d = length(marginais)
    X = Matrix{Float64}(undef, N, d)
    for i in 1:d
        p = [alpha + (k - 0.5) / N * (1 - alpha) for k in 1:N]
        X[:, i] = quantile.(marginais[i], p)
    end
    for it in 1:maxiter
        changed = false
        for j in 1:d
            others = sum(X[:, setdiff(1:d, j)], dims=2)[:, 1]
            order_desc = sortperm(others, rev=true)
            col_sorted_asc = sort(X[:, j])
            newcol = similar(X[:, j])
            newcol[order_desc] .= col_sorted_asc
            if !isapprox(newcol, X[:, j]; atol=1e-12)
                changed = true
            end
            X[:, j] = newcol
        end
        changed || break
    end
    rowsums = sum(X, dims=2)[:, 1]
    return minimum(rowsums), X
end

# -----------------------------------------------------------------------
# Medidas de risco
# -----------------------------------------------------------------------

"VaR (quantil) e ES (média da cauda acima do VaR) de uma amostra, no nível α."
function es_var(S::AbstractVector{<:Real}, alpha::Real)
    v = quantile(S, alpha)
    tail = S[S .>= v]
    es = isempty(tail) ? v : mean(tail)
    return (var=v, es=es)
end

"""
    expected_shortfall(dist, alpha)

ES_α exato de uma marginal, em forma fechada: Gama, t de Student (ν > 1) e
transformações de localização-escala com escala positiva.
Gama(k, θ): kθ P(Gama(k+1, θ) > q) / (1-α), com q = F⁻¹(α).
t(ν): f(q) (ν + q²) / ((ν-1)(1-α)).
"""
function expected_shortfall(g::Gamma, alpha::Real)
    k, theta = params(g)
    return k * theta * ccdf(Gamma(k + 1, theta), quantile(g, alpha)) / (1 - alpha)
end
function expected_shortfall(t::TDist, alpha::Real)
    nu = dof(t)
    nu > 1 || error("ES infinito para t de Student com ν ≤ 1")
    q = quantile(t, alpha)
    return pdf(t, q) * (nu + q^2) / ((nu - 1) * (1 - alpha))
end
function expected_shortfall(a::Distributions.AffineDistribution, alpha::Real)
    a.σ > 0 || error("escala negativa troca a cauda, caso não implementado")
    return a.μ + a.σ * expected_shortfall(a.ρ, alpha)
end

"""
    comonotonic_var_es(marginais, alpha)

VaR e ES exatos da soma comonotônica, pela aditividade: Σᵢ VaR_α(Xᵢ) e
Σᵢ ES_α(Xᵢ). O ES é o teto de VaR_α(S) para qualquer dependência. Fica na mesma
base de `rearrange_worst_var`, que também parte dos quantis exatos. Uma
estimativa Monte Carlo do teto tem erro amostral e pode cair abaixo do pior VaR.
"""
function comonotonic_var_es(marginais::Vector{<:UnivariateDistribution}, alpha::Real)
    return (var=sum(quantile(m, alpha) for m in marginais),
            es=sum(expected_shortfall(m, alpha) for m in marginais))
end

# -----------------------------------------------------------------------
# Bootstrap em bloco (temporal)
# -----------------------------------------------------------------------

"""
    block_bootstrap_ci(X, statfun; nboot, block_len=4, alpha=0.10, seed)

Bootstrap em bloco circular sobre as LINHAS de X (observações no tempo),
preservando a autocorrelação serial dentro de cada bloco. `statfun` recebe
uma matriz reamostrada e devolve um escalar. Cada réplica tem semente própria, e
o resultado não depende do número de threads. Retorna a estimativa pontual, os
limites do intervalo, o erro-padrão de Monte Carlo de cada limite (intervalo
binomial das estatísticas de ordem) e as amostras.
"""
function block_bootstrap_ci(X::AbstractMatrix{<:Real}, statfun::Function;
                             nboot::Int=20_000, block_len::Int=4, alpha::Real=0.10, seed::Integer)
    n = size(X, 1)
    ponto = statfun(X)
    block_len = min(block_len, n)
    nblocos = cld(n, block_len)
    boots = Vector{Float64}(undef, nboot)
    Threads.@threads for b in 1:nboot
        rng = StableRNG(semente_bloco(seed, b))
        idx = Int[]
        for _ in 1:nblocos
            start = rand(rng, 1:n)
            for k in 0:(block_len - 1)
                push!(idx, mod1(start + k, n))
            end
        end
        boots[b] = statfun(X[idx[1:n], :])
    end
    p, dp = alpha / 2, sqrt(alpha / 2 * (1 - alpha / 2) / nboot)
    q(u) = quantile(boots, clamp(u, 0, 1))
    return (ponto=ponto, ic_lo=q(p), ic_hi=q(1 - p), ep_lo=(q(p + dp) - q(p - dp)) / 2,
            ep_hi=(q(1 - p + dp) - q(1 - p - dp)) / 2, amostras=boots)
end

end # module
