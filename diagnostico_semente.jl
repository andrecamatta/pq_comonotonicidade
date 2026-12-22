# diagnostico_semente.jl
#
# A terceira casa decimal do capital sob dependência calibrada depende da semente?
# Repete a simulação das sete matrizes publicadas (três janelas do crédito mensal, a janela
# calma do crédito trimestral e três janelas das ações) com outras sementes e compara com
# os valores de *_capital_agregado.csv. Rode depois de aggregate_capital.jl.
#
# Saída: data/output/capital_sementes.csv e na tela.
include(joinpath(@__DIR__, "aggregate_capital.jl"))

const OUTRAS_SEMENTES = 1:4

function matriz_janela(X, periodos, ini, fim)
    Xw = X[[p >= ini && p <= fim for p in periodos], :]
    Xw = Xw[[all(!isnan, Xw[i, :]) for i in 1:size(Xw, 1)], :]
    return tau_to_gaussian_corr(kendall_tau_matrix(Xw); metodo=:auto)
end

function main_semente()
    Xc, setores, tri = load_credit()
    Xm, meses = load_credit_mensal(setores)
    Xb, _, datas = load_b3()
    dm, dt = first_differences(Xm), first_differences(Xc)
    casos = [("credito", fit_marginals_credit(Xc),
              ["calma_2017_2019" => matriz_janela(dm, meses[2:end], "2017-01", "2019-12"),
               "estresse_2015_2016" => matriz_janela(dm, meses[2:end], "2015-01", "2016-12"),
               "estresse_2020" => matriz_janela(dm, meses[2:end], "2020-01", "2020-12")]),
             ("credito_trimestral", fit_marginals_credit(Xc),
              ["calma_2017_2019" => matriz_janela(dt, tri[2:end], "2017Q1", "2019Q4")]),
             ("b3", fit_marginals_b3(Xb),
              ["calma_2017_2019" => matriz_janela(Xb, datas, 20170101, 20191231),
               "estresse_2015_2016" => matriz_janela(Xb, datas, 20150101, 20161231),
               "estresse_2020" => matriz_janela(Xb, datas, 20200101, 20201231)])]
    linhas = NamedTuple[]
    for (trilha, marg, janelas) in casos
        publicado = Dict(split(l, ',')[1] => split(l, ',') for l in readlines(joinpath(OUT, "$(trilha)_capital_agregado.csv"))[2:end])
        sims = [gaussian_copula_var_es(marg, last.(janelas), ALPHA; nsim=NSIM, seed=s) for s in OUTRAS_SEMENTES]
        for (i, (janela, _)) in enumerate(janelas), (medida, col) in (("var99", 3), ("es99", 4))
            x = [getproperty(s[i], medida == "var99" ? :var : :es) for s in sims]
            pub = parse(Float64, publicado[janela][col])
            todos = [pub; x]
            casas3 = unique(round.(todos; digits=3))
            @printf("%-19s %-19s %-5s publicado=%.6f  outras=[%.6f, %.6f]  dp=%.1e  3ª casa igual=%s\n",
                    trilha, janela, medida, pub, extrema(x)..., std(todos), length(casas3) == 1)
            push!(linhas, (trilha=trilha, janela=janela, medida=medida, publicado=pub, minimo=minimum(todos), maximo=maximum(todos),
                           media=mean(todos), dp=std(todos), terceira_casa_igual=length(casas3) == 1))
        end
    end
    grava_csv("capital_sementes.csv", linhas)
end

main_semente()
