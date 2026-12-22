#!/usr/bin/env bash
# Recalcula todos os CSVs de resultado a partir dos painéis em data/output.
# Uso: JULIA=julia THREADS=auto ./reproduzir.sh
# O resultado não depende do número de threads.
set -euo pipefail
cd "$(dirname "$0")"
JULIA=${JULIA:-julia}; THREADS=${THREADS:-auto}
"$JULIA" --project=. -e 'using Pkg; Pkg.instantiate()'
roda() { echo "== $*"; "$JULIA" --project=. -t "$THREADS" "$@"; }
roda dependence_credit.jl
CREDITO_FREQ=trimestral roda dependence_credit.jl
roda dependence_b3.jl
roda aggregate_capital.jl
roda sensibilidade_credito.jl
roda diagnostico_psd.jl
roda diagnostico_teto.jl
roda diagnostico_semente.jl
