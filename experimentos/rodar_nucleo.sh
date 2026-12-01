#!/bin/bash
# Núcleo da escada (plano, 5.7): Fase 0 (E2 semente 42 nas duas bases) -> critério 6.5 -> blocos B e C.
# A fila só segue se a reprodução passar. E4 fica fora por padrão (incluir com --blocos E4).
#   nohup experimentos/rodar_nucleo.sh >> $TCC2_TRABALHO/logs/fila.log 2>&1 &
set -u
PY=${PY:-python3}
cd "$(dirname "$0")/.."
$PY -u experimentos/rodar_fila.py --fila experimentos/fila.csv --blocos 0 --parar-em-falha || exit 1
$PY experimentos/fase0.py || { echo "$(date '+%d/%m %H:%M') Fase 0 não passou: fila principal NÃO iniciada"; exit 1; }
$PY -u experimentos/rodar_fila.py --fila experimentos/fila.csv --blocos B,C
echo "$(date '+%d/%m %H:%M') núcleo concluído"
