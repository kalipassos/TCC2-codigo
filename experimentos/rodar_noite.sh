#!/bin/bash
# Fila da noite (Bloco D e, opcionalmente, E4): roda até o prazo e depois as análises (só CPU).
# Ordem de prioridade: D3 (U-Zeros) -> D1 (Cenário 2b com E0) -> D2 (ViT no BRAX) -> E4 -> D2b (ViT E2 43/44) -> D4.
# Um treino que não cabe até o prazo (coluna horas_est) não começa; o que estiver rodando no prazo é interrompido e
# retoma do last.pt numa próxima execução desta mesma fila.
#
#   sem E4:  nohup setsid experimentos/rodar_noite.sh >> $TCC2_TRABALHO/logs/fila_noite.log 2>&1 &
#   com E4:  BLOCOS=D3,D1,D2,E4,D2b,D4 nohup setsid experimentos/rodar_noite.sh >> .../logs/fila_noite.log 2>&1 &
set -u
PY=${PY:-python3}
BLOCOS=${BLOCOS:-D3,D1,D2,D2b}
ATE=${ATE:-2026-11-25 18:00}
export MIOPEN_FIND_MODE=NORMAL
cd "$(dirname "$0")/.."
echo "$(date '+%d/%m %H:%M') fila da noite: blocos $BLOCOS, prazo $ATE"
$PY -u experimentos/rodar_fila.py --fila experimentos/fila_noite.csv --blocos "$BLOCOS" --ate "$ATE"
echo "$(date '+%d/%m %H:%M') treinos encerrados; rodando as análises"
case ",$BLOCOS," in *,E4,*) $PY notebooks/analise_escada.py && $PY notebooks/analise_avaliacao_ampliada.py --ablacao ;; esac
$PY notebooks/analise_bloco_d.py
echo "$(date '+%d/%m %H:%M') noite concluída"
