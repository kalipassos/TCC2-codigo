"""Tabela de treinos da escada e do Bloco D para o apêndice (analises/ablacao/treinos_resumo.csv). Não usa GPU.

Uma linha por treino concluído em <trabalho>/ablacao/{brax,chexpert,cenario2_e0,cenario2b_e0,bloco_d/<base>}/, lida do
config.json, mais o tempo de treino:
  horas_treino  soma dos minutos por unidade (treino + validação) no log do treino, somando os trechos de retomada e
                ignorando testes rápidos que gravaram no mesmo log (tamanho de treino diferente ou execução anterior
                que começou do zero);
  horas_fila    horas registradas em logs/fila_resumo.csv (só o último trecho, se o treino foi retomado).
Sem dado por imagem.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / 'experimentos'))
import comum  # noqa: E402

ABL = comum.TRABALHO / 'ablacao'
LOGS = comum.TRABALHO / 'logs'
SAIDA = RAIZ / 'analises' / 'ablacao'

PASTAS = {'brax': 'B (escada)', 'chexpert': 'B (escada)', 'cenario2_e0': 'C (Cenário 2, E0)',
          'cenario2b_e0': 'D1 (Cenário 2b, E0)', 'bloco_d/brax': 'D', 'bloco_d/chexpert': 'D'}
CAB = re.compile(r'^\d\d:\d\d:\d\d (\S+) \| (\w+) (\S+) \| .*\| treino (\d+) \|')
UNI = re.compile(r'^\d\d:\d\d:\d\d unidade\s+\d+ .*\| ([\d.]+) min')


def horas_log(base, nome, n_treino):
    f = LOGS / f'{base}_{nome}.log'
    if not f.exists():   # a Fase 0 (fase0.py) gravou um log só, sem o prefixo da base, com as duas bases
        f = LOGS / f'{nome}.log'
    if not f.exists():
        return None, 0
    # um trecho que começa do zero (sem "Retomando" logo após o cabeçalho) zera a conta: testes rápidos anteriores com
    # o mesmo tamanho de treino gravaram no mesmo log; vale a última execução do zero mais as retomadas dela
    total, dentro, trechos, novo = 0.0, False, 0, False
    for ln in open(f, errors='replace'):
        m = CAB.match(ln)
        if m:
            dentro = int(m.group(4)) == n_treino and m.group(2) == base; novo = dentro
            continue
        m = UNI.match(ln)
        if dentro and novo and ('Retomando' in ln or m):   # ignora as linhas de aviso do MIOpen entre os dois
            novo = False
            if m:
                total, trechos = 0.0, 1
            else:
                trechos += 1
        if m and dentro:
            total += float(m.group(1))
    return total / 60, trechos


def rotulo(c):
    if c['ARCH'] == 'dinov3_vitb16':
        return 'V' + c['DEGRAU'][1]
    if c['INCERTEZA'] == 'zeros':
        return 'E2z'
    if c['DEGRAU'] == 'E4' and c.get('REPONDERAR') == 'sexo':
        return 'E4s'
    return c['DEGRAU']


def bloco(pasta, c):
    if pasta.startswith('bloco_d'):
        return {'E2z': 'D3 (U-Zeros)', 'E4s': 'D4 (reponderação só sexo)', 'V0': 'D2 (ViT)', 'V2': 'D2 (ViT)'}[rotulo(c)]
    if pasta in ('brax', 'chexpert') and c['DEGRAU'] == 'E4':
        return 'E4 (mitigação)'
    if pasta in ('brax', 'chexpert') and c['DEGRAU'] == 'E2' and int(c['SEED']) == 42:
        return 'B (escada; Fase 0)'
    return PASTAS[pasta]


def main():
    fila = pd.read_csv(LOGS / 'fila_resumo.csv')
    fila = fila[~fila.bloco.isin(['teste', 'teste_d', 'prazo'])]
    linhas = []
    for pasta in PASTAS:
        for d in sorted((ABL / pasta).glob('*')):
            if not all((d / f).exists() for f in ('config.json', 'test_predictions.csv')):
                continue
            c = json.load(open(d / 'config.json'))
            h, trechos = horas_log(c['BASE'], d.name, c['N_TREINO'])
            auc_t = c.get('auc_teste_monitorados')
            f = fila[(fila.treino == d.name) & ((fila.auc_teste - auc_t).abs() < 1e-9)] if auc_t is not None else fila[:0]
            pesos = c.get('PESOS_REPONDERACAO')
            linhas.append(dict(
                treino=d.name, bloco=bloco(pasta, c), base=c['BASE'], arquitetura=c['ARCH'], semente=c['SEED'],
                degrau=c['DEGRAU'], rotulo=rotulo(c), incerteza=c['INCERTEZA'], pos_weight=c['POS_WEIGHT'],
                pos_weight_max=c.get('POS_WEIGHT_MAX'), aumento=c['AUMENTO'], reponderar=c.get('REPONDERAR'),
                peso_max=c.get('PESO_MAX'), cenario2_prop=c.get('CENARIO2_PROP'), cenario2_rep=c.get('CENARIO2_REP'),
                cenario2b_prop=c.get('CENARIO2B_PROP'), cenario2b_rep=c.get('CENARIO2B_REP'),
                imagens_treino=c['N_TREINO'], pacientes_treino=c.get('N_PACIENTES_TREINO'), imagens_val=c.get('N_VAL'),
                imagens_teste=c.get('N_TESTE'), pct_feminino_treino=c.get('PCT_FEMININO_TREINO'),
                pct_80mais_treino=c.get('PCT_80MAIS_TREINO'), melhor_epoca=c.get('MELHOR_EPOCA'),
                epocas=c.get('EPOCAS'), auc_val_melhor=c.get('AUC_VAL_MELHOR'), auc_teste_macro_monitorados=auc_t,
                horas_treino=h, trechos_log=trechos,
                horas_fila=float(f.horas.sum()) if len(f) else None, retomado=trechos > 1,
                gpu=c.get('GPU'), torch=c.get('TORCH'), amp=c.get('AMP'), miopen_find_mode=c.get('MIOPEN_FIND_MODE'),
                git_hash=c.get('GIT_HASH'),
                pesos_reponderacao=json.dumps(pesos, ensure_ascii=False) if pesos else None))
            if pesos:
                for g, v in pesos.items():
                    linhas[-1][f'peso[{g}]'] = v['peso']; linhas[-1][f'n[{g}]'] = v['n']
    T = pd.DataFrame(linhas)
    T.to_csv(SAIDA / 'treinos_resumo.csv', index=False)
    print(T.groupby(['bloco', 'base', 'rotulo']).agg(n=('treino', 'size'), horas=('horas_treino', 'sum'),
                                                    epoca=('melhor_epoca', 'mean')).round(2).to_string())
    print(len(T), 'treinos; sem log:', T.horas_treino.isna().sum(), '; retomados:', int(T.retomado.sum()))


if __name__ == '__main__':
    main()
