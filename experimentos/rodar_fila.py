"""Executa a fila (experimentos/fila.csv) em sequência: pula concluídos, retoma interrompidos, grava logs.

Cada treino roda num processo próprio: na RX 9070 XT (ROCm 7.14), criar uma CNN no mesmo processo depois do ViT causa
"Memory Fault" na GPU. Um treino que cai é relançado (retoma do last.pt) até --tentativas vezes.

    sg render -c "nohup python -u experimentos/rodar_fila.py \
        --fila experimentos/fila.csv >> $TCC2_TRABALHO/logs/fila.log 2>&1 &"
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import comum  # noqa: E402
import treinar  # noqa: E402


def args_da_linha(r):
    a = ['--base', r.base, '--arch', r.arch, '--seed', str(int(r.seed)), '--degrau', r.degrau]
    if pd.notna(r.get('cenario2_prop')):
        a += ['--cenario2-prop', str(r.cenario2_prop), '--cenario2-rep', str(int(r.cenario2_rep))]
    if pd.notna(r.get('cenario2b_prop')):
        a += ['--cenario2b-prop', str(r.cenario2b_prop), '--cenario2b-rep', str(int(r.cenario2b_rep))]
    for col, flag in (('limite_pacientes', '--limite-pacientes'), ('max_epocas_teste', '--max-epocas-teste')):
        if pd.notna(r.get(col)):
            a += [flag, str(int(r[col]))]
    for col, flag in (('incerteza', '--incerteza'), ('pos_weight', '--pos-weight'), ('aumento', '--aumento'),
                      ('reponderar', '--reponderar'), ('saida', '--saida')):
        if pd.notna(r.get(col)) and str(r[col]).strip():
            a += [flag, os.path.expandvars(str(r[col]))]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fila', default=str(AQUI / 'fila.csv'))
    ap.add_argument('--trabalho', default=str(comum.TRABALHO))
    ap.add_argument('--blocos', help='só estes blocos, ex.: 0,B,C')
    ap.add_argument('--tentativas', type=int, default=3)
    ap.add_argument('--parar-em-falha', action='store_true', help='interrompe a fila se um treino falhar de vez')
    ap.add_argument('--ate', help='prazo "AAAA-MM-DD HH:MM": não inicia treino cuja estimativa (coluna horas_est) '
                    'passe do prazo, e interrompe o treino em curso no prazo (retoma do last.pt na próxima fila)')
    o = ap.parse_args()
    logs = Path(o.trabalho) / 'logs'; logs.mkdir(parents=True, exist_ok=True)
    fila = pd.read_csv(o.fila, dtype=str, keep_default_na=False).replace('', pd.NA).sort_values(
        'ordem', key=lambda s: s.astype(float))
    if o.blocos:
        fila = fila[fila['bloco'].isin(o.blocos.split(','))]
    for c in ('cenario2_prop', 'cenario2b_prop'):
        fila[c] = pd.to_numeric(fila[c], errors='coerce') if c in fila else pd.NA
    resumo_csv = logs / 'fila_resumo.csv'
    prazo = time.mktime(time.strptime(o.ate, '%Y-%m-%d %H:%M')) if o.ate else None
    print(f'{time.strftime("%d/%m %H:%M")} fila com {len(fila)} treinos', flush=True)

    for _, r in fila.iterrows():
        a = args_da_linha(r)
        p = treinar.parametros(treinar.argumentos(a))
        nome = comum.nome_treino(p['arch'], p['seed'], p['degrau'], p['incerteza'], p['pos_weight'], p['aumento'],
                                 p['reponderar'], p['cenario2_prop'], p['cenario2_rep'], int(p['pos_weight_max']),
                                 p['cenario2b_prop'], p['cenario2b_rep'])
        run_dir = Path(p['saida']) / nome
        if all((run_dir / f).exists() for f in ('test_predictions.csv', 'val_predictions.csv', 'config.json')):
            print(f'[{nome}] já concluído — pulando', flush=True); continue
        if prazo is not None:
            est = float(r.get('horas_est')) * 3600 if pd.notna(r.get('horas_est')) else 0.0
            if time.time() + est > prazo:
                print(f'{time.strftime("%d/%m %H:%M")} [{nome}] não cabe até {o.ate} (estimativa {est / 3600:.1f} h)'
                      ' — pulando', flush=True); continue
        ok, t_ini, estourou = False, time.time(), False
        for tentativa in range(1, o.tentativas + 1):
            print(f'{time.strftime("%d/%m %H:%M")} ##### {nome} (ordem {r.ordem}, bloco {r.bloco}) — tentativa '
                  f'{tentativa}', flush=True)
            with open(logs / f'{p["base"]}_{nome}.log', 'a') as f:
                proc = subprocess.Popen([sys.executable, '-u', str(AQUI / 'treinar.py'), *a], stdout=f,
                                        stderr=subprocess.STDOUT)
                try:
                    code = proc.wait(timeout=None if prazo is None else max(1.0, prazo - time.time()))
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        proc.kill(); proc.wait()
                    estourou, code = True, 'prazo'
            print(f'{time.strftime("%d/%m %H:%M")} ##### {nome}: código {code}', flush=True)
            if code == 0:
                ok = True; break
            if estourou:
                break
            time.sleep(30)
        linha = dict(base=p['base'], treino=nome, ordem=r.ordem, bloco=r.bloco, inicio=time.strftime('%Y-%m-%d %H:%M',
                     time.localtime(t_ini)), fim=time.strftime('%Y-%m-%d %H:%M'),
                     horas=round((time.time() - t_ini) / 3600, 2), ok=ok)
        if ok:
            cfg = json.load(open(run_dir / 'config.json'))
            linha.update(melhor_epoca=cfg.get('MELHOR_EPOCA'), epocas=cfg.get('EPOCAS'),
                         auc_val=cfg.get('AUC_VAL_MELHOR'), auc_teste=cfg.get('auc_teste_monitorados'),
                         gpu=cfg.get('GPU'))
        antigo = pd.read_csv(resumo_csv) if resumo_csv.exists() else None   # une colunas de versões anteriores
        pd.concat([antigo, pd.DataFrame([linha])], ignore_index=True).to_csv(resumo_csv, index=False)
        if estourou:
            print(f'{time.strftime("%d/%m %H:%M")} prazo {o.ate} atingido: {nome} interrompido (retoma do last.pt) '
                  '— fila encerrada', flush=True); break
        if not ok and o.parar_em_falha:
            print('Treino falhou em todas as tentativas — parando a fila.', flush=True); sys.exit(1)


if __name__ == '__main__':
    main()
