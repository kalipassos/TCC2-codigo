"""Bloco A da escada de tratamentos: reavaliação sem as escolhas de
avaliação que podem suavizar o viés. Não usa GPU; só predições já salvas.

A1 - Todos os 14 achados, por grupo (sexo; faixas 0-19 ... 80+): AUC, TPR, FPR e VPP no limiar de Youden do achado
     (validação inteira), com IC 95%. Critério mínimo: 5 positivos e 5 negativos no grupo (n_baixo = menos de 10).
A2 - Métricas de limiar como principais: TPR, FPR, VPP (e AUC) macro por grupo no conjunto comum de achados (>= 10
     positivos em todos os grupos do atributo, regra atual) e no conjunto ampliado (>= 5 positivos e >= 5 negativos em
     todos os grupos); diferenças com sinal contra a referência (masculino; 40-59) e o pior grupo de cada métrica.
     Subdiagnóstico (No Finding = 0 declarado No Finding) por grupo e diferença.
A3 - Duas versões dos rótulos de teste: U-Ones (atual) e só rótulos certos (cada -1 sai do cálculo daquele achado).
     O limiar continua o da validação (U-Ones), fixo.
A4 - Calibração por grupo: ECE (15 faixas de escore) e escore médio predito menos prevalência observada.

IC 95%: bootstrap por paciente do teste com pesos multinomiais (1.000 reamostragens, semente 2026); o limiar fica fixo.
Conferências (assert, tolerância 1e-9) contra os números publicados: TPR macro por sexo do B0 (analise_fairness.py),
subdiagnóstico F - M do B0 no BRAX (subdiagnostico_sementes.csv) e AUC 80+ - 40-59 do B0 no CheXpert (H4 de
hipoteses_vies.csv).

Entradas: cenario1/<base>/<treino>/{val,test}_predictions.csv (Cenário 1 = degrau E2) e, com --ablacao, os treinos da
escada em <trabalho>/ablacao/<base>/ (que já trazem yraw_*). Rótulos brutos do Cenário 1: CheXpert train.csv (Path) e
BRAX master_spreadsheet_update.csv (PngPath).
Saída (só agregados): analises/avaliacao_ampliada/avaliacao_ampliada_{por_achado,macro}.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / 'experimentos'))
import comum  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--seed', type=int, default=2026)
ap.add_argument('--ablacao', action='store_true', help='inclui os treinos da escada (<trabalho>/ablacao/)')
ARGS = ap.parse_args()
SAIDA = RAIZ / 'analises' / 'avaliacao_ampliada'; SAIDA.mkdir(parents=True, exist_ok=True)

L, NF = comum.LABELS, 'No Finding'
SEXOS, FAIXAS = ['Female', 'Male'], comum.AGE_LABELS
REF_GRUPO = {'sexo': 'Male', 'idade': '40-59'}
CHAVE = {'chexpert': 'Path', 'brax': 'PngPath'}
SUFIXO = '_uones_frontal_pw50_esauc_reg'
N_BINS = 15



def youden_equidade(y, s):
    # variante de notebooks/avaliacao_equidade.ipynb (gera as matrizes usadas por analise_fairness.py): percorre os
    # escores ordenados sem agrupar empates. Difere do Youden por roc_curve (usado aqui e nas demais análises) em até
    # ~0,008 no limiar; só serve para conferir o TPR por sexo publicado.
    order = np.argsort(-s); ys, ss = y[order], s[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    return ss[np.argmax(tp / max(ys.sum(), 1) - fp / max((1 - ys).sum(), 1))]


def tpr_sexo_publicado(base):
    """TPR macro por sexo do B0 semente 42 como em analise_fairness.py (limiar youden_equidade)."""
    d = RAIZ / 'cenario1' / base / f'effb0_seed42{SUFIXO}'
    te, va = pd.read_csv(d / 'test_predictions.csv'), pd.read_csv(d / 'val_predictions.csv')
    Y = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; P = te[[f'p_{l}' for l in L]].to_numpy()
    thr = np.array([youden_equidade(va[f'y_{l}'].to_numpy(), va[f'p_{l}'].to_numpy()) for l in L])
    gs = {s: te.Sex.to_numpy() == s for s in SEXOS}
    ks = [k for k in range(len(L)) if Y[:, k].sum() >= 30 and all((Y[:, k] & m).sum() >= 10 for m in gs.values())]
    return {s: float(np.mean([((P[:, k] >= thr[k]) & Y[:, k] & m).sum() / (Y[:, k] & m).sum() for k in ks]))
            for s, m in gs.items()}


def treinos():
    for base in ('chexpert', 'brax'):
        for d in sorted((RAIZ / 'cenario1' / base).glob(f'*{SUFIXO}')):
            arq, sem = d.name[:-len(SUFIXO)].rsplit('_seed', 1)
            yield dict(base=base, modelo=arq, semente=int(sem), degrau='E2', origem='cenario1', dir=d)
    if ARGS.ablacao:
        for base in ('chexpert', 'brax'):
            for d in sorted((comum.TRABALHO / 'ablacao' / base).glob('*')):
                if (d / 'config.json').exists() and (d / 'test_predictions.csv').exists():
                    c = json.load(open(d / 'config.json'))
                    yield dict(base=base, modelo=c['ARCH'], semente=c['SEED'], degrau=c['DEGRAU'], origem='ablacao',
                               dir=d)
        # Bloco D (<trabalho>/ablacao/bloco_d/<base>/): U-Zeros = "E2z", reponderação só por sexo (D4) = "E4s",
        # ViT no BRAX com o próprio degrau (E0 ou E2) e modelo dinov3_vitb16
        for base in ('chexpert', 'brax'):
            for d in sorted((comum.TRABALHO / 'ablacao' / 'bloco_d' / base).glob('*')):
                if (d / 'config.json').exists() and (d / 'test_predictions.csv').exists():
                    c = json.load(open(d / 'config.json')); deg = c['DEGRAU']
                    if c['INCERTEZA'] == 'zeros':
                        deg = 'E2z'
                    elif c.get('REPONDERAR') == 'sexo':
                        deg = 'E4s'
                    yield dict(base=base, modelo=c['ARCH'], semente=c['SEED'], degrau=deg, origem='bloco_d', dir=d)


_RAW = {}


def rotulos_brutos(base):
    # -1/0/1/NaN por imagem, indexado pela chave da base
    if base not in _RAW:
        m = comum.carregar_meta(base)
        _RAW[base] = m.set_index(CHAVE[base])[[f'yraw_{l}' for l in L]]
    return _RAW[base]




def analisar(t):
    te = pd.read_csv(t['dir'] / 'test_predictions.csv', dtype={'patient': str})
    va = pd.read_csv(t['dir'] / 'val_predictions.csv', dtype={'patient': str})
    P = te[[f'p_{l}' for l in L]].to_numpy(np.float64)
    YU = te[[f'y_{l}' for l in L]].to_numpy() > 0.5
    if all(f'yraw_{l}' in te for l in L):
        RAW = te[[f'yraw_{l}' for l in L]].to_numpy(np.float64)
    else:
        RAW = rotulos_brutos(t['base']).loc[te[CHAVE[t['base']]]].to_numpy(np.float64)
    assert ((np.nan_to_num(RAW) != 0) == YU).all(), 'rótulos brutos não batem com os U-Ones da predição'
    thr = np.array([comum.youden(va[f'y_{l}'], va[f'p_{l}']) for l in L])
    PR = P >= thr
    sexo, faixa = te['Sex'].to_numpy(), comum.faixa_de(te['Age'])
    grupos = {'sexo': {s: sexo == s for s in SEXOS},
              'idade': {f: faixa == f for f in FAIXAS if (faixa == f).any()}}
    todos = np.ones(len(te), bool)
    W = comum.pesos_bootstrap(te['patient'], ARGS.bootstrap, ARGS.seed)
    bins = np.minimum((P * N_BINS).astype(int), N_BINS - 1)
    chave = dict(base=t['base'], modelo=t['modelo'], semente=t['semente'], degrau=t['degrau'], origem=t['origem'])

    linhas_a, linhas_m = [], []
    for rot in ('uones', 'certos'):
        valido = np.ones_like(YU) if rot == 'uones' else (RAW != -1)
        Y = YU if rot == 'uones' else (RAW == 1)
        # --- A1 / A4: por grupo e achado (ponto e bootstrap) ---
        por = {}   # (grupo, k) -> dict(metrica -> (ponto, vetor bootstrap)), n_pos, n_neg
        for atr, gs in [('todos', {'todos': todos}), *grupos.items()]:
            for g, mg in gs.items():
                for k in range(len(L)):
                    m = mg & valido[:, k]
                    pos, neg = (m & Y[:, k]), (m & ~Y[:, k])
                    npos, nneg = int(pos.sum()), int(neg.sum())
                    if npos < 5 or nneg < 5:
                        continue
                    pr = PR[:, k]
                    Wm = W[:, m]
                    met = {}
                    tp, fn = pos & pr, pos & ~pr; fp = neg & pr
                    met['TPR'] = (tp.sum() / npos, (W @ tp.astype(np.float32)) / (W @ pos.astype(np.float32)))
                    met['FPR'] = (fp.sum() / nneg, (W @ fp.astype(np.float32)) / (W @ neg.astype(np.float32)))
                    npr = (m & pr).sum()
                    met['VPP'] = (tp.sum() / npr if npr else np.nan,
                                  (W @ tp.astype(np.float32)) / np.maximum(W @ (m & pr).astype(np.float32), 1e-9))
                    met['AUC'] = (roc_auc_score(Y[m, k], P[m, k]), comum.auc_boot(Wm, Y[m, k], P[m, k]))
                    # A4: calibração
                    pm, ym = P[m, k], Y[m, k].astype(np.float64)
                    oh = np.zeros((m.sum(), N_BINS), np.float32); oh[np.arange(m.sum()), bins[m, k]] = 1
                    sw, sp, sy = Wm @ oh, Wm @ (oh * pm[:, None]), Wm @ (oh * ym[:, None])
                    ece_b = np.abs(sp - sy).sum(1) / sw.sum(1)
                    c0, p0, y0 = oh.sum(0), (oh * pm[:, None]).sum(0), (oh * ym[:, None]).sum(0)
                    met['ECE'] = (np.abs(p0 - y0).sum() / c0.sum(), ece_b)
                    met['escore_menos_prev'] = (pm.mean() - ym.mean(), (sp.sum(1) - sy.sum(1)) / sw.sum(1))
                    por[g, k] = (met, npos, nneg)
                    for nome, (v, b) in met.items():
                        lo, hi = comum.ic95(b)
                        linhas_a.append(dict(**chave, rotulos=rot, atributo=atr, grupo=g, achado=L[k], metrica=nome,
                                             valor=float(v), ic_inf=lo, ic_sup=hi, n_pos=npos, n_neg=nneg,
                                             n_baixo=npos < 10))
        # --- A2: macro por grupo, conjunto comum e ampliado, diferenças contra a referência ---
        for atr, gs in grupos.items():
            gl = list(gs)
            conj = {'comum': [k for k in range(len(L)) if all(((gs[g] & valido[:, k]) & Y[:, k]).sum() >= 10
                                                                 for g in gl)],
                    'ampliado': [k for k in range(len(L)) if all((g, k) in por for g in gl)]}
            for cj, ks in conj.items():
                ks = [k for k in ks if all((g, k) in por for g in gl)]   # métricas definidas em todos os grupos
                if not ks:
                    continue
                macro = {g: {mt: (np.nanmean([por[g, k][0][mt][0] for k in ks]),
                                  np.nanmean(np.stack([por[g, k][0][mt][1] for k in ks]), 0))
                             for mt in ('AUC', 'TPR', 'FPR', 'VPP', 'ECE')} for g in gl}
                pior = {mt: (min if mt in ('AUC', 'TPR', 'VPP') else max)(gl, key=lambda g: macro[g][mt][0])
                        for mt in ('AUC', 'TPR', 'FPR', 'VPP', 'ECE')}
                base_l = dict(**chave, rotulos=rot, conjunto=cj, atributo=atr, n_achados=len(ks),
                              achados='|'.join(L[k] for k in ks))
                ref = REF_GRUPO[atr]
                for g in gl:
                    for mt, (v, b) in macro[g].items():
                        lo, hi = comum.ic95(b)
                        linhas_m.append(dict(**base_l, grupo=g, metrica=mt, valor=float(v), ic_inf=lo, ic_sup=hi,
                                             pior_grupo=pior[mt] == g))
                    if g != ref:
                        for mt in macro[g]:
                            d = macro[g][mt][1] - macro[ref][mt][1]; lo, hi = comum.ic95(d)
                            linhas_m.append(dict(**base_l, grupo=f'{g} − {ref}', metrica=f'dif_{mt}',
                                                 valor=float(macro[g][mt][0] - macro[ref][mt][0]), ic_inf=lo,
                                                 ic_sup=hi, pior_grupo=None))
        # subdiagnóstico (No Finding = 0 declarado No Finding), por grupo e diferença; certos: sem -1 em No Finding
        doente = ~Y[:, 0] & valido[:, 0]; sub = PR[:, 0]
        for atr, gs in grupos.items():
            ref = REF_GRUPO[atr]
            tx = {g: ((doente & gs[g] & sub).sum() / (doente & gs[g]).sum(),
                      (W @ (doente & gs[g] & sub).astype(np.float32)) / (W @ (doente & gs[g]).astype(np.float32)))
                  for g in gs if (doente & gs[g]).sum() >= 10}
            for g, (v, b) in tx.items():
                lo, hi = comum.ic95(b)
                linhas_m.append(dict(**chave, rotulos=rot, conjunto='No Finding', atributo=atr, n_achados=1,
                                     achados=NF, grupo=g, metrica='subdiagnostico', valor=float(v), ic_inf=lo,
                                     ic_sup=hi, pior_grupo=None))
                if g != ref and ref in tx:
                    lo, hi = comum.ic95(b - tx[ref][1])
                    linhas_m.append(dict(**chave, rotulos=rot, conjunto='No Finding', atributo=atr, n_achados=1,
                                         achados=NF, grupo=f'{g} − {ref}', metrica='dif_subdiagnostico',
                                         valor=float(v - tx[ref][0]), ic_inf=lo, ic_sup=hi, pior_grupo=None))
    # conferência H4 (AUC 80+ - 40-59, achados sem No Finding com >= 30 positivos e >= 10 em cada faixa)
    G = {f: faixa == f for f in FAIXAS}
    elig = [k for k in range(1, len(L)) if YU[:, k].sum() >= 30]
    ks = [k for k in elig if all(YU[G[f], k].sum() >= 10 for f in FAIXAS)]
    h4 = float(np.mean([roc_auc_score(YU[G['80+'], k], P[G['80+'], k]) - roc_auc_score(YU[G['40-59'], k],
                                                                                         P[G['40-59'], k]) for k in ks]))
    return linhas_a, linhas_m, h4


def main():
    A, M, h4s = [], [], {}
    for t in treinos():
        print(f"{t['base']} {t['modelo']} semente {t['semente']} {t['degrau']} ({t['origem']})", flush=True)
        a, m, h4 = analisar(t)
        A += a; M += m; h4s[t['base'], t['modelo'], t['semente'], t['origem']] = h4
    A, M = pd.DataFrame(A), pd.DataFrame(M)

    # --- conferências com os números publicados ---
    q = lambda **kw: M[np.logical_and.reduce([M[k] == v for k, v in kw.items()])].valor
    for base, g, v in (('chexpert', 'Female', 0.7202925025563115), ('chexpert', 'Male', 0.7280574074321907),
                       ('brax', 'Female', 0.643699697219185), ('brax', 'Male', 0.7423818821565888)):
        x = tpr_sexo_publicado(base)[g]
        assert abs(x - v) < 1e-9, (base, g, x, v)
        y = q(base=base, modelo='effb0', semente=42, origem='cenario1', rotulos='uones', conjunto='comum',
              atributo='sexo', grupo=g, metrica='TPR')
        print(f'  TPR {base} {g}: publicado {v:.4f} | com Youden por roc_curve (este script) {y.iloc[0]:.4f}')
    x = q(base='brax', modelo='effb0', semente=42, origem='cenario1', rotulos='uones', conjunto='No Finding',
          atributo='sexo', grupo='Female − Male', metrica='dif_subdiagnostico')
    assert len(x) == 1 and abs(x.iloc[0] - 0.0660246557969067) < 1e-9, x.tolist()
    assert abs(h4s['chexpert', 'effb0', 42, 'cenario1'] - (-0.03468746358631521)) < 1e-9, h4s
    print('Conferências com os números publicados (TPR por sexo, subdiagnóstico F − M, AUC 80+ − 40-59): ok')

    A.to_csv(SAIDA / 'avaliacao_ampliada_por_achado.csv', index=False)
    M.to_csv(SAIDA / 'avaliacao_ampliada_macro.csv', index=False)
    # resumo: diferenças principais, por conjunto e versão de rótulo (B0 semente 42)
    r = M[(M.metrica.str.startswith('dif_')) & (M.modelo == 'effb0') & (M.semente == 42)
          & M.grupo.isin(['Female − Male', '80+ − 40-59', '20-39 − 40-59'])]
    print(r.pivot_table(index=['base', 'grupo', 'metrica'], columns=['conjunto', 'rotulos'], values='valor')
          .round(3).to_string())
    print('Tabelas em', SAIDA)


if __name__ == '__main__':
    main()
