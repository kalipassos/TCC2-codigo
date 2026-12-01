"""Diferença entre sexos controlada pela idade. Não usa GPU.

Motivo: no teste do CheXpert as mulheres são mais velhas (80+: 19,6% das imagens delas contra 14,6% dos homens;
SMD 0,13, ver analise_composicao.py). Como os 80+ são o grupo mais difícil, parte da diferença bruta entre os sexos
pode vir da idade. Aqui a comparação mulheres − homens é feita DENTRO de cada faixa etária e depois resumida por
padronização direta: média das diferenças por faixa, ponderada pela participação de cada faixa no teste inteiro
(o mesmo peso para os dois sexos).

Métricas: AUC, TPR e FPR (limiar de Youden na validação de cada treino), média dos achados comparáveis em TODOS os
grupos sexo × faixa (>= 10 positivos e >= 10 negativos em cada um, como nas outras análises de subgrupo).
Faixas: 20–39, 40–59, 60–79 e 80+ (0–19 tem só 128 imagens de mulheres no teste do CheXpert e fica de fora).

Entradas (cada pasta de treino com test_predictions.csv e val_predictions.csv):
  - Cenário 2: chexpert_larrazabal/effb0_fem*_rep* (5 braços × 5 repetições; IC por bootstrap de pacientes e repetições)
  - Cenário 1 (opcional): --cenario1 PASTA com uma subpasta por treino (ex.: cenario1/chexpert/effb0_seed42_...),
    copiadas do Drive; IC por bootstrap de pacientes. Predições do BRAX não podem ir para o git.

Uso: python notebooks/analise_sexo_por_idade.py [--cenario1 cenario1/chexpert --cenario1 cenario1/brax] [--bootstrap 1000]
Saída: analises/sexo_por_idade/*.csv
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--cenario1', action='append', default=[])
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--seed', type=int, default=2026)
ARGS = ap.parse_args()
SAIDA = RAIZ / 'analises' / 'sexo_por_idade'; SAIDA.mkdir(parents=True, exist_ok=True)
FAIXAS = ['20-39', '40-59', '60-79', '80+']
MIN_N = 10


def faixa(idade):
    a = pd.to_numeric(pd.Series(idade).astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    return pd.cut(a, [0, 20, 40, 60, 80, 200], right=False, labels=['0-19'] + FAIXAS).astype(object).to_numpy()


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p)
    return th[np.argmax(tpr - fpr)]


def carrega(pastas):
    """pastas: lista de (rótulo do braço, repetição, pasta). Devolve base de teste, Y, P[a,r], limiares[a,r]."""
    base, P, thr = None, {}, {}
    for braco, rep, d in pastas:
        te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
        idc = 'Path' if 'Path' in te else 'PngPath'
        te = te.sort_values(idc, kind='stable').reset_index(drop=True)
        labels = [c[2:] for c in te.columns if c.startswith('y_')]
        if base is None:
            base, ref_id, L = te, te[idc], labels
        assert te[idc].equals(ref_id) and labels == L, f'{d}: teste diferente'
        va = pd.read_csv(d / 'val_predictions.csv')
        P[braco, rep] = te[[f'p_{l}' for l in L]].to_numpy(float)
        thr[braco, rep] = np.array([youden(va[f'y_{l}'], va[f'p_{l}']) for l in L])
    Y = base[[f'y_{l}' for l in L]].to_numpy() > 0.5
    return base, L, Y, P, thr


def analisa(nome, pastas, B, seed):
    base, L, Y, P, thr = carrega(pastas)
    bracos = sorted({k[0] for k in P}); reps = sorted({k[1] for k in P})
    sexo = base['Sex'].to_numpy(); fx = faixa(base['Age'])
    grupos = {(s, f): (sexo == s) & (fx == f) for s in ('Female', 'Male') for f in FAIXAS}
    grupos.update({(s, 'todas'): (sexo == s) & np.isin(fx, FAIXAS) for s in ('Female', 'Male')})
    ok = [k for k in range(len(L)) if all(Y[m, k].sum() >= MIN_N and (~Y[m, k]).sum() >= MIN_N for m in grupos.values())]
    peso = np.array([np.isin(fx, [f]).sum() for f in FAIXAS], float); peso /= peso.sum()
    pac = pd.factorize(base['patient'])[0]; npac = pac.max() + 1
    # pré-cálculo por (braço, rep, grupo, achado): índices, ranks únicos do escore e predição no limiar
    pre = {}
    for (a, r), p in P.items():
        for g, m in grupos.items():
            i = np.flatnonzero(m)
            for k in ok:
                s = p[i, k]; u, inv = np.unique(s, return_inverse=True)
                pre[a, r, g, k] = (i, inv, len(u), Y[i, k].astype(float), s >= thr[a, r][k])

    def metricas(w):
        out = {}
        for (a, r, g, k), (i, inv, nu, y, pr) in pre.items():
            wi = w[i]; wp = wi * y; wn = wi - wp; Wp, Wn = wp.sum(), wn.sum()
            bp = np.bincount(inv, weights=wp, minlength=nu); bn = np.bincount(inv, weights=wn, minlength=nu)
            out[a, r, g, k] = ((bp * (np.cumsum(bn) - bn + 0.5 * bn)).sum() / (Wp * Wn), (wp * pr).sum() / Wp, (wn * pr).sum() / Wn)
        return out

    def resumo(out, wr):
        """Por braço: diferença F − M bruta (todas as faixas juntas), por faixa e padronizada; 3 métricas."""
        res = {}
        for a in bracos:
            mac = {}
            for g in grupos:
                v = np.array([[out[a, r, g, k] for k in ok] for r in reps]).mean(axis=1)   # (R, 3) macro por treino
                mac[g] = wr @ v
            for f in FAIXAS + ['todas']:
                res[a, f] = mac['Female', f] - mac['Male', f]
            res[a, 'padronizada'] = sum(pw * res[a, f] for pw, f in zip(peso, FAIXAS))
        return res

    wr0 = np.full(len(reps), 1 / len(reps))
    ponto = resumo(metricas(np.ones(len(base))), wr0)
    # o AUC próprio (com empates) tem de bater com o sklearn
    o1 = metricas(np.ones(len(base)))
    for (a, r, g, k), (i, *_x) in list(pre.items())[:40]:
        assert abs(roc_auc_score(Y[i, k], P[a, r][i, k]) - o1[a, r, g, k][0]) < 1e-9
    rng = np.random.default_rng(seed); BT = []; t0 = time.time()
    for b in range(B):
        w = rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float)
        wr = rng.multinomial(len(reps), wr0) / len(reps) if len(reps) > 1 else wr0
        BT.append(resumo(metricas(w), wr))
        if (b + 1) % 200 == 0:
            print(f'  {nome}: bootstrap {b + 1}/{B} ({time.time() - t0:.0f} s)', flush=True)
    linhas = []
    for (a, f), v in ponto.items():
        bt = np.array([x[a, f] for x in BT])
        for j, met in enumerate(['AUC', 'TPR', 'FPR']):
            lo, hi = np.percentile(bt[:, j], [2.5, 97.5])
            linhas.append(dict(analise=nome, braco=a, faixa=f, metrica=met, dif_mulheres_menos_homens=v[j], ic_inf=lo, ic_sup=hi,
                               n_achados=len(ok)))
    n = pd.DataFrame([dict(analise=nome, faixa=f, sexo=s, imagens=int(grupos[s, f].sum()))
                      for s in ('Female', 'Male') for f in FAIXAS + ['todas']])
    return pd.DataFrame(linhas), n, [L[k] for k in ok], dict(zip(FAIXAS, peso))


resultados, contagens = [], []
# Cenário 2
pastas = []
for d in sorted((RAIZ / 'chexpert_larrazabal').glob('effb0_fem*_rep*')):
    c = json.load(open(d / 'config.json'))
    pastas.append((f"{int(round(100 * c['PROP_FEMININO']))}% mulheres", c['REPETICAO'], d))
r, n, ach, peso = analisa('Cenário 2 (CheXpert, B0)', pastas, ARGS.bootstrap, ARGS.seed)
resultados.append(r); contagens.append(n)
print('Cenário 2:', len(ach), 'achados comparáveis; pesos das faixas', {k: round(v, 3) for k, v in peso.items()})
# Cenário 1 (opcional)
for raiz in ARGS.cenario1:
    for d in sorted(Path(raiz).glob('*_seed42_*')):
        if (d / 'test_predictions.csv').exists():
            nome = f'Cenário 1 ({Path(raiz).name}, {d.name.split("_seed")[0]})'
            r, n, ach, peso = analisa(nome, [('natural', 0, d)], ARGS.bootstrap, ARGS.seed)
            resultados.append(r); contagens.append(n)
            print(nome, ':', len(ach), 'achados comparáveis')
R = pd.concat(resultados, ignore_index=True); R.to_csv(SAIDA / 'dif_sexo_por_faixa.csv', index=False)
pd.concat(contagens, ignore_index=True).to_csv(SAIDA / 'imagens_por_sexo_e_faixa.csv', index=False)
pd.set_option('display.width', 200)
t = R[R.faixa.isin(['todas', 'padronizada'])].copy()
t['txt'] = t.apply(lambda x: f"{x.dif_mulheres_menos_homens:+.3f} ({x.ic_inf:+.3f} a {x.ic_sup:+.3f})", axis=1)
print(t.pivot_table(index=['analise', 'braco', 'metrica'], columns='faixa', values='txt', aggfunc='first').to_string())
print('Tabelas em', SAIDA)
