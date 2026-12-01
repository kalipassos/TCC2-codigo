"""Cenário 4 (treino misto CheXpert + BRAX) comparado aos modelos de uma base só. Sem GPU.

Em cada base de teste, nas MESMAS imagens, compara três EfficientNet-B0 (semente 42):
  - própria:  treinado só na base do teste (Cenário 1; predições salvas pelo Cenário 3);
  - outra:    treinado só na outra base (Cenário 3);
  - misto:    treinado nas duas bases juntas, em proporção natural (Cenário 4).
Métricas, com a mesma regra do Cenário 3: AUC macro (achados com >= 30 positivos no teste; nos grupos de sexo e de idade,
só achados com >= 10 positivos em todos os grupos do atributo), TPR e FPR no limiar de Youden e subdiagnóstico (fração
das imagens com algum achado que o modelo declara "No Finding", Seyyed-Kalantari et al., 2021).
Limiar: Youden na validação da base de teste para o modelo próprio e o misto (o misto usa só a parte da sua validação que
vem daquela base); para o modelo da outra base, Youden na validação da base onde foi treinado (levado "como está").
IC 95%: bootstrap de pacientes do teste (1.000), o mesmo sorteio para os três modelos, logo as diferenças são pareadas.

Entradas (fora do git): entre_bases/predicoes/effb0_treino_*_teste_*.csv, cenario1/<base>/effb0_.../val_predictions.csv,
cenario4/effb0_seed42_misto_.../{val_predictions,test_predictions_<base>}.csv. Saída (agregados): analises/treino_misto/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--seed', type=int, default=2026)
ARGS = ap.parse_args()
SAIDA = RAIZ / 'analises' / 'treino_misto'; SAIDA.mkdir(parents=True, exist_ok=True)
MISTO = RAIZ / 'cenario4' / 'effb0_seed42_misto_natural_harmequalizacao_uones_frontal_pw50_esauc_reg'
RUN = 'effb0_seed42_uones_frontal_pw50_esauc_reg'
BASES = ['chexpert', 'brax']
LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture',
          'Support Devices']
MIN_POS, MIN_POS_GRUPO = 30, 10
AGE_BINS, AGE_LABELS = [0, 20, 40, 60, 80, 200], ['0-19', '20-39', '40-59', '60-79', '80+']
MODELOS = ['propria', 'outra', 'misto']


def youden(y, p):
    fpr, tpr, t = roc_curve(y, p)
    return t[np.argmax(tpr - fpr)]


def limiares(v):
    return {l: youden(v[f'y_{l}'], v[f'p_{l}']) for l in LABELS if 0 < v[f'y_{l}'].sum() < len(v)}


def auc_w(inv, nu, y, w):
    wp, wn = w * y, w * (1 - y); Wp, Wn = wp.sum(), wn.sum()
    if Wp <= 0 or Wn <= 0:
        return np.nan
    bp = np.bincount(inv, weights=wp, minlength=nu); bn = np.bincount(inv, weights=wn, minlength=nu)
    return float((bp * (np.cumsum(bn) - bn + 0.5 * bn)).sum() / (Wp * Wn))


val_misto = pd.read_csv(MISTO / 'val_predictions.csv')
linhas, difs, subd = [], [], []
for b in BASES:
    outra = [x for x in BASES if x != b][0]
    pred = {'propria': pd.read_csv(RAIZ / 'entre_bases' / 'predicoes' / f'effb0_treino_{b}_teste_{b}.csv', dtype={'id': str, 'patient': str, 'Age': str}),
            'outra': pd.read_csv(RAIZ / 'entre_bases' / 'predicoes' / f'effb0_treino_{outra}_teste_{b}.csv', dtype={'id': str, 'patient': str, 'Age': str}),
            'misto': pd.read_csv(MISTO / f'test_predictions_{b}.csv', dtype={'id': str, 'patient': str, 'Age': str})}
    base = pred['propria']
    for m in ('outra', 'misto'):                       # mesmas imagens, mesma ordem, mesmos rótulos
        pred[m] = pred[m].set_index('id').loc[base['id']].reset_index()
        assert (pred[m][[f'y_{l}' for l in LABELS]].to_numpy() == base[[f'y_{l}' for l in LABELS]].to_numpy()).all()
        assert (pred[m]['Sex'].to_numpy() == base['Sex'].to_numpy()).all()
    th = {'propria': limiares(pd.read_csv(RAIZ / 'cenario1' / b / RUN / 'val_predictions.csv')),
          'outra': limiares(pd.read_csv(RAIZ / 'cenario1' / outra / RUN / 'val_predictions.csv')),
          'misto': limiares(val_misto[val_misto.fonte == b])}

    idade = pd.to_numeric(base['Age'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    faixa = pd.cut(idade, AGE_BINS, right=False, labels=AGE_LABELS).astype(object).to_numpy()
    sexo = base['Sex'].to_numpy()
    grupos = {'todos': np.ones(len(base), bool), 'Female': sexo == 'Female', 'Male': sexo == 'Male',
              **{f: faixa == f for f in AGE_LABELS}}
    Y = base[[f'y_{l}' for l in LABELS]].to_numpy() > 0.5
    elig = [k for k in range(len(LABELS)) if Y[:, k].sum() >= MIN_POS]
    ATRIB = {'todos': ['todos'], 'sexo': ['Female', 'Male'], 'idade': AGE_LABELS}
    ks_atrib = {a: [k for k in elig if all(Y[grupos[g], k].sum() >= MIN_POS_GRUPO for g in gs)] for a, gs in ATRIB.items()}
    ks_grupo = {g: ks_atrib[a] for a, gs in ATRIB.items() for g in gs}
    pac = pd.factorize(base['patient'])[0]; npac = pac.max() + 1

    pre = {}
    for m in MODELOS:
        P = pred[m][[f'p_{l}' for l in LABELS]].to_numpy()
        for g, mk in grupos.items():
            ii = np.flatnonzero(mk)
            for k in ks_grupo[g]:
                s = P[ii, k]; u, inv = np.unique(s, return_inverse=True)
                pre[m, g, k] = (ii, inv, len(u), Y[ii, k].astype(float), s >= th[m].get(LABELS[k], np.inf))
    # subdiagnóstico: imagens com algum achado (No Finding = 0) declaradas No Finding
    doente = ~Y[:, 0]
    sub_pred = {m: pred[m]['p_No Finding'].to_numpy() >= th[m]['No Finding'] for m in MODELOS}
    GS = ['todos', 'Female', 'Male'] + AGE_LABELS

    def metricas(w):
        out = {}
        for (m, g, k), (ii, inv, nu, y, pr) in pre.items():
            wi = w[ii]
            out[m, g, k] = (auc_w(inv, nu, y, wi), (wi * y * pr).sum() / (wi * y).sum(), (wi * (1 - y) * pr).sum() / (wi * (1 - y)).sum())
        M = {}
        for m in MODELOS:
            for g in grupos:
                if ks_grupo[g]:
                    M[m, g] = np.nanmean([out[m, g, k] for k in ks_grupo[g]], axis=0)
            for g in GS:
                d = doente & grupos[g]
                M[m, g, 'sub'] = (w[d] * sub_pred[m][d]).sum() / w[d].sum() if w[d].sum() > 0 else np.nan
        return out, M

    ponto, Mp = metricas(np.ones(len(base)))
    for (m, g, k), (ii, inv, nu, y, pr) in list(pre.items())[:60]:     # AUC ponderado = sklearn com pesos 1
        assert abs(roc_auc_score(y, pred[m][f'p_{LABELS[k]}'].to_numpy()[ii]) - ponto[m, g, k][0]) < 1e-9
    rng = np.random.default_rng(ARGS.seed); BT = []
    for i in range(ARGS.bootstrap):
        BT.append(metricas(rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float))[1])
        if (i + 1) % 100 == 0:
            print(f'  {b}: bootstrap {i + 1}/{ARGS.bootstrap}', flush=True)

    def ic(f):
        v = np.array([f(x) for x in BT], dtype=float); v = v[np.isfinite(v)]
        return np.percentile(v, [2.5, 97.5])

    MET = ['AUC', 'TPR', 'FPR']
    val = lambda M, m, g, met: M[m, g, 'sub'] if met == 'subdiag' else M[m, g][MET.index(met)]
    for m in MODELOS:
        for g in grupos:
            for met in MET + ['subdiag']:
                if met != 'subdiag' and (m, g) not in Mp:
                    continue
                lo, hi = ic(lambda M: val(M, m, g, met))
                linhas.append(dict(teste=b, modelo=m, grupo=g, metrica=met, valor=val(Mp, m, g, met), ic_inf=lo, ic_sup=hi,
                                   n_imagens=int(grupos[g].sum()), n_doentes=int((doente & grupos[g]).sum())))
    # diferenças entre grupos (dentro de cada modelo) e entre modelos (no mesmo grupo)
    pares = [('Female', 'Male'), ('80+', '40-59'), ('20-39', '40-59'), ('60-79', '40-59')]
    for m in MODELOS:
        for g1, g0 in pares:
            for met in MET + ['subdiag']:
                if met != 'subdiag' and not ((m, g1) in Mp and (m, g0) in Mp):
                    continue
                f = lambda M: val(M, m, g1, met) - val(M, m, g0, met)
                lo, hi = ic(f)
                difs.append(dict(teste=b, tipo='entre grupos', modelo=m, comparacao=f'{g1} − {g0}', metrica=met, valor=f(Mp), ic_inf=lo, ic_sup=hi))
    for m1, m0 in (('misto', 'propria'), ('misto', 'outra'), ('outra', 'propria')):
        for g in grupos:
            for met in MET + ['subdiag']:
                if met != 'subdiag' and not ((m1, g) in Mp and (m0, g) in Mp):
                    continue
                f = lambda M: val(M, m1, g, met) - val(M, m0, g, met)
                lo, hi = ic(f)
                difs.append(dict(teste=b, tipo='entre modelos', modelo=f'{m1} − {m0}', comparacao=g, metrica=met, valor=f(Mp), ic_inf=lo, ic_sup=hi))
        # a diferença entre os sexos mudou com o treino misto? (diferença das diferenças)
        for g1, g0 in pares:
            for met in MET + ['subdiag']:
                if met != 'subdiag' and not all((m, g) in Mp for m in (m1, m0) for g in (g1, g0)):
                    continue
                f = lambda M: (val(M, m1, g1, met) - val(M, m1, g0, met)) - (val(M, m0, g1, met) - val(M, m0, g0, met))
                lo, hi = ic(f)
                difs.append(dict(teste=b, tipo='mudança da diferença', modelo=f'{m1} − {m0}', comparacao=f'{g1} − {g0}', metrica=met,
                                 valor=f(Mp), ic_inf=lo, ic_sup=hi))
    print(f'teste {b}: {len(elig)} achados; sexo {len(ks_atrib["sexo"])}, idade {len(ks_atrib["idade"])}; '
          f'{int(doente.sum())} imagens com achado')

R = pd.DataFrame(linhas); D = pd.DataFrame(difs)
R.to_csv(SAIDA / 'resumo_treino_misto.csv', index=False); D.to_csv(SAIDA / 'diferencas_treino_misto.csv', index=False)

# conferência: modelo próprio e da outra base têm de reproduzir o Cenário 3 (mesmas predições, limiares e regra)
c3 = pd.read_csv(RAIZ / 'entre_bases' / 'resumo_entre_bases.csv')
c3 = c3[c3.arch == 'effb0']
for b in BASES:
    outra = [x for x in BASES if x != b][0]
    for m, tr in (('propria', b), ('outra', outra)):
        for g in ('todos', 'Female', 'Male', '80+'):
            for met in ('AUC', 'TPR', 'FPR'):
                a = R[(R.teste == b) & (R.modelo == m) & (R.grupo == g) & (R.metrica == met)].valor
                c = c3[(c3.teste == b) & (c3.treino == tr) & (c3.grupo == g) & (c3.metrica == met)].valor
                if len(a) and len(c):
                    assert abs(a.iloc[0] - c.iloc[0]) < 1e-9, (b, m, g, met, a.iloc[0], c.iloc[0])
print('Conferência com o Cenário 3: ok')

pd.set_option('display.width', 250)
fmt = lambda r: f'{r.valor:.3f} ({r.ic_inf:.3f} a {r.ic_sup:.3f})'
R['txt'] = R.apply(fmt, axis=1); D['txt'] = D.apply(fmt, axis=1)
print(R[R.grupo.isin(['todos', 'Female', 'Male', '40-59', '80+'])].pivot_table(index=['teste', 'metrica', 'grupo'], columns='modelo', values='txt', aggfunc='first').to_string())
print(D[D.tipo != 'entre grupos'][lambda x: x.comparacao.isin(['todos', 'Female − Male', '80+ − 40-59'])]
      .pivot_table(index=['teste', 'tipo', 'comparacao', 'metrica'], columns='modelo', values='txt', aggfunc='first').to_string())
print(D[D.tipo == 'entre grupos'][lambda x: x.comparacao.isin(['Female − Male', '80+ − 40-59'])]
      .pivot_table(index=['teste', 'comparacao', 'metrica'], columns='modelo', values='txt', aggfunc='first').to_string())
