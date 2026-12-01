"""Estatística do Cenário 2 (Larrazabal): tendência, bootstrap hierárquico e TPR/FPR por sexo.

Lê os treinos de chexpert_larrazabal/ (test_ e val_predictions.csv, config.json) e grava CSVs em
chexpert_larrazabal/estatistica/. O teste é o mesmo em todos os treinos, então o desvio-padrão entre repetições só mede a
variação do treino. O bootstrap sorteia as repetições e os pacientes do teste, cobrindo as duas fontes de variação.

Uso: python analise_larrazabal.py [pasta_de_resultados] [n_bootstrap]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RAIZ = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'chexpert_larrazabal'
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
N_PERM = 100_000
SEED = 42
SAIDA = RAIZ / 'estatistica'; SAIDA.mkdir(exist_ok=True)
SEXOS = ('Female', 'Male')

# ---------- leitura: um único y por imagem; um p e um limiar de Youden (validação) por treino
runs = sorted(d for d in RAIZ.glob('effb0_fem*_rep*') if (d / 'config.json').exists())
assert len(runs) == 25, f'Esperados 25 treinos, achei {len(runs)}'
props, reps = set(), set(); P, LIM = {}, {}; base = None
for d in runs:
    cfg = json.load(open(d / 'config.json')); labels = cfg['MONITOR']
    prop, rep = cfg['PROP_FEMININO'], cfg['REPETICAO']; props.add(prop); reps.add(rep)
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str}).sort_values('Path').reset_index(drop=True)
    va = pd.read_csv(d / 'val_predictions.csv', usecols=[f'{c}_{l}' for l in labels for c in 'yp'])
    if base is None:
        base = te[['Path', 'patient', 'Sex', 'Age'] + [f'y_{l}' for l in labels]].copy()
    else:
        assert te['Path'].equals(base['Path']), f'Teste diferente em {d.name}'
        assert np.array_equal(te[[f'y_{l}' for l in labels]].to_numpy(), base[[f'y_{l}' for l in labels]].to_numpy())
    P[prop, rep] = te[[f'p_{l}' for l in labels]].to_numpy(dtype=np.float32)
    lim = []
    for l in labels:
        fpr, tpr, thr = roc_curve(va[f'y_{l}'], va[f'p_{l}'])
        lim.append(thr[np.argmax(tpr - fpr)])
    LIM[prop, rep] = np.array(lim, dtype=np.float32)
props, reps = sorted(props), sorted(reps)
assert len(props) * len(reps) == len(P)
Y = base[[f'y_{l}' for l in labels]].to_numpy(dtype=bool)
pac_id = pd.factorize(base['patient'])[0]; n_pac = pac_id.max() + 1
idx_sexo = {s: np.flatnonzero(base['Sex'].to_numpy() == s) for s in SEXOS}
print(f'{len(base)} imagens de teste | {n_pac} pacientes |', {s: len(i) for s, i in idx_sexo.items()})

pd.DataFrame([{'achado': l, 'sexo': s, 'imagens': len(idx_sexo[s]), 'positivos': int(Y[idx_sexo[s], j].sum()),
               'prevalencia': float(Y[idx_sexo[s], j].mean())} for j, l in enumerate(labels) for s in SEXOS]) \
    .to_csv(SAIDA / 'prevalencia_teste_por_sexo.csv', index=False)

# ---------- métricas com pesos por imagem (peso = nº de vezes que o paciente saiu no bootstrap)
ordem = {(pr, r, si, j): idx_sexo[s][np.argsort(P[pr, r][idx_sexo[s], j], kind='stable')]
         for pr in props for r in reps for si, s in enumerate(SEXOS) for j in range(len(labels))}
pred = {(pr, r): P[pr, r] >= LIM[pr, r] for pr in props for r in reps}

def metricas(w):
    """AUC, TPR e FPR por [proporção, repetição, sexo, achado] para os pesos w. Sem correção de empates."""
    M = np.empty((3, len(props), len(reps), 2, len(labels)), dtype=np.float32)
    for a, pr in enumerate(props):
        for b, r in enumerate(reps):
            for si, s in enumerate(SEXOS):
                ii = idx_sexo[s]
                for j in range(len(labels)):
                    o = ordem[pr, r, si, j]; wo = w[o]; yo = Y[o, j]
                    neg = wo * ~yo; pos = wo * yo
                    wp, wn = pos.sum(), neg.sum()
                    M[0, a, b, si, j] = (pos * (np.cumsum(neg))).sum() / (wp * wn)
                    yi, pi, wi = Y[ii, j], pred[pr, r][ii, j], w[ii]
                    M[1, a, b, si, j] = (wi * (pi & yi)).sum() / wp
                    M[2, a, b, si, j] = (wi * (pi & ~yi)).sum() / wn
    return M

ponto = metricas(np.ones(len(base), dtype=np.float64))
# Conferência do AUC sem empates contra o sklearn em um treino
pr0, r0 = props[0], reps[0]
ref = roc_auc_score(Y[idx_sexo['Female'], 0], P[pr0, r0][idx_sexo['Female'], 0])
assert abs(ref - ponto[0, 0, 0, 0, 0]) < 1e-3, (ref, ponto[0, 0, 0, 0, 0])

rng = np.random.default_rng(SEED)
BOOT = np.empty((B,) + ponto.shape, dtype=np.float32); PESO_REP = np.empty((B, len(reps)), dtype=np.float32)
for k in range(B):
    w = rng.multinomial(n_pac, np.full(n_pac, 1 / n_pac))[pac_id].astype(np.float64)   # mesmos pacientes em todos os treinos
    BOOT[k] = metricas(w)
    PESO_REP[k] = rng.multinomial(len(reps), np.full(len(reps), 1 / len(reps))) / len(reps)   # mesmas repetições nos braços
    if (k + 1) % 100 == 0:
        print(f'bootstrap {k + 1}/{B}', flush=True)

def media_boot(T):
    # T: (B, braços, reps, ...) -> (B, braços, ...), com as repetições sorteadas na réplica
    sh = (B, 1, len(reps)) + (1,) * (T.ndim - 3)
    return (T * PESO_REP.reshape(sh)).sum(axis=2)

def resumo(pt, bt):
    p = 2 * np.minimum((bt <= 0).mean(axis=0), (bt >= 0).mean(axis=0))
    return pt, np.percentile(bt, 2.5, axis=0), np.percentile(bt, 97.5, axis=0), np.minimum(p, 1)

def holm(p):
    p = np.asarray(p, dtype=float); o = np.argsort(p); out = np.empty_like(p); cur = 0
    for i, k in enumerate(o):
        cur = max(cur, (len(p) - i) * p[k]); out[k] = min(cur, 1)
    return out

def bh(p):
    p = np.asarray(p, dtype=float); o = np.argsort(p)[::-1]; out = np.empty_like(p); cur = 1
    for i, k in enumerate(o):
        cur = min(cur, p[k] * len(p) / (len(p) - i)); out[k] = cur
    return out

NOMES = ['auc', 'tpr', 'fpr']; i50 = props.index(0.5); F, M_ = 0, 1
x = np.array(props) - np.mean(props)

# ---------- macro por braço e sexo, diferença entre sexos, contraste com 50%
linhas, testes = [], []
for mi, nome in enumerate(NOMES):
    pt = ponto[mi].mean(axis=-1).mean(axis=1)                 # (braços, sexo)
    bt = media_boot(BOOT[:, mi].mean(axis=-1))                # (B, braços, sexo)
    for a, pr in enumerate(props):
        for si, s in enumerate(SEXOS):
            v, lo, hi, _ = resumo(pt[a, si], bt[:, a, si]); linhas.append(dict(metrica=nome, prop=pr, grupo=s, valor=v, ic_inf=lo, ic_sup=hi))
        v, lo, hi, p = resumo(pt[a, F] - pt[a, M_], bt[:, a, F] - bt[:, a, M_])
        linhas.append(dict(metrica=nome, prop=pr, grupo='Female − Male', valor=v, ic_inf=lo, ic_sup=hi, p_boot=p))
    for si, s in enumerate(SEXOS):
        for a, pr in enumerate(props):
            if a != i50:
                v, lo, hi, p = resumo(pt[a, si] - pt[i50, si], bt[:, a, si] - bt[:, i50, si])
                testes.append(dict(metrica=nome, sexo=s, prop=pr, dif_vs_50=v, ic_inf=lo, ic_sup=hi, p_boot=p))
    # inclinação da diferença entre sexos por 100 p.p. de mulheres no treino
    v, lo, hi, p = resumo((pt[:, F] - pt[:, M_]) @ x / (x @ x), (bt[:, :, F] - bt[:, :, M_]) @ x / (x @ x))
    linhas.append(dict(metrica=nome, prop='inclinacao', grupo='Female − Male', valor=v, ic_inf=lo, ic_sup=hi, p_boot=p))
    for si, s in enumerate(SEXOS):
        v, lo, hi, p = resumo(pt[:, si] @ x / (x @ x), bt[:, :, si] @ x / (x @ x))
        linhas.append(dict(metrica=nome, prop='inclinacao', grupo=s, valor=v, ic_inf=lo, ic_sup=hi, p_boot=p))
    if nome == 'auc':
        v, lo, hi, _ = resumo(pt.min(axis=1), bt.min(axis=2))
        for a, pr in enumerate(props):
            linhas.append(dict(metrica=nome, prop=pr, grupo='pior grupo', valor=v[a], ic_inf=lo[a], ic_sup=hi[a]))
pd.DataFrame(linhas).to_csv(SAIDA / 'macro_por_braco.csv', index=False)
T = pd.DataFrame(testes)
for nome in NOMES:
    q = T.metrica == nome; T.loc[q, 'p_holm'] = holm(T.loc[q, 'p_boot'])
T.to_csv(SAIDA / 'contrastes_vs_50.csv', index=False)

# ---------- tendência dentro da repetição: permuta os braços em cada repetição (repetição como bloco)
rng = np.random.default_rng(SEED); perm = []
auc_rep = ponto[0].mean(axis=-1)                              # (braços, reps, sexo)
for nome, Z in [('Female', auc_rep[:, :, F]), ('Male', auc_rep[:, :, M_]), ('Female − Male', auc_rep[:, :, F] - auc_rep[:, :, M_])]:
    obs = (Z.mean(axis=1) @ x) / (x @ x)
    perms = np.argsort(rng.random((N_PERM, Z.shape[1], Z.shape[0])), axis=2)
    Zp = Z.T[np.arange(Z.shape[1])[None, :, None], perms]    # (N, reps, braços)
    sim = (Zp.mean(axis=1) @ x) / (x @ x)
    perm.append(dict(grupo=nome, inclinacao_auc_por_100pp=obs, p_perm=(1 + (np.abs(sim) >= abs(obs)).sum()) / (N_PERM + 1), n_perm=N_PERM))
pd.DataFrame(perm).to_csv(SAIDA / 'tendencia_permutacao.csv', index=False)

gap_rep = pd.DataFrame(auc_rep[:, :, F] - auc_rep[:, :, M_], index=props, columns=reps)
gap_rep.index.name = 'prop'; gap_rep.to_csv(SAIDA / 'diferenca_por_repeticao.csv')

# ---------- por achado: extremos contra 50%, diferença entre sexos e se o gap fecha no treino exclusivo
A = []
pt = ponto.mean(axis=2); bt = np.stack([media_boot(BOOT[:, mi]) for mi in range(3)], axis=1)  # pt (3, braços, sexo, achado)
i0, i100 = props.index(0.0), props.index(1.0)
for mi, nome in enumerate(NOMES):
    for j, l in enumerate(labels):
        def c(fp, fb):
            return resumo(fp(pt[mi, :, :, j]), fb(bt[:, mi, :, :, j]))
        lin = dict(metrica=nome, achado=l)
        for k, s in zip(range(2), SEXOS):
            for a, pr in enumerate(props):
                lin[f'{s}_{int(pr * 100):03d}'] = pt[mi, a, k, j]
        for chave, fp, fb in [
            ('ausencia_f', lambda v: v[i0, F] - v[i50, F], lambda v: v[:, i0, F] - v[:, i50, F]),
            ('ausencia_m', lambda v: v[i100, M_] - v[i50, M_], lambda v: v[:, i100, M_] - v[:, i50, M_]),
            ('gap_000', lambda v: v[i0, F] - v[i0, M_], lambda v: v[:, i0, F] - v[:, i0, M_]),
            ('gap_050', lambda v: v[i50, F] - v[i50, M_], lambda v: v[:, i50, F] - v[:, i50, M_]),
            ('gap_100', lambda v: v[i100, F] - v[i100, M_], lambda v: v[:, i100, F] - v[:, i100, M_]),
            ('proprio_sexo', lambda v: v[i100, F] - v[i0, M_], lambda v: v[:, i100, F] - v[:, i0, M_]),   # só mulheres testadas em mulheres − só homens em homens
            ('slope_gap', lambda v: (v[:, F] - v[:, M_]) @ x / (x @ x), lambda v: (v[:, :, F] - v[:, :, M_]) @ x / (x @ x))]:
            v, lo, hi, p = c(fp, fb)
            lin.update({chave: v, f'{chave}_inf': lo, f'{chave}_sup': hi, f'{chave}_p': p})
        A.append(lin)
A = pd.DataFrame(A)
for nome in NOMES:
    q = A.metrica == nome
    for ch in ('ausencia_f', 'ausencia_m', 'gap_050', 'proprio_sexo', 'slope_gap'):
        A.loc[q, f'{ch}_q'] = bh(A.loc[q, f'{ch}_p'])
A.to_csv(SAIDA / 'por_achado.csv', index=False)
print('OK', SAIDA)
