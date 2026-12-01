"""Estatística do Cenário 2 no BRAX (proporção de sexo controlada): mesma lógica de analise_larrazabal.py (CheXpert),
mais a taxa de subdiagnóstico, o desfecho principal do BRAX.

Lê os treinos effb0_fem*_rep* da pasta de resultados (test_ e val_predictions.csv, config.json) e grava só tabelas
AGREGADAS em <pasta>/estatistica/ (podem ir para o git; as predições por imagem do BRAX nunca vão).

- O teste é o mesmo em todos os treinos (conferido). O bootstrap sorteia pacientes do teste (os mesmos em todos os
  treinos) e as repetições (as mesmas em todos os braços): cobre as duas fontes de variação.
- Achados: os com >= 10 casos positivos em cada sexo e >= 30 no teste (o mesmo critério das demais análises do BRAX).
- Limiar: Youden na validação de cada treino (roc_curve), por achado; o de "No Finding" define o subdiagnóstico
  (fração das imagens com achado, y_NF = 0, que o modelo declara "sem achados", p_NF >= limiar).
- Inclinação: reta de mínimos quadrados da diferença feminino − masculino sobre os braços, por 100 p.p.
  p da inclinação por permutação dos braços dentro de cada repetição.

Uso: python analise_cenario2_brax.py <pasta_dos_treinos> [n_bootstrap]
     (no Colab, a última célula do notebook cenario2_brax.ipynb roda este código)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RAIZ = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get('TCC2_DRIVE', '/content/drive/MyDrive/tcc2')) / 'physionet_org/TCC2/brax_cenario2'
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
N_PERM = 100_000
SEED = 42
SAIDA = RAIZ / 'estatistica'; SAIDA.mkdir(exist_ok=True)
SEXOS = ('Female', 'Male'); F, M_ = 0, 1
NF = 'No Finding'

# ---------- leitura
runs = sorted(d for d in RAIZ.glob('effb0_fem*_rep*') if (d / 'test_predictions.csv').exists() and (d / 'config.json').exists())
print(f'{len(runs)} treinos concluídos em {RAIZ}')
assert runs, 'nenhum treino concluído'
cfgs = {d: json.load(open(d / 'config.json')) for d in runs}
todos = cfgs[runs[0]]['LABELS']
chave = None; base = None; TE, VA = {}, {}
for d in runs:
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    chave = chave or next(c for c in ('PngPath', 'Path', 'key') if c in te.columns)
    te = te.sort_values(chave).reset_index(drop=True)
    if base is None:
        base = te[[chave, 'patient', 'Sex'] + [f'y_{l}' for l in todos]].copy()
    else:
        assert te[chave].equals(base[chave]), f'teste diferente em {d.name}'
        assert np.array_equal(te[[f'y_{l}' for l in todos]].to_numpy(), base[[f'y_{l}' for l in todos]].to_numpy())
    TE[d] = te; VA[d] = pd.read_csv(d / 'val_predictions.csv')

Yall = base[[f'y_{l}' for l in todos]].to_numpy() >= 0.5        # U-Ones já aplicado nas predições exportadas
sexo = base['Sex'].to_numpy()
idx_sexo = {s: np.flatnonzero(sexo == s) for s in SEXOS}
pos_sexo = {s: Yall[idx_sexo[s]].sum(0) for s in SEXOS}
labels = [l for j, l in enumerate(todos) if Yall[:, j].sum() >= 30 and all(pos_sexo[s][j] >= 10 for s in SEXOS)
          and (~Yall[idx_sexo['Female'], j]).sum() >= 10 and (~Yall[idx_sexo['Male'], j]).sum() >= 10]
J = [todos.index(l) for l in labels]
Y = Yall[:, J]; y_nf = Yall[:, todos.index(NF)]
print(f'{len(base)} imagens de teste |', {s: len(i) for s, i in idx_sexo.items()}, f'| achados ({len(labels)}):', labels)

props = sorted({c['PROP_FEMININO'] for c in cfgs.values()}); reps = sorted({c['REPETICAO'] for c in cfgs.values()})
completo = len(runs) == len(props) * len(reps)
if not completo:   # análise parcial: só repetições com os braços todos
    reps = [r for r in reps if sum(c['REPETICAO'] == r for c in cfgs.values()) == len(props)]
    print('ATENÇÃO: resultados parciais; usando as repetições completas', reps)
assert reps, 'nenhuma repetição com todos os braços'
por_chave = {(c['PROP_FEMININO'], c['REPETICAO']): d for d, c in cfgs.items()}

P, LIM, PNF, LNF = {}, {}, {}, {}
for pr in props:
    for r in reps:
        d = por_chave[pr, r]; te, va = TE[d], VA[d]
        P[pr, r] = te[[f'p_{l}' for l in labels]].to_numpy(np.float32)
        lim = []
        for l in labels + [NF]:
            fpr, tpr, thr = roc_curve(va[f'y_{l}'] >= 0.5, va[f'p_{l}'])
            lim.append(thr[np.argmax(tpr - fpr)])
        LIM[pr, r] = np.array(lim[:-1], np.float32); LNF[pr, r] = lim[-1]
        PNF[pr, r] = te[f'p_{NF}'].to_numpy(np.float32)
pac_id = pd.factorize(base['patient'])[0]; n_pac = pac_id.max() + 1

pd.DataFrame([{'achado': l, 'sexo': s, 'imagens': len(idx_sexo[s]), 'positivos': int(Y[idx_sexo[s], j].sum())}
              for j, l in enumerate(labels) for s in SEXOS]).to_csv(SAIDA / 'positivos_teste_por_sexo.csv', index=False)

# ---------- métricas com peso por imagem (nº de vezes que o paciente saiu no bootstrap)
ordem = {(pr, r, si, j): idx_sexo[s][np.argsort(P[pr, r][idx_sexo[s], j], kind='stable')]
         for pr in props for r in reps for si, s in enumerate(SEXOS) for j in range(len(labels))}
pred = {(pr, r): P[pr, r] >= LIM[pr, r] for pr in props for r in reps}
sub = {(pr, r): PNF[pr, r] >= LNF[pr, r] for pr in props for r in reps}   # declarado "sem achados"
NOMES = ['auc', 'tpr', 'fpr']


def metricas(w):
    """M: (3, braços, reps, sexo, achado) com AUC, TPR e FPR; S: (braços, reps, sexo) com o subdiagnóstico."""
    M = np.empty((3, len(props), len(reps), 2, len(labels)), np.float64)
    S = np.empty((len(props), len(reps), 2), np.float64)
    for a, pr in enumerate(props):
        for b, r in enumerate(reps):
            for si, s in enumerate(SEXOS):
                ii = idx_sexo[s]; wi = w[ii]
                for j in range(len(labels)):
                    o = ordem[pr, r, si, j]; wo = w[o]; yo = Y[o, j]
                    neg = wo * ~yo; pos = wo * yo; wp, wn = pos.sum(), neg.sum()
                    M[0, a, b, si, j] = (pos * np.cumsum(neg)).sum() / (wp * wn)
                    yi, pi = Y[ii, j], pred[pr, r][ii, j]
                    M[1, a, b, si, j] = (wi * (pi & yi)).sum() / wp
                    M[2, a, b, si, j] = (wi * (pi & ~yi)).sum() / wn
                doente = ~y_nf[ii]
                S[a, b, si] = (wi * (doente & sub[pr, r][ii])).sum() / (wi * doente).sum()
    return M, S


ponto, ponto_s = metricas(np.ones(len(base)))
ref = roc_auc_score(Y[idx_sexo['Female'], 0], P[props[0], reps[0]][idx_sexo['Female'], 0])
assert abs(ref - ponto[0, 0, 0, 0, 0]) < 1e-3, (ref, ponto[0, 0, 0, 0, 0])   # AUC ponderado confere com o sklearn

rng = np.random.default_rng(SEED)
BOOT = np.empty((B,) + ponto.shape, np.float32); BOOT_S = np.empty((B,) + ponto_s.shape, np.float32)
PESO_REP = np.empty((B, len(reps)), np.float32)
for k in range(B):
    w = rng.multinomial(n_pac, np.full(n_pac, 1 / n_pac))[pac_id].astype(np.float64)
    BOOT[k], BOOT_S[k] = metricas(w)
    PESO_REP[k] = rng.multinomial(len(reps), np.full(len(reps), 1 / len(reps))) / len(reps)
    if (k + 1) % 100 == 0:
        print(f'bootstrap {k + 1}/{B}', flush=True)


def media_boot(T):            # T: (B, braços, reps, ...) -> (B, braços, ...), repetições sorteadas na réplica
    return (T * PESO_REP.reshape((B, 1, len(reps)) + (1,) * (T.ndim - 3))).sum(axis=2)


def resumo(pt, bt):
    p = 2 * np.minimum((bt <= 0).mean(axis=0), (bt >= 0).mean(axis=0))
    return pt, np.percentile(bt, 2.5, axis=0), np.percentile(bt, 97.5, axis=0), np.minimum(p, 1)


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p)[::-1]; out = np.empty_like(p); cur = 1
    for i, k in enumerate(o):
        cur = min(cur, p[k] * len(p) / (len(p) - i)); out[k] = cur
    return out


x = np.array(props) - np.mean(props); i50 = props.index(0.5) if 0.5 in props else None
# séries (braços, sexo) por métrica: AUC/TPR/FPR macro e subdiagnóstico
series_pt = {n: ponto[mi].mean(axis=1).mean(axis=-1) for mi, n in enumerate(NOMES)}
series_pt['subdiag'] = ponto_s.mean(axis=1)
series_bt = {n: media_boot(BOOT[:, mi].mean(axis=-1)) for mi, n in enumerate(NOMES)}
series_bt['subdiag'] = media_boot(BOOT_S)

linhas, testes = [], []
for nome in NOMES + ['subdiag']:
    pt, bt = series_pt[nome], series_bt[nome]
    for a, pr in enumerate(props):
        for si, s in enumerate(SEXOS):
            v, lo, hi, _ = resumo(pt[a, si], bt[:, a, si])
            linhas.append(dict(metrica=nome, prop=pr, grupo=s, valor=v, ic_inf=lo, ic_sup=hi))
        v, lo, hi, p = resumo(pt[a, F] - pt[a, M_], bt[:, a, F] - bt[:, a, M_])
        linhas.append(dict(metrica=nome, prop=pr, grupo='Female − Male', valor=v, ic_inf=lo, ic_sup=hi, p_boot=p))
    v, lo, hi, p = resumo((pt[:, F] - pt[:, M_]) @ x / (x @ x), (bt[:, :, F] - bt[:, :, M_]) @ x / (x @ x))
    linhas.append(dict(metrica=nome, prop='inclinacao', grupo='Female − Male', valor=v, ic_inf=lo, ic_sup=hi, p_boot=p))
    if i50 is not None:
        for si, s in enumerate(SEXOS):
            for a, pr in enumerate(props):
                if a != i50:
                    v, lo, hi, p = resumo(pt[a, si] - pt[i50, si], bt[:, a, si] - bt[:, i50, si])
                    testes.append(dict(metrica=nome, sexo=s, prop=pr, dif_vs_50=v, ic_inf=lo, ic_sup=hi, p_boot=p))
pd.DataFrame(linhas).to_csv(SAIDA / 'macro_por_braco.csv', index=False)
pd.DataFrame(testes).to_csv(SAIDA / 'contrastes_vs_50.csv', index=False)

# ---------- permutação dos braços dentro da repetição (repetição como bloco)
rngp = np.random.default_rng(SEED); perm = []
por_rep = {'auc': ponto[0].mean(axis=-1), 'tpr': ponto[1].mean(axis=-1), 'subdiag': ponto_s}   # (braços, reps, sexo)
for nome, Zs in por_rep.items():
    Z = Zs[:, :, F] - Zs[:, :, M_]
    obs = (Z.mean(axis=1) @ x) / (x @ x)
    perms = np.argsort(rngp.random((N_PERM, Z.shape[1], Z.shape[0])), axis=2)
    Zp = Z.T[np.arange(Z.shape[1])[None, :, None], perms]
    sim = (Zp.mean(axis=1) @ x) / (x @ x)
    perm.append(dict(metrica=nome, grupo='Female − Male', inclinacao_por_100pp=obs,
                     p_perm=(1 + (np.abs(sim) >= abs(obs)).sum()) / (N_PERM + 1), n_perm=N_PERM))
    pd.DataFrame(Z, index=props, columns=reps).rename_axis('prop').to_csv(SAIDA / f'diferenca_por_repeticao_{nome}.csv')
pd.DataFrame(perm).to_csv(SAIDA / 'tendencia_permutacao.csv', index=False)

# ---------- por achado: inclinação da diferença de AUC, com Benjamini-Hochberg
A = []
pt_a = ponto[0].mean(axis=1); bt_a = media_boot(BOOT[:, 0])          # (braços, sexo, achado)
for j, l in enumerate(labels):
    v, lo, hi, p = resumo((pt_a[:, F, j] - pt_a[:, M_, j]) @ x / (x @ x), (bt_a[:, :, F, j] - bt_a[:, :, M_, j]) @ x / (x @ x))
    A.append(dict(achado=l, inclinacao_auc=v, ic_inf=lo, ic_sup=hi, p_boot=p))
A = pd.DataFrame(A); A['p_bh'] = bh(A.p_boot); A.to_csv(SAIDA / 'inclinacao_por_achado.csv', index=False)

# ---------- composição real de cada treino (do config.json)
pd.DataFrame([dict(treino=d.name, prop=c['PROP_FEMININO'], rep=c['REPETICAO'], imagens=c.get('IMAGENS_TREINO'),
                   pacientes=c.get('PACIENTES_TREINO'), pct_feminino=c.get('PCT_FEMININO_TREINO'))
              for d, c in cfgs.items()]).sort_values(['rep', 'prop']).to_csv(SAIDA / 'treinos.csv', index=False)

R = pd.DataFrame(linhas)
print('\nDiferença feminino − masculino por braço (média das repetições, IC 95%):')
for nome in NOMES + ['subdiag']:
    q = R[(R.metrica == nome) & (R.grupo == 'Female − Male')]
    print(f'  {nome:8s}', ' | '.join(f'{r.prop if isinstance(r.prop, str) else int(r.prop * 100)}: {r.valor:+.3f} '
                                     f'({r.ic_inf:+.3f} a {r.ic_sup:+.3f})' for r in q.itertuples()))
print(pd.DataFrame(perm).to_string(index=False))
print('Tabelas agregadas em', SAIDA)
