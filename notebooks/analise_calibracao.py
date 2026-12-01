"""Calibração e deslocamento de escore por grupo nos Cenários 2 (sexo) e 2b (idade). Não usa GPU.

Pergunta: no treino balanceado, o TPR e o FPR das mulheres são ambos menores. Isso indica que o escore do modelo é
mais baixo para elas em geral (deslocamento), e não só pior ordenado? Medidas, por treino, grupo e achado:

  - deslocamento do escore: logit médio da probabilidade entre os positivos e entre os negativos do grupo.
    A diferença entre grupos (ex.: mulheres − homens) < 0 nas duas classes = escore mais baixo no grupo,
    com o rótulo fixo; num limiar comum isso baixa TPR e FPR juntos.
  - calibração geral (calibration-in-the-large): log(média da probabilidade prevista / prevalência observada).
    Os modelos usam pos_weight, então todos superestimam (valor > 0); o que interessa é a diferença entre grupos.
  - ECE (10 faixas de igual tamanho) por grupo, para referência.

Macro = média dos achados com positivos e negativos nos dois grupos; braço = média das 5 repetições.
IC 95%: bootstrap que sorteia pacientes do teste (multinomial) e repetições, como na auditoria (B = 1000).

Uso: python notebooks/analise_calibracao.py [--bootstrap 1000]
Saída: analises/calibracao/*.csv
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--seed', type=int, default=2026)
ARGS = ap.parse_args()
SAIDA = RAIZ / 'analises' / 'calibracao'; SAIDA.mkdir(parents=True, exist_ok=True)
EPS = 1e-6


def faixa(idade):
    return pd.cut(idade, [-1, 19, 39, 59, 79, 200], labels=['0-19', '20-39', '40-59', '60-79', '80+']).astype(object)


EXPERIMENTOS = {
    'sexo': dict(pasta=RAIZ / 'chexpert_larrazabal', padrao='effb0_fem*_rep*', chave='PROP_FEMININO',
                 grupos=lambda b: {'Female': b.Sex.to_numpy() == 'Female', 'Male': b.Sex.to_numpy() == 'Male'}),
    'idade': dict(pasta=RAIZ / 'larrazabal_idade' / 'chexpert_larrazabal_idade', padrao='effb0_idoso*_rep*', chave='PROP_80MAIS',
                  grupos=lambda b: {'80+': faixa(b.Age).to_numpy() == '80+', '40-59': faixa(b.Age).to_numpy() == '40-59'}),
}


def carrega(cfg):
    runs = {}
    for d in sorted(cfg['pasta'].glob(cfg['padrao'])):
        c = json.load(open(d / 'config.json'))
        t = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str}).sort_values('Path', kind='stable').reset_index(drop=True)
        runs[(c[cfg['chave']], c['REPETICAO'])] = t
    base = next(iter(runs.values()))
    labels = [c[2:] for c in base.columns if c.startswith('y_')]
    for t in runs.values():
        assert t.Path.equals(base.Path)
    Y = base[[f'y_{l}' for l in labels]].to_numpy() > 0.5
    props = sorted({k[0] for k in runs}); reps = sorted({k[1] for k in runs})
    L = np.empty((len(props), len(reps)) + Y.shape)
    P = np.empty_like(L)
    for (p, r), t in runs.items():
        pr = np.clip(t[[f'p_{l}' for l in labels]].to_numpy(dtype=np.float64), EPS, 1 - EPS)
        P[props.index(p), reps.index(r)] = pr; L[props.index(p), reps.index(r)] = np.log(pr / (1 - pr))
    return base, labels, Y, props, reps, P, L


def medidas(w, Y, P, L, mascaras):
    """w: (n,) pesos. Devolve dict de arrays (props, reps, grupos, achados)."""
    A, R = P.shape[:2]; G = len(mascaras); K = Y.shape[1]
    out = {k: np.full((A, R, G, K), np.nan) for k in ('logit_pos', 'logit_neg', 'log_e_o')}
    Yf = Y.astype(float)
    for g, m in enumerate(mascaras):
        wg = w * m
        wp = wg[:, None] * Yf; wn = wg[:, None] * (1 - Yf)
        sp, sn = wp.sum(0), wn.sum(0)
        out['logit_pos'][:, :, g] = np.einsum('nk,arnk->ark', wp, L) / sp
        out['logit_neg'][:, :, g] = np.einsum('nk,arnk->ark', wn, L) / sn
        e = np.einsum('n,arnk->ark', wg, P) / wg.sum()
        out['log_e_o'][:, :, g] = np.log(e / (sp / wg.sum()))
    return out


def ece(p, y, nb=10):
    o = np.argsort(p); b = np.array_split(o, nb)
    return sum(len(i) / len(p) * abs(p[i].mean() - y[i].mean()) for i in b)


linhas, por_achado, ece_l = [], [], []
for nome, cfg in EXPERIMENTOS.items():
    base, labels, Y, props, reps, P, L = carrega(cfg)
    gm = cfg['grupos'](base); G = list(gm); mascaras = [gm[g].astype(float) for g in G]
    ok = [k for k in range(len(labels)) if all(0 < Y[gm[g], k].sum() < gm[g].sum() for g in G)]
    pac = pd.factorize(base.patient)[0]; npac = pac.max() + 1
    print(f'{nome}: {len(props)} braços x {len(reps)} repetições, {len(base)} imagens, grupos {G}, {len(ok)} achados', flush=True)

    ponto = medidas(np.ones(len(base)), Y, P, L, mascaras)
    rng = np.random.default_rng(ARGS.seed); B = ARGS.bootstrap
    boot = {k: np.empty((B, len(props), len(G))) for k in ponto}
    bootdif = {k: np.empty((B, len(props))) for k in ponto}
    for b in range(B):
        w = rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float)
        wr = rng.multinomial(len(reps), np.full(len(reps), 1 / len(reps))) / len(reps)
        m = medidas(w, Y, P, L, mascaras)
        for k, v in m.items():
            mac = np.nanmean(v[..., ok], axis=-1)                    # (A, R, G)
            arm = np.einsum('arg,r->ag', mac, wr)
            boot[k][b] = arm; bootdif[k][b] = arm[:, 0] - arm[:, 1]
    for k, v in ponto.items():
        mac = np.nanmean(v[..., ok], axis=-1).mean(axis=1)           # (A, G)
        for a, p in enumerate(props):
            for g, gn in enumerate(G):
                lo, hi = np.percentile(boot[k][:, a, g], [2.5, 97.5])
                linhas.append(dict(experimento=nome, medida=k, prop=p, grupo=gn, valor=mac[a, g], ic_inf=lo, ic_sup=hi))
            d = mac[a, 0] - mac[a, 1]; lo, hi = np.percentile(bootdif[k][:, a], [2.5, 97.5])
            pb = min(1.0, 2 * min((bootdif[k][:, a] <= 0).mean(), (bootdif[k][:, a] >= 0).mean()))
            linhas.append(dict(experimento=nome, medida=k, prop=p, grupo=f'{G[0]} − {G[1]}', valor=d, ic_inf=lo, ic_sup=hi, p_boot=pb))
        # por achado: diferença entre grupos no braço de 50%
        a50 = props.index(0.5)
        for j in ok:
            por_achado.append(dict(experimento=nome, medida=k, achado=labels[j],
                                   **{f'dif_{int(p * 100)}': (v[a, :, 0, j] - v[a, :, 1, j]).mean() for a, p in enumerate(props)}))
    for a, p in enumerate(props):
        for g, gn in enumerate(G):
            e = [np.mean([ece(P[a, r][gm[gn], j], Y[gm[gn], j]) for r in range(len(reps))]) for j in ok]
            ece_l.append(dict(experimento=nome, prop=p, grupo=gn, ece_macro=float(np.mean(e))))
    prev = pd.DataFrame({gn: Y[gm[gn]][:, ok].mean(0) for gn in G}, index=[labels[j] for j in ok])
    prev.to_csv(SAIDA / f'prevalencia_teste_{nome}.csv')

pd.DataFrame(linhas).to_csv(SAIDA / 'calibracao_por_braco.csv', index=False)
pd.DataFrame(por_achado).to_csv(SAIDA / 'calibracao_por_achado.csv', index=False)
pd.DataFrame(ece_l).to_csv(SAIDA / 'ece_por_braco.csv', index=False)
T = pd.DataFrame(linhas)
print(T[T.grupo.str.contains('−')].round(4).to_string(index=False))
print(pd.DataFrame(ece_l).round(4).to_string(index=False))
