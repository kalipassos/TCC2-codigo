"""Análise da escada de tratamentos. Não usa GPU.

Desfechos primários (diferenças com sinal contra a referência; teste com rótulos U-Ones; limiar de Youden da
validação inteira de cada modelo, fixo no bootstrap):
  P1 BRAX      subdiagnóstico F - M (imagens com achado declaradas No Finding)
  P2 BRAX      TPR macro F - M (conjunto comum: achados com >= 10 positivos em cada sexo)
  P3 CheXpert  AUC macro 80+ - 40-59 (achados sem No Finding com >= 30 positivos e >= 10 em cada faixa; H4)
  P4 CheXpert  FPR macro 80+ - 40-59 (conjunto comum: >= 10 positivos em todas as faixas)
  P5 CheXpert, Cenário 2: inclinação da diferença de AUC F - M em função da proporção feminina (0, 50, 100%;
     repetições 0 a 2), E0 contra E2 (E2 = treinos existentes em chexpert_larrazabal/)

Estatística: por treino, bootstrap por paciente do teste (1.000; semente 2026). Contraste entre degraus = diferença
das médias das sementes, com IC por bootstrap hierárquico pareado (2.000: o mesmo sorteio de pacientes para todos os
modelos; sementes sorteadas com reposição em cada degrau). Holm nos primários P1-P4 x contrastes, com o E4 − E2
(p_holm; p_holm_sem_e4 = família só de E0 a E3). Classificação: atenua /
amplifica (IC exclui 0; atenua se o degrau tratado fica mais perto de zero), equivalente (IC dentro da margem: +-0,01
de AUC, +-0,02 de TPR, FPR e subdiagnóstico), inconclusivo. Bloco C: inclinação por mínimos quadrados, diferença
E0 - E2 com bootstrap hierárquico (pacientes + repetições) e permutação das proporções dentro de cada repetição.

Entradas: <trabalho>/ablacao/{brax,chexpert,cenario2_e0}/ e chexpert_larrazabal/. Saída (só agregados):
analises/ablacao/escada_por_treino.csv, escada_contrastes.csv, escada_calibracao.csv, cenario2_e0.csv e figuras
(cada uma em PNG e PDF).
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
ap.add_argument('--bootstrap', type=int, default=2000)
ap.add_argument('--seed', type=int, default=2026)
ap.add_argument('--permutacoes', type=int, default=10000)
ap.add_argument('--so-calibracao', action='store_true', help='gera só a figura de calibração e sai')
ARGS = ap.parse_known_args()[0]   # parse_known_args: o módulo também é importado por analise_bloco_d.py
SAIDA = RAIZ / 'analises' / 'ablacao'; SAIDA.mkdir(parents=True, exist_ok=True)
ABL = comum.TRABALHO / 'ablacao'
L, NF = comum.LABELS, 'No Finding'
B_TREINO = 1000          # reamostragens usadas no IC de cada treino (as primeiras do mesmo sorteio)

DESFECHOS = {   # código: (base, descrição, tipo de margem)
    'P1': ('brax', 'subdiagnóstico F − M', 0.02),
    'P2': ('brax', 'TPR macro F − M', 0.02),
    'P3': ('chexpert', 'AUC macro 80+ − 40-59', 0.01),
    'P4': ('chexpert', 'FPR macro 80+ − 40-59', 0.02),
}
CONTRASTES = [('E2', 'E0', 'receita (E2 − E0)'), ('E1', 'E0', 'pos_weight (E1 − E0)'),
              ('E2', 'E1', 'incerteza (E2 − E1)'), ('E3', 'E2', 'aumento (E3 − E2)'), ('E4', 'E2', 'mitigação (E4 − E2)')]


def treinos_da_escada():
    out = {}
    for base in ('brax', 'chexpert'):
        for d in sorted((ABL / base).glob('*')):
            if not all((d / f).exists() for f in ('config.json', 'test_predictions.csv', 'val_predictions.csv')):
                continue
            c = json.load(open(d / 'config.json'))
            if c['ARCH'] != 'effb0' or c.get('CENARIO2_PROP') is not None:
                continue
            out[base, c['DEGRAU'], int(c['SEED'])] = d
    return out


def desfechos_treino(base, d, W):
    """Valor pontual e vetor bootstrap (linhas de W) de cada desfecho primário da base."""
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    va = pd.read_csv(d / 'val_predictions.csv', dtype={'patient': str})
    Y = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; P = te[[f'p_{l}' for l in L]].to_numpy()
    thr = np.array([comum.youden(va[f'y_{l}'], va[f'p_{l}']) for l in L]); PR = P >= thr
    one = np.ones((1, len(te)), np.float32)
    rate = lambda Wx, num, den: (Wx @ num.astype(np.float32)) / (Wx @ den.astype(np.float32))
    out = {}
    both = lambda f: (float(f(one)[0]), f(W))
    if base == 'brax':
        sexo = te.Sex.to_numpy(); F, M = sexo == 'Female', sexo == 'Male'
        doente, sub = ~Y[:, 0], PR[:, 0]
        out['P1'] = both(lambda Wx: rate(Wx, doente & F & sub, doente & F) - rate(Wx, doente & M & sub, doente & M))
        ks = [k for k in range(len(L)) if (Y[:, k] & F).sum() >= 10 and (Y[:, k] & M).sum() >= 10]
        out['P2'] = both(lambda Wx: np.mean([rate(Wx, Y[:, k] & PR[:, k] & F, Y[:, k] & F)
                                             - rate(Wx, Y[:, k] & PR[:, k] & M, Y[:, k] & M) for k in ks], 0))
    else:
        faixa = comum.faixa_de(te['Age'])
        G = {f: faixa == f for f in comum.AGE_LABELS}
        elig = [k for k in range(1, len(L)) if Y[:, k].sum() >= 30]
        ks3 = [k for k in elig if all((Y[:, k] & G[f]).sum() >= 10 for f in comum.AGE_LABELS)]
        o, j = G['80+'], G['40-59']
        p3 = float(np.mean([roc_auc_score(Y[o, k], P[o, k]) - roc_auc_score(Y[j, k], P[j, k]) for k in ks3]))
        b3 = np.mean([comum.auc_boot(W[:, o], Y[o, k], P[o, k]) - comum.auc_boot(W[:, j], Y[j, k], P[j, k])
                      for k in ks3], 0)
        out['P3'] = (p3, b3)
        gs = [f for f in comum.AGE_LABELS if G[f].any()]
        ks4 = [k for k in range(len(L)) if all((Y[:, k] & G[f]).sum() >= 10 for f in gs)]
        neg = ~Y
        out['P4'] = both(lambda Wx: np.mean([rate(Wx, neg[:, k] & PR[:, k] & o, neg[:, k] & o)
                                             - rate(Wx, neg[:, k] & PR[:, k] & j, neg[:, k] & j) for k in ks4], 0))
    auc_m = float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(len(L)) if Y[:, k].sum() >= 30]))
    return out, auc_m, te[comum.EXPORT_COLS[base][0]].to_numpy()


def p_boot(d):
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / len(d)))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def classifica(est_a, est_b, lo, hi, margem):
    if lo > 0 or hi < 0:
        return 'atenua' if abs(est_a) < abs(est_b) else 'amplifica'
    if -margem <= lo and hi <= margem:
        return 'equivalente'
    return 'inconclusivo'


def contrastar(boot, desfechos, contrastes, rng):
    """Contrastes entre degraus: diferença das médias das sementes, IC por bootstrap hierárquico pareado.
    boot[(cod, degrau, semente)] = (valor, vetor bootstrap com o mesmo sorteio de pacientes em todos os modelos)."""
    linhas = []
    for cod, (base, desc, margem) in desfechos.items():
        for a, b, nome in contrastes:
            sa = sorted(s for (c, g, s) in boot if c == cod and g == a)
            sb = sorted(s for (c, g, s) in boot if c == cod and g == b)
            if not sa or not sb:
                continue
            ma = np.mean([boot[cod, a, s][0] for s in sa]); mb = np.mean([boot[cod, b, s][0] for s in sb])
            n = ARGS.bootstrap
            ia = rng.integers(0, len(sa), (n, len(sa))); ib = rng.integers(0, len(sb), (n, len(sb)))
            Ba = np.stack([boot[cod, a, s][1] for s in sa]); Bb = np.stack([boot[cod, b, s][1] for s in sb])
            da = Ba[ia, np.arange(n)[:, None]].mean(1); db = Bb[ib, np.arange(n)[:, None]].mean(1)
            d = da - db; lo, hi = comum.ic95(d)
            linhas.append(dict(desfecho=cod, base=base, descricao=desc, contraste=nome, degrau_a=a, degrau_b=b,
                               media_a=ma, media_b=mb, estimativa=ma - mb, ic_inf=lo, ic_sup=hi, p_boot=p_boot(d),
                               margem=margem, sementes_a='|'.join(map(str, sa)), sementes_b='|'.join(map(str, sb)),
                               valores_a='|'.join(f'{boot[cod, a, s][0]:.4f}' for s in sa),
                               valores_b='|'.join(f'{boot[cod, b, s][0]:.4f}' for s in sb),
                               classificacao=classifica(ma, mb, lo, hi, margem)))
    return linhas


def escada():
    runs = treinos_da_escada()
    if not runs:
        print('Nenhum treino da escada concluído.'); return None, None
    rng = np.random.default_rng(ARGS.seed + 1)   # sorteio das sementes (o de pacientes usa ARGS.seed)
    por_treino, boot = [], {}
    for base in ('brax', 'chexpert'):
        ks = sorted(k for k in runs if k[0] == base)
        if not ks:
            continue
        chave_ref, W = None, None
        for k in ks:
            if W is None:
                te0 = pd.read_csv(runs[k] / 'test_predictions.csv', dtype={'patient': str})
                W = comum.pesos_bootstrap(te0['patient'], ARGS.bootstrap, ARGS.seed)
            out, auc_m, chaves = desfechos_treino(base, runs[k], W)
            if chave_ref is None:
                chave_ref = chaves
            assert (chaves == chave_ref).all(), 'teste diferente entre treinos: o pareamento exige o mesmo teste'
            for cod, (v, b) in out.items():
                lo, hi = comum.ic95(b[:B_TREINO]); boot[cod, k[1], k[2]] = (v, b)
                por_treino.append(dict(base=base, degrau=k[1], semente=k[2], desfecho=cod,
                                       descricao=DESFECHOS[cod][1], valor=v, ic_inf=lo, ic_sup=hi, auc_macro=auc_m,
                                       treino=runs[k].name))
    T = pd.DataFrame(por_treino)
    linhas = contrastar(boot, DESFECHOS, CONTRASTES, rng)
    C = pd.DataFrame(linhas)
    if len(C):
        # família de Holm = primários P1 a P4 x todos os contrastes, com o E4 − E2.
        # p_holm_sem_e4 guarda a família só do núcleo (E0 a E3), usada antes do aval, para comparação.
        C['p_holm'] = holm(C.p_boot)
        nucleo = (C.degrau_a != 'E4').to_numpy()
        C['p_holm_sem_e4'] = np.nan
        C.loc[nucleo, 'p_holm_sem_e4'] = holm(C.p_boot[nucleo])
    T.to_csv(SAIDA / 'escada_por_treino.csv', index=False); C.to_csv(SAIDA / 'escada_contrastes.csv', index=False)
    return T, C


# --- Bloco C ------------------------------------------------------------------------------------------------------
def dif_auc_sexo(d, W):
    cfg = json.load(open(d / 'config.json')); te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    sexo = te.Sex.to_numpy(); ponto, bt = {}, {}
    for s in ('Female', 'Male'):
        m = sexo == s; a, ab = [], []
        for l in cfg['MONITOR']:
            y = te[f'y_{l}'].to_numpy()[m]; p = te[f'p_{l}'].to_numpy()[m]
            if 0 < y.sum() < len(y):
                a.append(roc_auc_score(y, p)); ab.append(comum.auc_boot(W[:, m], y > 0.5, p))
        ponto[s], bt[s] = np.mean(a), np.mean(ab, 0)
    return ponto['Female'] - ponto['Male'], bt['Female'] - bt['Male'], te['Path'].to_numpy(), te['patient']


def inclinacao(props, difs):
    x = np.asarray(props, float); y = np.asarray(difs, float)
    return float(np.polyfit(x, y, 1)[0])   # por 100 p.p. (proporção de 0 a 1)


def analise_inclinacao(val, props, rng, medida, grupos=('E0', 'E2')):
    """Inclinação por grupo (mínimos quadrados), diferença com bootstrap hierárquico (pacientes + repetições) e
    permutação das proporções dentro de cada repetição. val[(grupo, (prop, rep))] = (valor, vetor bootstrap)."""
    linhas = []
    inc, inc_b = {}, {}
    comuns = sorted(set(k for (g, k) in val if g == grupos[0]) & set(k for (g, k) in val if g == grupos[1]))
    reps_ok = sorted({r for (_, r) in comuns if all((p, r) in comuns for p in props)})
    for g in grupos:
        ks = [(p, r) for r in reps_ok for p in props]
        inc[g] = inclinacao([p for p, _ in ks], [val[g, k][0] for k in ks])
        for k in ks:
            linhas.append(dict(degrau=g, prop=k[0], rep=k[1], medida=medida, valor=val[g, k][0],
                               ic_inf=comum.ic95(val[g, k][1])[0], ic_sup=comum.ic95(val[g, k][1])[1]))
    # bootstrap hierárquico: pacientes (coluna b) + repetições sorteadas com reposição (as mesmas nos dois degraus)
    n = ARGS.bootstrap; nr = len(reps_ok)
    sr = rng.integers(0, nr, (n, nr))
    for g in grupos:
        Bm = np.stack([[val[g, (p, r)][1] for p in props] for r in reps_ok])   # (rep, prop, b)
        x = np.tile(props, nr)
        sl = np.empty(n)
        for b in range(n):
            y = Bm[sr[b], :, b].reshape(-1)
            sl[b] = np.polyfit(x, y, 1)[0]
        inc_b[g] = sl
    d = inc_b[grupos[0]] - inc_b[grupos[1]]
    # permutação das proporções dentro de cada repetição (repetição como bloco)
    perm = {}
    for g in grupos:
        Y = np.array([[val[g, (p, r)][0] for p in props] for r in reps_ok]); sim = np.empty(ARGS.permutacoes)
        for i in range(ARGS.permutacoes):
            sim[i] = inclinacao(np.concatenate([rng.permutation(props) for _ in reps_ok]), Y.reshape(-1))
        perm[g] = float((1 + (np.abs(sim) >= abs(inc[g])).sum()) / (ARGS.permutacoes + 1))
    for g in grupos:
        lo, hi = comum.ic95(inc_b[g])
        linhas.append(dict(degrau=g, prop='inclinacao', rep='|'.join(map(str, reps_ok)), medida='inclinacao_por_100pp',
                           valor=inc[g], ic_inf=lo, ic_sup=hi, p_perm=perm[g]))
    lo, hi = comum.ic95(d)
    linhas.append(dict(degrau=f'{grupos[0]} − {grupos[1]}', prop='inclinacao', rep='|'.join(map(str, reps_ok)),
                       medida='dif_inclinacao', valor=inc[grupos[0]] - inc[grupos[1]], ic_inf=lo, ic_sup=hi, p_boot=p_boot(d)))
    return linhas


def bloco_c():
    props, reps = (0.0, 0.5, 1.0), (0, 1, 2)
    nome = lambda p, r, sfx: f'effb0_fem{int(round(p * 100)):03d}_rep{r}{sfx}'
    pastas = {'E2': {(p, r): RAIZ / 'chexpert_larrazabal' / nome(p, r, '') for p in props for r in reps},
              'E0': {(p, r): ABL / 'cenario2_e0' / nome(p, r, '_E0') for p in props for r in reps}}
    pastas = {g: {k: d for k, d in v.items() if (d / 'test_predictions.csv').exists() and (d / 'config.json').exists()}
              for g, v in pastas.items()}
    if not pastas['E0']:
        print('Bloco C: nenhum treino E0 concluído.'); return None
    W, chave = None, None
    val = {}
    for g, v in pastas.items():
        for k, d in v.items():
            if W is None:
                te0 = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
                W = comum.pesos_bootstrap(te0['patient'], ARGS.bootstrap, ARGS.seed)
            pt, bt, ch, _ = dif_auc_sexo(d, W)
            chave = ch if chave is None else chave
            assert (ch == chave).all()
            val[g, k] = (pt, bt)
    # conferência: o E2 reproduz diferenca_fem_masc.csv do Cenário 2
    ref = pd.read_csv(RAIZ / 'chexpert_larrazabal' / 'diferenca_fem_masc.csv').set_index(['prop', 'rep']).fem_menos_masc
    for (p, r), (pt, _) in ((k[1], v) for k, v in val.items() if k[0] == 'E2'):
        assert abs(ref[p, r] - pt) < 1e-9, (p, r, ref[p, r], pt)
    linhas = analise_inclinacao(val, props, np.random.default_rng(ARGS.seed + 2), 'dif_auc_F_M')
    R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'cenario2_e0.csv', index=False)
    return R


def salvar(fig, nome):
    """Grava a figura em PNG (150 dpi) e em PDF vetorial, com o mesmo nome (as figuras vão para o LaTeX)."""
    fig.tight_layout()
    fig.savefig(SAIDA / f'{nome}.png', dpi=150); fig.savefig(SAIDA / f'{nome}.pdf')


def figuras(T, C, R):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK2, GRID, SURF = '#52514e', '#e6e5e1', '#fcfcfb'
    COR = {'E0': '#8a8984', 'E1': '#c08a2b', 'E2': '#2a78d6', 'E3': '#3d9a6a', 'E4': '#b3478c'}
    plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                         'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.titlelocation': 'left', 'axes.titleweight': 'bold',
                         'legend.frameon': False, 'font.size': 9.5})
    if T is not None and len(T):
        cods = [c for c in DESFECHOS if c in set(T.desfecho)]
        fig, axes = plt.subplots(1, len(cods), figsize=(3.6 * len(cods), 3.4), squeeze=False)
        for ax, cod in zip(axes[0], cods):
            d = T[T.desfecho == cod]; degs = [g for g in COR if g in set(d.degrau)]
            for i, g in enumerate(degs):
                v = d[d.degrau == g]
                ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v.valor, s=18, color=COR[g],
                           alpha=0.6, lw=0)
                ax.errorbar(i + 0.25, v.valor.mean(), yerr=[[v.valor.mean() - v.ic_inf.mean()],
                                                            [v.ic_sup.mean() - v.valor.mean()]],
                            fmt='o', color=COR[g], ms=5, capsize=3)
            ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(range(len(degs))); ax.set_xticklabels(degs)
            ax.set_title(f'{cod}: {DESFECHOS[cod][1]}', fontsize=9.5)
        salvar(fig, 'escada_desfechos'); plt.close(fig)
    if R is not None:
        d = R[R.medida == 'dif_auc_F_M']
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        for g in ('E0', 'E2'):
            v = d[d.degrau == g]
            ax.scatter(100 * v.prop.astype(float) + (-2 if g == 'E0' else 2), v.valor, s=16, color=COR[g], alpha=0.5)
            m = v.groupby('prop').valor.mean()
            ax.plot(100 * m.index.astype(float), m.values, color=COR[g], marker='o', lw=2, label=g)
        ax.axhline(0, color=INK2, lw=0.8); ax.legend()
        ax.set_xlabel('% de mulheres no treino'); ax.set_ylabel('AUC macro mulheres − homens')
        ax.set_title('Cenário 2: E0 (cru) contra E2 (receita atual)')
        salvar(fig, 'cenario2_e0'); plt.close(fig)


CAL_GRUPOS = {'brax': ('Sex', ['Male', 'Female']), 'chexpert': ('faixa', ['40-59', '80+'])}


def calibracao_treino(d, nbins=10):
    """Por grupo (CAL_GRUPOS): curva de confiabilidade e ECE, juntando os achados com >= 30 positivos no teste.
    Rótulos U-Ones, como nos desfechos primários. ECE = soma nos 10 bins de |soma(p) − soma(y)| / n."""
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    te['faixa'] = comum.faixa_de(te['Age'])
    base = 'brax' if 'PngPath' in te.columns else 'chexpert'
    col, gs = CAL_GRUPOS[base]
    ks = [l for l in L if (te[f'y_{l}'] > 0.5).sum() >= 30]
    out = {}
    for g in ['todos'] + gs:
        s = te if g == 'todos' else te[te[col] == g]
        y = np.concatenate([s[f'y_{l}'].to_numpy() > 0.5 for l in ks]).astype(float)
        p = np.concatenate([s[f'p_{l}'].to_numpy() for l in ks])
        b = np.minimum((p * nbins).astype(int), nbins - 1)
        n = np.bincount(b, minlength=nbins); sp = np.bincount(b, p, nbins); sy = np.bincount(b, y, nbins)
        out[g] = dict(n=n, mp=np.divide(sp, n, out=np.full(nbins, np.nan), where=n > 0),
                      my=np.divide(sy, n, out=np.full(nbins, np.nan), where=n > 0),
                      ece=float(np.abs(sp - sy).sum() / len(p)), n_imagens=len(s))
    return out


def figura_calibracao(nbins=10, degraus=('E0', 'E2', 'E4')):
    """Curvas de confiabilidade por grupo nas 3 sementes (linhas finas) e a média das sementes (linha grossa; bins com
    >= 20 pares em todas as sementes), para E0, E2 e E4. Grava também escada_calibracao.csv com o ECE de cada treino
    (todos os degraus) e grupo."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tr = treinos_da_escada()
    cache, linhas = {}, []
    for (base, deg, sem), d in sorted(tr.items()):
        cal = calibracao_treino(d, nbins); cache[base, deg, sem] = cal
        for g, v in cal.items():
            linhas.append(dict(base=base, degrau=deg, semente=sem, grupo=g, ece=v['ece'], n_imagens=v['n_imagens'],
                               treino=d.name))
    T = pd.DataFrame(linhas); T.to_csv(SAIDA / 'escada_calibracao.csv', index=False)
    cor = ['#2a78d6', '#c0532b']
    fig, axes = plt.subplots(2, len(degraus), figsize=(3.4 * len(degraus), 6.6), squeeze=False)
    for i, base in enumerate(('brax', 'chexpert')):
        col, gs = CAL_GRUPOS[base]
        for j, deg in enumerate(degraus):
            ax = axes[i, j]; sems = sorted(s for (b, g, s) in cache if b == base and g == deg)
            for gi, g in enumerate(gs):
                curvas = [cache[base, deg, s][g] for s in sems]
                if not curvas:
                    continue
                for c in curvas:
                    ok = c['n'] >= 20
                    ax.plot(c['mp'][ok], c['my'][ok], color=cor[gi], lw=0.7, alpha=0.45)
                ok = np.all([c['n'] >= 20 for c in curvas], 0)
                mp = np.mean([c['mp'] for c in curvas], 0)[ok]; my = np.mean([c['my'] for c in curvas], 0)[ok]
                eces = [c['ece'] for c in curvas]
                ax.plot(mp, my, color=cor[gi], marker='o', ms=3, lw=1.8,
                        label=f'{g}: ECE {np.mean(eces):.3f} [{min(eces):.3f}–{max(eces):.3f}]')
            ax.plot([0, 1], [0, 1], color='#52514e', lw=0.8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(f'{base} {deg} ({len(sems)} sementes)', fontsize=9.5); ax.legend(fontsize=7, loc='upper left')
            if i == 1:
                ax.set_xlabel('probabilidade prevista')
            if j == 0:
                ax.set_ylabel('frequência observada')
    salvar(fig, 'escada_calibracao'); plt.close(fig)
    return T


if __name__ == '__main__':
    if ARGS.so_calibracao:
        figura_calibracao(); sys.exit(0)
    T, C = escada()
    R = bloco_c()
    figuras(T, C, R)
    figura_calibracao()
    if C is not None and len(C):
        print(C[['desfecho', 'contraste', 'media_a', 'media_b', 'estimativa', 'ic_inf', 'ic_sup', 'p_holm',
                 'p_holm_sem_e4', 'classificacao']].round(4).to_string(index=False))
    if R is not None:
        print(R[R.prop == 'inclinacao'].round(4).to_string(index=False))
    print('Tabelas e figuras em', SAIDA)
