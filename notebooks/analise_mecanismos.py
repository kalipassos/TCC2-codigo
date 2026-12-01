"""Mecanismos dos vieses Não usa GPU. Só agregados em analises/mecanismos/.

Hipótese central: atalho pela prevalência do grupo. O modelo codifica sexo e idade (sondas) e usa esses atributos como
substitutos da prevalência de cada rótulo no grupo; com um limiar único, o deslocamento de escore vira diferença de TPR,
FPR e subdiagnóstico, sem mudar o AUC dentro do grupo.

  M1  observacional: deslocamento do logit entre grupos (imagens normais, negativas e positivas para o rótulo) contra a
      diferença de log-odds da prevalência do rótulo no treino (Δprior), achado a achado; E0 (calibrado) e E2.
  M2  causal (experimento natural): nos braços dos Cenários 2/2b em que o treino só tem um grupo, o modelo não pode
      aprender a prevalência por grupo. (a) CheXpert, E0, braços 0/50/100: inclinação de M1 por braço; (b) BRAX,
      Cenário 2 (E2), braços 0 a 100: deslocamento do escore de "sem achados" e AUC desse rótulo por sexo.
  M3  decomposição do subdiagnóstico feminino no BRAX (P1): parte do deslocamento pela prevalência de "sem achados"
      (logit das mulheres menos Δprior, limiar fixo), parte da composição por tipo de achado (Oaxaca-Blinder, modelo
      ajustado nos homens) e resíduo.
  M4  AUC menor dos 80+ no CheXpert (P3): contra negativos normais e contra negativos com outros achados; deslocamento
      dos normais; estratos de incidência e de rótulos incertos.
  M5  correção pós-treino da prevalência por grupo (evidência do mecanismo, não proposta de solução):
      s' = s − [logit P(y|g) − logit P(y)], com P do treino; limiar único recalculado na validação corrigida.
  M6  teste causal por intervenção (E5 = E4 condicionado ao rótulo, Kamiran & Calders): desfechos P1-P4 e contrastes
      E5 − E2 e E5 − E4 (bootstrap hierárquico pareado de analise_escada.py); M1, M3 e M4 com o E5.

Estatística: bootstrap por paciente do teste (2.000; semente 2026), o mesmo sorteio para todos os modelos da base; em
médias de sementes/repetições, cada reamostragem vale para todas ao mesmo tempo (sementes fixas). Limiar de Youden da
validação, fixo no bootstrap. Regressões de M1/M2a: IC por bootstrap dos achados (2.000). Oaxaca: 200 reamostragens.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / 'experimentos')); sys.path.insert(0, str(RAIZ / 'notebooks'))
import comum  # noqa: E402
import analise_escada as E  # noqa: E402

B, SEED, B_OAXACA = 2000, 2026, 200
SAIDA = RAIZ / 'analises' / 'mecanismos'; SAIDA.mkdir(parents=True, exist_ok=True)
ABL = comum.TRABALHO / 'ablacao'
BRAX_C2 = Path(comum.TRABALHO / 'investigacao' / 'brax_cenario2')   # cópia de physionet_org/TCC2/brax_cenario2 (Drive)
L = comum.LABELS; NF = 'No Finding'; SEMENTES = (42, 43, 44)
ATRIB = {'sexo': ('Sex', ['Female'], 'Male'), 'faixa': ('faixa', ['0-19', '20-39', '60-79', '80+'], '40-59')}
POL = {'E0': 'ignorar', 'E2': 'ones', 'E3': 'ones', 'E4': 'ones', 'E5': 'ones'}


def lo(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))


def ic(v):
    return comum.ic95(v)


def treino_dir(base, deg, sem):
    raiz = ABL / 'bloco_e5' / base if deg == 'E5' else ABL / base
    ds = [d for d in raiz.glob(f'effb0_seed{sem}_{deg}_*') if (d / 'test_predictions.csv').exists()]
    ds = [d for d in ds if deg != 'E2' or d.name.endswith('_aug0_rwnenhum')]
    return ds[0] if ds else None


def ler(d):
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str}, low_memory=False)
    va = pd.read_csv(d / 'val_predictions.csv', dtype={'patient': str}, low_memory=False)
    for df in (te, va):
        df['faixa'] = comum.faixa_de(df['Age'])
    return te, va


_META = {}


def treino_base(base):
    if base not in _META:
        m = comum.carregar_meta(base); _META[base] = m[m.split == 'train'].reset_index(drop=True)
    return _META[base]


MIN_TREINO = 30   # positivos e negativos no treino, em cada grupo comparado, para a prevalência entrar em M1/M2a


def prev_logit(df, pol, col, grupos):
    """logit da prevalência de cada rótulo em cada grupo (entradas válidas na política pol) e no total; em '_n', o
    menor número de positivos ou de negativos válidos de cada rótulo em cada grupo."""
    y, mk = comum.rotulos(df, pol); g = df[col].to_numpy()
    out = {gg: lo((y[g == gg] * mk[g == gg]).sum(0) / np.maximum(mk[g == gg].sum(0), 1)) for gg in grupos}
    out['_n'] = {gg: np.minimum((y[g == gg] * mk[g == gg]).sum(0), ((1 - y[g == gg]) * mk[g == gg]).sum(0)) for gg in grupos}
    out['_total'] = lo((y * mk).sum(0) / mk.sum(0))
    return out


def estavel(pr, g, ref, k):
    return min(pr['_n'][g][k], pr['_n'][ref][k]) >= MIN_TREINO


def regressao(x, y, chave_achado, rng):
    """Inclinação, intercepto e r de y em x; IC por bootstrap dos achados (os grupos de um achado saem juntos)."""
    ok = np.isfinite(x) & np.isfinite(y); x, y, k = x[ok], y[ok], np.asarray(chave_achado)[ok]
    b, a = np.polyfit(x, y, 1); r = np.corrcoef(x, y)[0, 1]
    ach = np.unique(k); idx = {a_: np.flatnonzero(k == a_) for a_ in ach}; bs = []
    for _ in range(B):
        s = np.concatenate([idx[a_] for a_ in rng.choice(ach, len(ach))])
        if np.ptp(x[s]) > 0:
            bs.append(np.polyfit(x[s], y[s], 1)[0])
    lo_, hi_ = ic(bs)
    return dict(inclinacao=b, ic_inf=lo_, ic_sup=hi_, intercepto=a, r=r, n_pontos=int(ok.sum()), n_achados=len(ach))


# --- M1 -----------------------------------------------------------------------------------------------------------
def deslocamentos(te, col, grupos, ref):
    """Δlogit (grupo − ref) de cada rótulo, em imagens normais (sem nenhum achado) negativas, negativas e positivas."""
    normal = te[f'y_{NF}'].to_numpy() == 1; g = te[col].to_numpy(); out = []
    for gg in grupos:
        a, b = g == gg, g == ref
        for j, l in enumerate(L[1:], 1):
            s = lo(te[f'p_{l}']); y = te[f'y_{l}'].to_numpy()
            r = dict(grupo=gg, achado=l)
            for nome, sel in (('normais', normal & (y == 0)), ('neg', y == 0), ('pos', y == 1)):
                ok = min((sel & a).sum(), (sel & b).sum()) >= 10
                r[nome] = s[sel & a].mean() - s[sel & b].mean() if ok else np.nan
            out.append(r)
    return pd.DataFrame(out)


def m1(degraus=('E0', 'E2', 'E4', 'E5')):
    rng = np.random.default_rng(SEED); pontos, regs = [], []
    for base in ('brax', 'chexpert'):
        tr = treino_base(base)
        for attr, (col, grupos, ref) in ATRIB.items():
            for deg in degraus:
                pr = prev_logit(tr, POL[deg], col, grupos + [ref])
                ds = []
                for sem in SEMENTES:
                    d = treino_dir(base, deg, sem)
                    if d is None:
                        continue
                    q = deslocamentos(ler(d)[0], col, grupos, ref); q['semente'] = sem; ds.append(q)
                if not ds:
                    continue
                q = pd.concat(ds).groupby(['grupo', 'achado'], as_index=False)[['normais', 'neg', 'pos']].mean()
                q['dprior'] = [pr[g][L.index(a)] - pr[ref][L.index(a)] for g, a in zip(q.grupo, q.achado)]
                q = q[[estavel(pr, g, ref, L.index(a)) for g, a in zip(q.grupo, q.achado)]]
                q = q.assign(base=base, atributo=attr, degrau=deg, sementes=len(ds)); pontos.append(q)
                for alvo in ('normais', 'neg', 'pos'):
                    regs.append(dict(base=base, atributo=attr, degrau=deg, imagens=alvo,
                                     **regressao(q.dprior.to_numpy(), q[alvo].to_numpy(), q.achado, rng)))
    P, R = pd.concat(pontos), pd.DataFrame(regs)
    P.to_csv(SAIDA / 'm1_pontos.csv', index=False); R.to_csv(SAIDA / 'm1_regressao.csv', index=False)
    return R


# --- M2 -----------------------------------------------------------------------------------------------------------
def m2a():
    """CheXpert, E0, braços 0/50/100 dos Cenários 2 (sexo) e 2b (idade): inclinação do Δlogit nos normais contra o
    Δprior natural (treino completo). O treino de um braço extremo só tem um dos dois grupos."""
    tr = treino_base('chexpert'); linhas, difs = [], []
    for pasta, attr, col, g, ref, pref in (('cenario2_e0', 'sexo', 'Sex', 'Female', 'Male', 'fem'),
                                           ('cenario2b_e0', 'idade', 'faixa', '80+', '40-59', 'idoso')):
        pr = prev_logit(tr, 'ignorar', col, [g, ref])
        ks = [k for k in range(1, len(L)) if estavel(pr, g, ref, k)]
        x = np.array([pr[g][k] - pr[ref][k] for k in ks]); nomes = [L[k] for k in ks]; Y = {}
        for braco in (0, 50, 100):
            ys = []
            for d in sorted((ABL / pasta).glob(f'effb0_{pref}{braco:03d}_rep*_E0')):
                q = deslocamentos(ler(d)[0], col, [g], ref).set_index('achado').loc[nomes]; ys.append(q.normais.to_numpy())
                linhas.append(dict(experimento=attr, braco=braco, repeticao=d.name, tipo='repeticao',
                                   **regressao(x, ys[-1], nomes, np.random.default_rng(SEED))))
            Y[braco] = np.mean(ys, 0)
            linhas.append(dict(experimento=attr, braco=braco, repeticao='média', tipo='media',
                               **regressao(x, Y[braco], nomes, np.random.default_rng(SEED))))
        # diferença de inclinação entre braços: bootstrap pareado dos achados (o mesmo sorteio nos dois braços)
        rng = np.random.default_rng(SEED); n = len(x)
        inc = lambda yv, s: np.polyfit(x[s], yv[s], 1)[0]
        for a, b in ((50, 0), (50, 100)):
            bs = []
            for _ in range(B):
                s = rng.integers(0, n, n)
                if np.ptp(x[s]) > 0:
                    bs.append(inc(Y[a], s) - inc(Y[b], s))
            lo_, hi_ = ic(bs); est = inc(Y[a], np.arange(n)) - inc(Y[b], np.arange(n))
            difs.append(dict(experimento=attr, contraste=f'{a}% − {b}%', diferenca_inclinacao=est, ic_inf=lo_, ic_sup=hi_,
                             p_boot=E.p_boot(np.asarray(bs)), n_achados=n))
    R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'm2a_bracos_chexpert.csv', index=False)
    D = pd.DataFrame(difs); D.to_csv(SAIDA / 'm2a_diferencas_bracos.csv', index=False); print(D.round(4).to_string())
    return R


def m2b():
    """BRAX, Cenário 2 (E2), braços 0 a 100, 5 repetições: deslocamento do logit de "sem achados" (F − M) nas imagens
    com achado e nas normais, diferença de AUC desse rótulo e subdiagnóstico, com IC (bootstrap de pacientes)."""
    if not BRAX_C2.exists():
        print('M2b: sem as predições do Cenário 2 do BRAX em', BRAX_C2); return None
    tr = treino_base('brax'); y, _ = comum.rotulos(tr, 'ones')
    dprior = lo(y[tr.Sex == 'Female', 0].mean()) - lo(y[tr.Sex == 'Male', 0].mean())
    W = None; acc = {}
    for d in sorted(BRAX_C2.glob('effb0_fem*')):
        te, va = ler(d)
        if W is None:
            W = comum.pesos_bootstrap(te['patient'], B, SEED); one = np.ones((1, len(te)), np.float32)
        s = lo(te[f'p_{NF}']).astype(np.float32); nf = te[f'y_{NF}'].to_numpy() == 1
        F, M = (te.Sex == 'Female').to_numpy(), (te.Sex == 'Male').to_numpy()
        t = lo(comum.youden(va[f'y_{NF}'].to_numpy(), va[f'p_{NF}'].to_numpy()))
        med = lambda Wx, sel: (Wx @ (s * sel)) / (Wx @ sel.astype(np.float32))
        taxa = lambda Wx, sel: (Wx @ ((s >= t) & sel).astype(np.float32)) / (Wx @ sel.astype(np.float32))
        est = {'desloc_com_achado': lambda Wx: med(Wx, ~nf & F) - med(Wx, ~nf & M),
               'desloc_normais': lambda Wx: med(Wx, nf & F) - med(Wx, nf & M),
               'subdiag_F_M': lambda Wx: taxa(Wx, ~nf & F) - taxa(Wx, ~nf & M),
               'dAUC_semachados_F_M': lambda Wx: comum.auc_boot(Wx[:, F], nf[F], s[F]) - comum.auc_boot(Wx[:, M], nf[M], s[M])}
        braco = int(d.name[9:12])
        for k, f in est.items():
            acc.setdefault((braco, k), []).append((float(f(one)[0]), f(W)))
    linhas = []
    for (braco, k), v in sorted(acc.items()):
        bs = np.mean([b for _, b in v], 0); lo_, hi_ = ic(bs)
        linhas.append(dict(braco=braco, medida=k, valor=np.mean([p for p, _ in v]), ic_inf=lo_, ic_sup=hi_,
                           repeticoes=len(v), dprior_treino_natural=dprior))
    R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'm2b_bracos_brax.csv', index=False)
    return R


# --- M3 -----------------------------------------------------------------------------------------------------------
def m3(degraus=('E0', 'E2', 'E3', 'E4', 'E5')):
    tr = treino_base('brax'); y, _ = comum.rotulos(tr, 'ones')
    dprior = lo(y[tr.Sex == 'Female', 0].mean()) - lo(y[tr.Sex == 'Male', 0].mean())
    W = None; acc = {}; oax = []
    for deg in degraus:
        for sem in SEMENTES:
            d = treino_dir('brax', deg, sem)
            if d is None:
                continue
            te, va = ler(d)
            if W is None:
                W = comum.pesos_bootstrap(te['patient'], B, SEED); one = np.ones((1, len(te)), np.float32)
                Wo = W[:B_OAXACA]
            s = lo(te[f'p_{NF}']).astype(np.float32); doente = te[f'y_{NF}'].to_numpy() == 0
            F, M = (te.Sex == 'Female').to_numpy(), (te.Sex == 'Male').to_numpy()
            t = lo(comum.youden(va[f'y_{NF}'].to_numpy(), va[f'p_{NF}'].to_numpy()))
            sc = s - dprior * F
            taxa = lambda Wx, sel, sv: (Wx @ ((sv >= t) & sel).astype(np.float32)) / (Wx @ sel.astype(np.float32))
            med = lambda Wx, sel: (Wx @ (s * sel)) / (Wx @ sel.astype(np.float32))
            est = {'subdiag_F_M': lambda Wx: taxa(Wx, doente & F, s) - taxa(Wx, doente & M, s),
                   'subdiag_F_M_sem_prior': lambda Wx: taxa(Wx, doente & F, sc) - taxa(Wx, doente & M, sc),
                   'desloc_semachados_com_achado': lambda Wx: med(Wx, doente & F) - med(Wx, doente & M),
                   'dAUC_semachados_F_M': lambda Wx: comum.auc_boot(Wx[:, F], ~doente[F], s[F]) - comum.auc_boot(Wx[:, M], ~doente[M], s[M])}
            for k, f in est.items():
                acc.setdefault((deg, k), []).append((float(f(one)[0]), f(W)))
            # Oaxaca-Blinder por tipo de achado (modelo ajustado nos homens), no escore bruto e no sem prior
            X = te[[f'y_{l}' for l in L[1:]]].to_numpy(); X = np.c_[X, np.minimum(X.sum(1), 4)]
            for versao, sv in (('bruto', s), ('sem_prior', sc)):
                u = (sv >= t).astype(int)
                def decomp(w):
                    wm, wf = w[doente & M], w[doente & F]
                    clf = LogisticRegression(max_iter=2000).fit(X[doente & M], u[doente & M], sample_weight=wm)
                    esp = np.average(clf.predict_proba(X[doente & F])[:, 1], weights=wf)
                    rf, rm = np.average(u[doente & F], weights=wf), np.average(u[doente & M], weights=wm)
                    return rf - rm, esp - rm, rf - esp
                p0 = decomp(np.ones(len(te)))
                bs = np.array([decomp(Wo[i]) for i in range(B_OAXACA)])
                oax.append(dict(degrau=deg, semente=sem, versao=versao, gap=p0[0], explicado_tipo=p0[1], residual=p0[2],
                                **{f'boot_{n}': list(bs[:, i]) for i, n in enumerate(('gap', 'explicado_tipo', 'residual'))}))
    linhas = []
    for (deg, k), v in sorted(acc.items()):
        bs = np.mean([b for _, b in v], 0); lo_, hi_ = ic(bs)
        linhas.append(dict(degrau=deg, medida=k, valor=np.mean([p for p, _ in v]), ic_inf=lo_, ic_sup=hi_,
                           sementes=len(v), dprior_semachados=dprior))
    O = pd.DataFrame(oax)
    for (deg, versao), q in O.groupby(['degrau', 'versao']):
        for n in ('gap', 'explicado_tipo', 'residual'):
            bs = np.mean(np.stack(q[f'boot_{n}'].to_list()), 0); lo_, hi_ = ic(bs)
            linhas.append(dict(degrau=deg, medida=f'oaxaca_{versao}_{n}', valor=q[n].mean(), ic_inf=lo_, ic_sup=hi_,
                               sementes=len(q), dprior_semachados=dprior))
    R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'm3_decomposicao_brax.csv', index=False)
    return R


# --- M4 -----------------------------------------------------------------------------------------------------------
def m4(degraus=('E0', 'E2', 'E5')):
    W = None; acc = {}
    for deg in degraus:
        for sem in SEMENTES:
            d = treino_dir('chexpert', deg, sem)
            if d is None:
                continue
            te, _ = ler(d)
            if W is None:
                W = comum.pesos_bootstrap(te['patient'], B, SEED); one = np.ones((1, len(te)), np.float32)
            Y = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; P = te[[f'p_{l}' for l in L]].to_numpy()
            fx = te.faixa.to_numpy(); o, j = fx == '80+', fx == '40-59'; nf = Y[:, 0]
            elig = [k for k in range(1, len(L)) if Y[:, k].sum() >= 30]
            ks3 = [k for k in elig if all((Y[:, k] & (fx == f)).sum() >= 10 for f in comum.AGE_LABELS)]
            ap, pa = (te['AP/PA'] == 'AP').to_numpy(), (te['AP/PA'] == 'PA').to_numpy()
            sem_inc = ~(te[[f'yraw_{l}' for l in L]].to_numpy() == -1).any(1)

            def gap_auc(Wx, neg_fn, extra=None):
                difs = []
                for k in ks3:
                    outros = np.delete(Y, [0, k], 1).any(1); neg = neg_fn(Y[:, k], nf, outros)
                    v = []
                    for g in (o, j):
                        sel = g & (Y[:, k] | neg) & (True if extra is None else extra)
                        if Y[sel, k].sum() < 10 or (~Y[sel, k]).sum() < 10:
                            return np.full(Wx.shape[0], np.nan)
                        v.append(comum.auc_boot(Wx[:, sel], Y[sel, k], P[sel, k]))
                    difs.append(v[0] - v[1])
                return np.mean(difs, 0)
            todos = lambda y, nf_, ou: ~y
            normais = lambda y, nf_, ou: ~y & nf_
            comorb = lambda y, nf_, ou: ~y & ou
            S = lo(P).astype(np.float32)
            desl = lambda Wx: np.mean([(Wx @ (S[:, k] * (nf & o))) / (Wx @ (nf & o).astype(np.float32))
                                       - (Wx @ (S[:, k] * (nf & j))) / (Wx @ (nf & j).astype(np.float32)) for k in ks3], 0)
            est = {'P3_todos_negativos': lambda Wx: gap_auc(Wx, todos),
                   'P3_negativos_normais': lambda Wx: gap_auc(Wx, normais),
                   'P3_negativos_com_outros_achados': lambda Wx: gap_auc(Wx, comorb),
                   'P3_so_AP': lambda Wx: gap_auc(Wx, todos, ap), 'P3_so_PA': lambda Wx: gap_auc(Wx, todos, pa),
                   'P3_sem_rotulo_incerto': lambda Wx: gap_auc(Wx, todos, sem_inc),
                   'desloc_logit_normais_80_vs_40_59': desl}
            for k, f in est.items():
                acc.setdefault((deg, k), []).append((float(f(one)[0]), f(W)))
            if deg == 'E2' and sem == 42:
                fr = {f: dict(pct_AP=ap[fx == f].mean(), pct_normais=nf[fx == f].mean(), pct_algum_incerto=(~sem_inc)[fx == f].mean(),
                              n=int((fx == f).sum())) for f in ('40-59', '80+')}
                pd.DataFrame(fr).T.to_csv(SAIDA / 'm4_perfil_faixas.csv')
    tr = treino_base('chexpert'); y, _ = comum.rotulos(tr, 'ones')
    n_normais_80 = int(((tr.faixa == '80+').to_numpy() & (y[:, 0] == 1)).sum())
    linhas = []
    for (deg, k), v in sorted(acc.items()):
        bs = np.mean([b for _, b in v], 0); lo_, hi_ = ic(bs)
        linhas.append(dict(degrau=deg, medida=k, valor=np.mean([p for p, _ in v]), ic_inf=lo_, ic_sup=hi_, sementes=len(v),
                           normais_80mais_no_treino=n_normais_80))
    R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'm4_idosos_auc.csv', index=False)
    return R


# --- M5 -----------------------------------------------------------------------------------------------------------
def m5(degraus=('E0', 'E2')):
    linhas = []
    for base, col, ref, alvos in (('brax', 'Sex', 'Male', ['Female']), ('chexpert', 'faixa', '40-59', ['20-39', '80+'])):
        tr = treino_base(base); grupos = sorted(g for g in pd.unique(tr[col]) if isinstance(g, str) and g in
                                                  ['Female', 'Male'] + comum.AGE_LABELS)
        W = None
        for deg in degraus:
            pr = prev_logit(tr, POL[deg], col, grupos); A = {g: pr[g] - pr['_total'] for g in grupos}
            acc = {}
            for sem in SEMENTES:
                d = treino_dir(base, deg, sem)
                if d is None:
                    continue
                te, va = ler(d)
                if W is None:
                    W = comum.pesos_bootstrap(te['patient'], B, SEED); one = np.ones((1, len(te)), np.float32)
                Yt = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; g = te[col].to_numpy()
                ok = [k for k in range(1, len(L)) if Yt[:, k].sum() >= 30]
                for versao in ('original', 'corrigido'):
                    def S(df):
                        s = lo(df[[f'p_{l}' for l in L]].to_numpy())
                        if versao == 'corrigido':
                            s = s - np.stack([A.get(x, np.zeros(len(L))) for x in df[col]])
                        return s
                    sv, st = S(va), S(te)
                    th = np.array([lo(comum.youden(va[f'y_{l}'].to_numpy(), expit(sv[:, k]))) for k, l in enumerate(L)])
                    PR = st >= th; doente = ~Yt[:, 0]
                    taxa = lambda Wx, num, den: (Wx @ num.astype(np.float32)) / (Wx @ den.astype(np.float32))
                    est = {'AUC_macro': lambda Wx: np.mean([comum.auc_boot(Wx, Yt[:, k], st[:, k]) for k in ok], 0),
                           'subdiag_geral': lambda Wx: taxa(Wx, doente & PR[:, 0], doente)}
                    for gg in alvos:
                        a, b = g == gg, g == ref
                        ks = [k for k in ok if (Yt[:, k] & a).sum() >= 10 and (Yt[:, k] & b).sum() >= 10]
                        est[f'subdiag {gg} − {ref}'] = (lambda a, b: lambda Wx: taxa(Wx, doente & a & PR[:, 0], doente & a)
                                                        - taxa(Wx, doente & b & PR[:, 0], doente & b))(a, b)
                        est[f'TPR {gg} − {ref}'] = (lambda a, b, ks: lambda Wx: np.mean(
                            [taxa(Wx, Yt[:, k] & a & PR[:, k], Yt[:, k] & a) - taxa(Wx, Yt[:, k] & b & PR[:, k], Yt[:, k] & b) for k in ks], 0))(a, b, ks)
                        est[f'FPR {gg} − {ref}'] = (lambda a, b: lambda Wx: np.mean(
                            [taxa(Wx, ~Yt[:, k] & a & PR[:, k], ~Yt[:, k] & a) - taxa(Wx, ~Yt[:, k] & b & PR[:, k], ~Yt[:, k] & b) for k in ok], 0))(a, b)
                    # definições exatas dos primários da escada (analise_escada.desfechos_treino): mesmo conjunto de achados
                    if base == 'brax':
                        a, b = g == 'Female', g == 'Male'
                        ks2 = [k for k in range(len(L)) if (Yt[:, k] & a).sum() >= 10 and (Yt[:, k] & b).sum() >= 10]
                        est['P1 (def. escada) subdiag F − M'] = est['subdiag Female − Male']
                        est['P2 (def. escada) TPR macro F − M'] = (lambda a, b, ks: lambda Wx: np.mean(
                            [taxa(Wx, Yt[:, k] & a & PR[:, k], Yt[:, k] & a) - taxa(Wx, Yt[:, k] & b & PR[:, k], Yt[:, k] & b) for k in ks], 0))(a, b, ks2)
                    else:
                        fx = comum.faixa_de(te['Age']); G = {f: fx == f for f in comum.AGE_LABELS}
                        gs = [f for f in comum.AGE_LABELS if G[f].any()]
                        ks4 = [k for k in range(len(L)) if all((Yt[:, k] & G[f]).sum() >= 10 for f in gs)]
                        a, b = G['80+'], G['40-59']
                        est['P4 (def. escada) FPR macro 80+ − 40-59'] = (lambda a, b, ks: lambda Wx: np.mean(
                            [taxa(Wx, ~Yt[:, k] & a & PR[:, k], ~Yt[:, k] & a) - taxa(Wx, ~Yt[:, k] & b & PR[:, k], ~Yt[:, k] & b) for k in ks], 0))(a, b, ks4)
                    for k, f in est.items():
                        acc.setdefault((versao, k), []).append((float(f(one)[0]), f(W)))
            for k in sorted({k for _, k in acc}):
                vo, vc = acc['original', k], acc['corrigido', k]
                bo, bc = np.mean([b for _, b in vo], 0), np.mean([b for _, b in vc], 0)
                po, pc = np.mean([p for p, _ in vo]), np.mean([p for p, _ in vc])
                lo_o, hi_o = ic(bo); lo_c, hi_c = ic(bc); lo_e, hi_e = ic(bc - bo)
                linhas.append(dict(base=base, degrau=deg, medida=k, original=po, original_ic=f'{lo_o:.4f} a {hi_o:.4f}',
                                   corrigido=pc, corrigido_ic=f'{lo_c:.4f} a {hi_c:.4f}', efeito=pc - po,
                                   efeito_ic_inf=lo_e, efeito_ic_sup=hi_e, sementes=len(vo)))
    R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'm5_correcao_pos_treino.csv', index=False)
    return R


# --- M6 -----------------------------------------------------------------------------------------------------------
def m6():
    """E5 contra E2 e E4 nos primários P1-P4, com a mesma estatística da escada (analise_escada.contrastar)."""
    if not any(treino_dir(b, 'E5', s) for b in ('brax', 'chexpert') for s in SEMENTES):
        print('M6: nenhum E5 concluído'); return None
    rng = np.random.default_rng(SEED + 1); boot, por_treino = {}, []
    for base in ('brax', 'chexpert'):
        W = None
        for deg in ('E0', 'E2', 'E4', 'E5'):
            for sem in SEMENTES:
                d = treino_dir(base, deg, sem)
                if d is None:
                    continue
                if W is None:
                    te0 = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
                    W = comum.pesos_bootstrap(te0['patient'], B, SEED)
                out, auc_m, _ = E.desfechos_treino(base, d, W)
                for cod, (v, b) in out.items():
                    boot[cod, deg, sem] = (v, b); lo_, hi_ = ic(b[:1000])
                    por_treino.append(dict(base=base, degrau=deg, semente=sem, desfecho=cod, valor=v, ic_inf=lo_,
                                           ic_sup=hi_, auc_macro=auc_m, treino=d.name))
    C = pd.DataFrame(E.contrastar(boot, E.DESFECHOS, [('E5', 'E2', 'teste causal (E5 − E2)'),
                                                      ('E5', 'E4', 'condicionar ao rótulo (E5 − E4)'),
                                                      ('E5', 'E0', 'E5 − E0')], rng))
    if len(C):
        C['p_holm'] = E.holm(C.p_boot)
    pd.DataFrame(por_treino).to_csv(SAIDA / 'm6_e5_por_treino.csv', index=False)
    C.to_csv(SAIDA / 'm6_e5_contrastes.csv', index=False)
    return C


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--partes', default='m1,m2a,m2b,m3,m4,m5,m6')
    o = ap.parse_known_args()[0]
    pd.set_option('display.width', 250)
    for parte in o.partes.split(','):
        print(f'\n===== {parte} =====', flush=True)
        r = globals()[parte]()
        if r is not None:
            print(r.drop(columns=[c for c in r.columns if c.startswith('boot_')], errors='ignore').round(4).to_string(), flush=True)
