"""Hipóteses sobre a origem das disparidades por sexo e idade (Cenário 1, modelos de cada base). Sem GPU.

Usa só as predições já salvas (cenario1/<base>/<treino>/{test,val}_predictions.csv). Cada hipótese vira uma medida
com IC 95% por bootstrap de pacientes do teste (1.000 reamostragens). O limiar único (Youden na validação inteira) fica
fixo, como nas demais análises; os limiares por grupo (H1) vêm de partes pequenas da validação, por isso a validação
também é reamostrada por paciente e esses limiares são recalculados em cada reamostragem.

H1 - Limiar por grupo. As disparidades de subdiagnóstico vêm do ponto de corte? Compara a diferença de subdiagnóstico
     entre grupos com o limiar único (Youden na validação inteira) e com um limiar de Youden por grupo (calculado na
     validação de cada sexo / faixa). Se a diferença some, o problema está no limiar; se fica, está na ordenação.
H2 - Escores por sexo. Entre imagens com achado, o escore de "No Finding" é mais alto no sexo feminino? Também entre as
     imagens sem achado? E a capacidade de separar com / sem achado (AUC de "No Finding") é igual nos dois sexos?
     Deslocamento nos dois conjuntos = escores mais altos para o grupo todo; AUC menor = o modelo separa pior.
H3 - Achados e número de achados. Em quais achados o subdiagnóstico feminino aparece (taxa de subdiagnóstico entre as
     imagens positivas para cada achado, por sexo)? A diferença entre os sexos se mantém depois de padronizada pelo
     número de achados por imagem (padronização direta, pesos = participação do estrato entre as imagens com achado)?
     O mesmo para as faixas etárias.
H4 - Idade e número de achados. A pior AUC na faixa de 80 anos ou mais vem de essas imagens terem mais achados ao mesmo
     tempo? Para cada achado, AUC dentro de estratos do número de OUTROS achados (0-1, 2-3, 4+), combinada com pesos
     comuns às duas faixas comparadas; depois média macro entre os achados elegíveis.
H5 - Custo do limiar por grupo. Quanto o limiar por grupo (H1) muda a taxa de falsos positivos (imagem sem achado
     declarada com achado) em cada grupo e no total, e quanto muda o subdiagnóstico total? Grupos sem limiar próprio
     ficam com o limiar único.

Regras do trabalho: subdiagnóstico = imagem com algum achado (No Finding = 0) declarada No Finding (escore >= limiar);
achado entra na média macro de um atributo se tiver >= 10 positivos em cada grupo do atributo (e >= 30 no total).
Saída (só agregados): analises/hipoteses_vies/*.csv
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
SAIDA = RAIZ / 'analises' / 'hipoteses_vies'; SAIDA.mkdir(parents=True, exist_ok=True)

NF = 'No Finding'
LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture',
          'Support Devices']
ACHADOS = LABELS[1:]
MIN_POS, MIN_POS_GRUPO, MIN_CELULA = 30, 10, 10
AGE_BINS, AGE_LABELS = [0, 20, 40, 60, 80, 200], ['0-19', '20-39', '40-59', '60-79', '80+']
SEXOS = ['Female', 'Male']
PARES_IDADE = [('20-39', '40-59'), ('60-79', '40-59'), ('80+', '40-59')]
SUFIXO = '_uones_frontal_pw50_esauc_reg'
CAP_NA = 4                       # número de achados por imagem: 1, 2, 3, 4+ (0 só aparece no CheXpert)
ESTR_OUTROS = [(0, 1), (2, 3), (4, 99)]


def faixa_de(df):
    idade = pd.to_numeric(df['Age'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    return pd.cut(idade, AGE_BINS, right=False, labels=AGE_LABELS).astype(object).to_numpy()


def youden(y, p, w=None):
    fpr, tpr, th = roc_curve(y, p, sample_weight=w)
    return th[np.argmax(tpr - fpr)]


def auc_w(inv, nu, y, w):
    wp, wn = w * y, w * (1 - y); Wp, Wn = wp.sum(), wn.sum()
    if Wp <= 0 or Wn <= 0:
        return np.nan
    bp = np.bincount(inv, weights=wp, minlength=nu); bn = np.bincount(inv, weights=wn, minlength=nu)
    return float((bp * (np.cumsum(bn) - bn + 0.5 * bn)).sum() / (Wp * Wn))


def prep_auc(idx, y, s):
    u, inv = np.unique(s[idx], return_inverse=True)
    return idx, inv, len(u), y[idx].astype(float)


def runs():
    for base in ('chexpert', 'brax'):
        for d in sorted((RAIZ / 'cenario1' / base).glob(f'*{SUFIXO}')):
            arq, sem = d.name[:-len(SUFIXO)].rsplit('_seed', 1)
            yield base, arq, int(sem), d


def analisar(base, arq, sem, d):
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    va = pd.read_csv(d / 'val_predictions.csv', dtype={'patient': str})
    Y = te[[f'y_{l}' for l in LABELS]].to_numpy() > 0.5
    P = te[[f'p_{l}' for l in LABELS]].to_numpy()
    sexo, faixa = te['Sex'].to_numpy(), faixa_de(te)
    vsexo, vfaixa = va['Sex'].to_numpy(), faixa_de(va)
    vy, vp = va[f'y_{NF}'].to_numpy(), va[f'p_{NF}'].to_numpy()
    pnf, doente = P[:, 0], ~Y[:, 0]
    na = Y[:, 1:].sum(1)
    na_c = np.minimum(na, CAP_NA)
    pac = pd.factorize(te['patient'])[0]; npac = pac.max() + 1
    vpac = pd.factorize(va['patient'])[0]; nvpac = vpac.max() + 1
    G = {**{s: sexo == s for s in SEXOS}, **{f: faixa == f for f in AGE_LABELS}}
    VG = {**{s: vsexo == s for s in SEXOS}, **{f: vfaixa == f for f in AGE_LABELS}}
    # grupos com limiar próprio: precisam de >= 10 imagens com e sem achado na validação
    g_lim = [g for g in G if min(VG[g].sum() - vy[VG[g]].sum(), vy[VG[g]].sum()) >= MIN_CELULA]
    elig = [k for k in range(1, len(LABELS)) if Y[:, k].sum() >= MIN_POS]
    ks_idade = [k for k in elig if all(Y[G[f], k].sum() >= MIN_POS_GRUPO for f in AGE_LABELS)]

    # H2: AUC de No Finding por sexo
    auc_nf = {s: prep_auc(np.flatnonzero(G[s]), Y[:, 0], pnf) for s in SEXOS}
    # H3: estratos de número de achados (padronização de sexo e de faixas)
    def estratos(g1, g0):
        cats = [c for c in np.unique(na_c[doente]) if ((doente & G[g1] & (na_c == c)).sum() >= MIN_CELULA
                                                       and (doente & G[g0] & (na_c == c)).sum() >= MIN_CELULA)]
        base_ = doente & (G[g1] | G[g0])
        return cats, np.array([(base_ & (na_c == c)).sum() for c in cats], float)
    est_na = {(g1, g0): estratos(g1, g0) for g1, g0 in [tuple(SEXOS)] + PARES_IDADE if g1 in G and G[g1].any()}
    # H3: achados com >= 10 imagens com achado em cada sexo
    ach_sexo = [k for k in range(1, len(LABELS)) if all((doente & G[s] & Y[:, k]).sum() >= MIN_CELULA for s in SEXOS)]
    # H4: AUC por achado e faixa, bruta e por estrato de outros achados
    h4 = {}
    for g1, g0 in PARES_IDADE:
        for k in ks_idade:
            outros = na - Y[:, k]
            cel = []
            for lo, hi in ESTR_OUTROS:
                m = (outros >= lo) & (outros <= hi)
                if all(Y[G[g] & m, k].sum() >= MIN_CELULA and (~Y[G[g] & m, k]).sum() >= MIN_CELULA for g in (g1, g0)):
                    cel.append(((G[g1] | G[g0]) & m).sum())
                    cel[-1] = (cel[-1], {g: prep_auc(np.flatnonzero(G[g] & m), Y[:, k], P[:, k]) for g in (g1, g0)})
            h4[g1, g0, k] = ({g: prep_auc(np.flatnonzero(G[g]), Y[:, k], P[:, k]) for g in (g1, g0)}, cel)

    T_UNICO = youden(vy, vp)

    def tx(w, m, pred):
        den = (w * m).sum()
        return (w * m * pred).sum() / den if den > 0 else np.nan

    def metricas(w, wv):
        out = {}
        t_unico = T_UNICO            # fixo, como nas demais análises (parte do modelo)
        t_grupo = {g: youden(vy[VG[g]], vp[VG[g]], wv[VG[g]]) for g in g_lim}
        sub_u = pnf >= t_unico
        out['H1', 'limiar', 'todos', 'unico'] = t_unico
        for g in g_lim:
            out['H1', 'limiar', g, 'grupo'] = t_grupo[g]
        sub_g = np.zeros(len(te), bool)
        for g in g_lim:
            if g in SEXOS:
                sub_g |= G[g] & (pnf >= t_grupo[g])
        sub_f = np.zeros(len(te), bool)
        for g in g_lim:
            if g in AGE_LABELS:
                sub_f |= G[g] & (pnf >= t_grupo[g])
        for g in G:
            out['H1', 'subdiag', g, 'unico'] = tx(w, doente & G[g], sub_u)
            if g in g_lim:
                out['H1', 'subdiag', g, 'grupo'] = tx(w, doente & G[g], sub_g if g in SEXOS else sub_f)
        for g1, g0 in [tuple(SEXOS)] + PARES_IDADE:
            for modo in ('unico', 'grupo'):
                a, b = out.get(('H1', 'subdiag', g1, modo), np.nan), out.get(('H1', 'subdiag', g0, modo), np.nan)
                out['H1', 'dif_subdiag', f'{g1} − {g0}', modo] = a - b
            out['H1', 'dif_subdiag', f'{g1} − {g0}', 'grupo − unico'] = (out['H1', 'dif_subdiag', f'{g1} − {g0}', 'grupo']
                                                                         - out['H1', 'dif_subdiag', f'{g1} − {g0}', 'unico'])
        # H5: custo do limiar por grupo em falsos positivos (imagens sem achado declaradas com achado)
        for esq, gs in (('sexo', SEXOS), ('faixa', AGE_LABELS)):
            pred = sub_u.copy()               # grupos sem limiar próprio ficam com o limiar único
            for g in gs:
                if g in g_lim:
                    pred[G[g]] = pnf[G[g]] >= t_grupo[g]
            for modo, pr in (('unico', sub_u), ('grupo', pred)):
                out['H5', 'subdiag_total', esq, modo] = tx(w, doente, pr)
                out['H5', 'fpr_total', esq, modo] = tx(w, ~doente, ~pr)
                for g in gs:
                    if g in g_lim:
                        out['H5', 'fpr', g, modo] = tx(w, ~doente & G[g], ~pr)
            for med in ('subdiag_total', 'fpr_total'):
                out['H5', med, esq, 'grupo − unico'] = out['H5', med, esq, 'grupo'] - out['H5', med, esq, 'unico']
            for g in gs:
                if g in g_lim:
                    out['H5', 'fpr', g, 'grupo − unico'] = out['H5', 'fpr', g, 'grupo'] - out['H5', 'fpr', g, 'unico']
        for g1, g0 in [tuple(SEXOS)] + PARES_IDADE:
            if g1 in g_lim and g0 in g_lim:
                for modo in ('unico', 'grupo'):
                    out['H5', 'dif_fpr', f'{g1} − {g0}', modo] = out['H5', 'fpr', g1, modo] - out['H5', 'fpr', g0, modo]
        # H2
        for s in SEXOS:
            for nome, m in (('com_achado', doente), ('sem_achado', ~doente)):
                out['H2', 'escore_NF', s, nome] = tx(w, m & G[s], pnf)
            ii, inv, nu, y = auc_nf[s]
            out['H2', 'AUC_NF', s, ''] = auc_w(inv, nu, y, w[ii])
        for nome in ('com_achado', 'sem_achado'):
            out['H2', 'escore_NF', 'Female − Male', nome] = out['H2', 'escore_NF', 'Female', nome] - out['H2', 'escore_NF', 'Male', nome]
        out['H2', 'AUC_NF', 'Female − Male', ''] = out['H2', 'AUC_NF', 'Female', ''] - out['H2', 'AUC_NF', 'Male', '']
        # H3: por achado (limiar único)
        for k in ach_sexo:
            for s in SEXOS:
                out['H3', 'subdiag_achado', s, LABELS[k]] = tx(w, doente & G[s] & Y[:, k], sub_u)
            out['H3', 'subdiag_achado', 'Female − Male', LABELS[k]] = (out['H3', 'subdiag_achado', 'Female', LABELS[k]]
                                                                      - out['H3', 'subdiag_achado', 'Male', LABELS[k]])
        for s in SEXOS:
            out['H3', 'n_achados', s, 'media'] = tx(w, doente & G[s], na)
        out['H3', 'n_achados', 'Female − Male', 'media'] = out['H3', 'n_achados', 'Female', 'media'] - out['H3', 'n_achados', 'Male', 'media']
        for f in AGE_LABELS:
            if (doente & G[f]).any():
                out['H3', 'n_achados', f, 'media'] = tx(w, doente & G[f], na)
            out['H3', 'prop_sem_achado', f, ''] = tx(w, G[f], ~doente)
        for (g1, g0), (cats, peso) in est_na.items():
            difs = [tx(w, doente & G[g1] & (na_c == c), sub_u) - tx(w, doente & G[g0] & (na_c == c), sub_u) for c in cats]
            out['H3', 'dif_subdiag', f'{g1} − {g0}', 'bruta'] = out['H1', 'dif_subdiag', f'{g1} − {g0}', 'unico']
            out['H3', 'dif_subdiag', f'{g1} − {g0}', 'padronizada_n_achados'] = float(np.dot(peso / peso.sum(), difs)) if cats else np.nan
        # H4
        for g1, g0 in PARES_IDADE:
            br, es = [], []
            for k in ks_idade:
                brutas, cel = h4[g1, g0, k]
                a = {g: auc_w(brutas[g][1], brutas[g][2], brutas[g][3], w[brutas[g][0]]) for g in (g1, g0)}
                br.append(a[g1] - a[g0])
                if cel:
                    pw = np.array([c[0] for c in cel], float); pw /= pw.sum()
                    dd = [auc_w(c[1][g1][1], c[1][g1][2], c[1][g1][3], w[c[1][g1][0]])
                          - auc_w(c[1][g0][1], c[1][g0][2], c[1][g0][3], w[c[1][g0][0]]) for c in cel]
                    es.append(float(np.dot(pw, dd)))
                else:
                    es.append(np.nan)
            if ks_idade:
                out['H4', 'dif_AUC', f'{g1} − {g0}', 'bruta'] = float(np.nanmean(br))
                out['H4', 'dif_AUC', f'{g1} − {g0}', 'padronizada_outros_achados'] = float(np.nanmean(es))
                out['H4', 'dif_AUC', f'{g1} − {g0}', 'padronizada − bruta'] = float(np.nanmean(es)) - float(np.nanmean(br))
                out['H4', 'achados', f'{g1} − {g0}', 'n_macro'] = len(ks_idade)
        return out

    um, umv = np.ones(len(te)), np.ones(len(va))
    ponto = metricas(um, umv)
    # conferências: pesos 1 reproduzem cálculo direto
    assert abs(ponto['H1', 'limiar', 'todos', 'unico'] - youden(vy, vp)) < 1e-12
    for s in SEXOS:
        assert abs(roc_auc_score(Y[G[s], 0], pnf[G[s]]) - ponto['H2', 'AUC_NF', s, '']) < 1e-9
        assert abs(((pnf >= youden(vy, vp))[doente & G[s]]).mean() - ponto['H1', 'subdiag', s, 'unico']) < 1e-12
    for g in g_lim:
        sub_h5 = (pnf >= ponto['H1', 'limiar', g, 'grupo'])[doente & G[g]].mean()
        assert abs(sub_h5 - ponto['H1', 'subdiag', g, 'grupo']) < 1e-12
        fp = (pnf < ponto['H1', 'limiar', g, 'grupo'])[~doente & G[g]].mean() if (~doente & G[g]).any() else np.nan
        assert np.isnan(fp) or abs(fp - ponto['H5', 'fpr', g, 'grupo']) < 1e-12
    rng = np.random.default_rng(ARGS.seed); BT = []
    for i in range(ARGS.bootstrap):
        w = rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float)
        wv = rng.multinomial(nvpac, np.full(nvpac, 1 / nvpac))[vpac].astype(float)
        BT.append(metricas(w, wv))
    linhas = []
    for chave, v in ponto.items():
        b = np.array([x.get(chave, np.nan) for x in BT], float); b = b[np.isfinite(b)]
        lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
        h, med, grupo, det = chave
        n_doentes = int((doente & G[grupo]).sum()) if grupo in G else np.nan
        linhas.append(dict(base=base, modelo=arq, semente=sem, hipotese=h, medida=med, grupo=grupo, detalhe=det,
                           valor=v, ic_inf=lo, ic_sup=hi, n_doentes=n_doentes))
    print(f'  {base} {arq} seed {sem}: ok', flush=True)
    return linhas


R = pd.DataFrame([l for r in runs() for l in analisar(*r)])
R.to_csv(SAIDA / 'hipoteses_vies.csv', index=False)

# conferência com análises anteriores (subdiagnóstico por sexo no BRAX, semente 42)
ant = pd.read_csv(RAIZ / 'analises' / 'subdiagnostico' / 'subdiagnostico_sementes.csv')
for _, r in R[(R.base == 'brax') & (R.medida == 'dif_subdiag') & (R.grupo == 'Female − Male') & (R.detalhe == 'unico')].iterrows():
    a = ant[(ant.modelo == r.modelo) & (ant.semente.astype(str) == str(r.semente)) & (ant.medida == 'bruta')]
    if len(a):
        assert abs(a.valor.iloc[0] - r.valor) < 1e-9, (r.modelo, r.semente)
print('conferência com subdiagnostico_sementes.csv: ok')

fmt = lambda r: f'{r.valor:+.3f} ({r.ic_inf:+.3f} a {r.ic_sup:+.3f})'
R['txt'] = R.apply(fmt, axis=1)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
s42 = R[R.semente == 42]
for h, q in [('H1', "medida == 'dif_subdiag'"), ('H2', "grupo == 'Female − Male' or medida == 'AUC_NF'"),
             ('H3', "medida == 'dif_subdiag' or medida == 'n_achados'"), ('H4', "medida == 'dif_AUC'")]:
    print(f'\n### {h}')
    print(s42[s42.hipotese == h].query(q).pivot_table(index=['base', 'grupo', 'detalhe'], columns='modelo', values='txt', aggfunc='first').to_string())
print('\n### H5 custo em falsos positivos (todas as execuções)')
print(R[R.hipotese == 'H5'].pivot_table(index=['base', 'medida', 'grupo', 'detalhe'], columns=['modelo', 'semente'], values='txt', aggfunc='first').to_string())
print('\n### H3 por achado (BRAX, Female − Male)')
print(R[(R.base == 'brax') & (R.medida == 'subdiag_achado')].pivot_table(index=['grupo', 'detalhe'], columns=['modelo', 'semente'], values='txt', aggfunc='first').to_string())
print('\n### H1 e H2 nas sementes (BRAX)')
print(R[(R.base == 'brax') & (((R.medida == 'dif_subdiag') & (R.grupo == 'Female − Male') & (R.hipotese == 'H1')) | ((R.hipotese == 'H2') & (R.grupo == 'Female − Male')))]
      .pivot_table(index=['medida', 'detalhe'], columns=['modelo', 'semente'], values='txt', aggfunc='first').to_string())
