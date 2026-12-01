"""Métricas de fairness prometidas no texto (introdução e metodologia), para os Cenários 1, 2, 2b e 3. Não usa GPU.

Para cada grupo e achado, no limiar de Youden escolhido na validação do próprio treino:
  - clássicas: sensibilidade (TPR), especificidade (1 − FPR), precisão (VPP), F1, taxa de falsos negativos (FNR)
  - taxa de predição positiva (TPP = (VP + FP) / n), base da paridade demográfica

Métricas de fairness, sempre do grupo "protegido" contra o de referência (mulheres − homens; 80+ − 40–59):
  - paridade demográfica (demographic parity):   diferença de TPP
  - impacto disparado (disparate impact):        razão de TPP (protegido / referência); regra dos 4/5: 0,8 a 1,25
  - igualdade de oportunidade (equal opportunity): diferença de TPR
  - equalized odds:                              max(|ΔTPR|, |ΔFPR|) por achado
  - diferença de FPR
  - subdiagnóstico (Seyyed-Kalantari et al., 2021): FPR de "No Finding" = fração dos pacientes COM achado que o
    modelo declara sem achado; diferença entre grupos

Agregação: métricas lineares (TPR, FPR, TPP, diferenças) = média dos achados; equalized odds = média do máximo por
achado; impacto disparado = média geométrica das razões por achado (razões não se somam), mais a contagem de achados
fora da regra dos 4/5. Precisão e F1 dependem da prevalência do grupo, por isso entram como descrição, não como
critério de fairness.

Fontes:
  - Cenários 2 e 2b: predições por imagem (chexpert_larrazabal/, larrazabal_idade/); braço = média das 5 repetições;
    IC 95% por bootstrap que sorteia pacientes do teste e repetições (B = 1000), como na auditoria.
  - Cenário 1: matrizes de confusão por grupo (seed 42, três arquiteturas, CheXpert e BRAX). Só estimativa pontual.
    Com o limiar de Youden por roc_curve, igual ao das demais análises
    (analises/fairness/matrizes_cenario1_roc_curve.csv; rode antes notebooks/analise_youden_harmonizado.py).
  - Cenário 3: tabela por grupo e achado (entre_bases/por_grupo_achado_entre_bases.csv). Só estimativa pontual.

Uso: python notebooks/analise_fairness.py [--bootstrap 1000]
Saída: analises/fairness/*.csv
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--seed', type=int, default=2026)
ARGS = ap.parse_args()
SAIDA = RAIZ / 'analises' / 'fairness'; SAIDA.mkdir(parents=True, exist_ok=True)
REGRA_45 = (0.8, 1.25)
NF = 'No Finding'


def faixa(idade):
    return pd.cut(idade, [-1, 19, 39, 59, 79, 200], labels=['0-19', '20-39', '40-59', '60-79', '80+']).astype(object)


def derivadas(tp, fp, fn, tn):
    """Métricas por grupo a partir das contagens (arrays de mesma forma)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        n = tp + fp + fn + tn
        return dict(TPR=tp / (tp + fn), FPR=fp / (fp + tn), FNR=fn / (tp + fn), especificidade=tn / (fp + tn),
                    precisao=tp / (tp + fp), F1=2 * tp / (2 * tp + fp + fn), TPP=(tp + fp) / n)


def fairness(g1, g0):
    """g1, g0: dicts de derivadas(...) com o último eixo = achados. Devolve métricas agregadas (média dos achados)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        dtpr, dfpr = g1['TPR'] - g0['TPR'], g1['FPR'] - g0['FPR']
        di = g1['TPP'] / g0['TPP']
        return dict(paridade_demografica=np.nanmean(g1['TPP'] - g0['TPP'], -1),
                    impacto_disparado=np.exp(np.nanmean(np.log(di), -1)),
                    igualdade_oportunidade=np.nanmean(dtpr, -1),
                    equalized_odds=np.nanmean(np.maximum(np.abs(dtpr), np.abs(dfpr)), -1),
                    dif_FPR=np.nanmean(dfpr, -1),
                    dif_precisao=np.nanmean(g1['precisao'] - g0['precisao'], -1),
                    dif_F1=np.nanmean(g1['F1'] - g0['F1'], -1)), di


# =====================================================================================================================
# Cenários 2 e 2b: predições por imagem, bootstrap hierárquico
# =====================================================================================================================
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
        te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str}).sort_values('Path', kind='stable').reset_index(drop=True)
        va = pd.read_csv(d / 'val_predictions.csv')
        runs[(c[cfg['chave']], c['REPETICAO'])] = (te, va)
    base = next(iter(runs.values()))[0]
    labels = [c[2:] for c in base.columns if c.startswith('y_')]
    props = sorted({k[0] for k in runs}); reps = sorted({k[1] for k in runs})
    Y = base[[f'y_{l}' for l in labels]].to_numpy() > 0.5
    PR = np.empty((len(props), len(reps)) + Y.shape, dtype=np.float32)      # predição positiva (0/1) no limiar
    for (p, r), (te, va) in runs.items():
        assert te.Path.equals(base.Path)
        assert (te[[f'y_{l}' for l in labels]].to_numpy() > 0.5).tolist() == Y.tolist()
        thr = []
        for l in labels:
            fpr, tpr, th = roc_curve(va[f'y_{l}'], va[f'p_{l}'])
            thr.append(th[np.argmax(tpr - fpr)])                            # Youden na validação do treino
        PR[props.index(p), reps.index(r)] = te[[f'p_{l}' for l in labels]].to_numpy() >= np.array(thr)
    return base, labels, Y, props, reps, PR


def contagens(w, m, Y, PR):
    """Contagens ponderadas por (braço, repetição, achado) no grupo m."""
    wg = (w * m).astype(np.float32)
    Yf = Y.astype(np.float32)
    pos = wg @ Yf; tot = wg.sum()                                             # (K,)
    tp = np.einsum('n,nk,arnk->ark', wg, Yf, PR, optimize=True)
    pp = np.einsum('n,arnk->ark', wg, PR, optimize=True)
    fp = pp - tp; fn = pos - tp; tn = (tot - pos) - fp
    return tp, fp, fn, tn


def medidas(w, Y, PR, mascaras, ok, i_nf):
    """Devolve (por grupo: métricas (A,R)), (fairness: (A,R)), subdiagnóstico por grupo (A,R)."""
    der = []
    for m in mascaras:
        tp, fp, fn, tn = contagens(w, m, Y, PR)
        der.append(derivadas(tp, fp, fn, tn))
    grupo = [{k: np.nanmean(v[..., ok], -1) for k, v in d.items()} for d in der]
    fair, di = fairness({k: v[..., ok] for k, v in der[0].items()}, {k: v[..., ok] for k, v in der[1].items()})
    sub = [d['FPR'][..., i_nf] for d in der]
    return grupo, fair, sub, di


linhas, por_achado = [], []
for nome, cfg in EXPERIMENTOS.items():
    t0 = time.time()
    base, labels, Y, props, reps, PR = carrega(cfg)
    gm = cfg['grupos'](base); G = list(gm); mascaras = [gm[g] for g in G]
    ok = [k for k in range(len(labels)) if all(0 < Y[gm[g], k].sum() < gm[g].sum() for g in G)]   # como a auditoria
    i_nf = labels.index(NF)
    pac = pd.factorize(base.patient)[0]; npac = pac.max() + 1
    print(f'{nome}: {len(props)} braços x {len(reps)} repetições, {len(base)} imagens, {len(ok)} achados', flush=True)

    pg, pf, ps, pdi = medidas(np.ones(len(base)), Y, PR, mascaras, ok, i_nf)
    rng = np.random.default_rng(ARGS.seed); B = ARGS.bootstrap
    BG = {(g, k): np.empty((B, len(props))) for g in range(len(G)) for k in pg[0]}
    BF = {k: np.empty((B, len(props))) for k in pf}
    BS = {g: np.empty((B, len(props))) for g in range(len(G))}
    BSd = np.empty((B, len(props)))
    for b in range(B):
        w = rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(np.float32)
        wr = rng.multinomial(len(reps), np.full(len(reps), 1 / len(reps))) / len(reps)
        g_, f_, s_, _ = medidas(w, Y, PR, mascaras, ok, i_nf)
        for g in range(len(G)):
            for k, v in g_[g].items():
                BG[g, k][b] = v @ wr
            BS[g][b] = s_[g] @ wr
        for k, v in f_.items():
            BF[k][b] = (np.log(v) @ wr if k == 'impacto_disparado' else v @ wr)
        BSd[b] = (s_[0] - s_[1]) @ wr
        if (b + 1) % 200 == 0:
            print(f'  bootstrap {b + 1}/{B} ({time.time() - t0:.0f} s)', flush=True)

    def add(metrica, grupo, a, v, bt, log=False):
        lo, hi = np.nanpercentile(bt[:, a], [2.5, 97.5])
        if log:
            lo, hi = np.exp(lo), np.exp(hi)
        linhas.append(dict(cenario='2' if nome == 'sexo' else '2b', experimento=nome, prop=props[a], metrica=metrica,
                           grupo=grupo, valor=v, ic_inf=lo, ic_sup=hi))

    comp = f'{G[0]} − {G[1]}'
    for a in range(len(props)):
        for g, gn in enumerate(G):
            for k, v in pg[g].items():
                add(k, gn, a, v[a].mean(), BG[g, k])
            add('subdiagnostico_NF', gn, a, ps[g][a].mean(), BS[g])
        for k, v in pf.items():
            if k == 'impacto_disparado':
                add(k, f'{G[0]} / {G[1]}', a, np.exp(np.log(v[a]).mean()), BF[k], log=True)
            else:
                add(k, comp, a, v[a].mean(), BF[k])
        add('dif_subdiagnostico_NF', comp, a, (ps[0][a] - ps[1][a]).mean(), BSd)
        # regra dos 4/5: em quantos achados a razão média das repetições fica fora de 0,8–1,25
        di_a = np.exp(np.log(pdi[a]).mean(0))
        fora = int(((di_a < REGRA_45[0]) | (di_a > REGRA_45[1])).sum())
        linhas.append(dict(cenario='2' if nome == 'sexo' else '2b', experimento=nome, prop=props[a],
                           metrica='achados_fora_regra_4_5', grupo=f'{G[0]} / {G[1]}', valor=fora, n_achados=len(ok)))
        for j, k in enumerate(ok):
            por_achado.append(dict(cenario='2' if nome == 'sexo' else '2b', prop=props[a], achado=labels[k],
                                   impacto_disparado=di_a[j]))
    print(f'{nome}: {time.time() - t0:.0f} s', flush=True)

C2 = pd.DataFrame(linhas)
C2.to_csv(SAIDA / 'fairness_cenarios_2_2b.csv', index=False)
pd.DataFrame(por_achado).to_csv(SAIDA / 'impacto_disparado_por_achado_2_2b.csv', index=False)

# Conferência com o gabarito da auditoria (mesma regra de achados, limiar e bootstrap): TPR e FPR por braço
gab = pd.read_csv(RAIZ / 'auditoria' / 'gabarito_valores.csv', header=None)
ref = {}
for _, r in gab.iterrows():
    s = str(r[1])
    for met, nova in (('TPR', 'igualdade_oportunidade'), ('FPR', 'dif_FPR')):
        if s.startswith(f'{met} ') and '%' in s:
            exp = 'sexo' if 'mulheres' in s else 'idade'
            ref[(exp, nova, int(s.split()[-1].rstrip('%')) / 100)] = float(r[8])
dmax = 0
for (exp, met, p), v in ref.items():
    q = C2[(C2.experimento == exp) & (C2.metrica == met) & np.isclose(C2.prop, p)].valor.iloc[0]
    dmax = max(dmax, abs(q - v))
print(f'Conferência com a auditoria: {len(ref)} valores de TPR/FPR, maior diferença {dmax:.1e}')
assert len(ref) == 16 and dmax < 1e-6, 'TPR/FPR diferentes da auditoria'   # float32 no einsum

# =====================================================================================================================
# Cenário 1: matrizes de confusão por grupo (estimativa pontual)
# =====================================================================================================================
# Limiar de Youden: as matrizes antigas (notebooks/avaliacao_equidade.ipynb) usam uma variante que não agrupa empates
# de escore; todas as outras análises usam roc_curve. O Cenário 1 usa as matrizes refeitas com
# roc_curve (analises/fairness/matrizes_cenario1_roc_curve.csv, de notebooks/analise_youden_harmonizado.py). As matrizes
# antigas continuam sendo lidas só para a conferência com a auditoria, que foi feita sobre elas.
MATRIZES_ANTIGAS = (('CheXpert', RAIZ / 'notebooks/avaliacao/X_frontal_pw50_esauc_reg/matrizes_confusao_subgrupos.csv'),
                    ('BRAX', RAIZ / 'notebooks/X_frontal_pw50_esauc_reg/matrizes_confusao_subgrupos.csv'))
HARM = pd.read_csv(SAIDA / 'matrizes_cenario1_roc_curve.csv')


def cenario1(fontes):
    c1 = []
    for base_nome, M in fontes:
        M = M[M.treino.str.contains('_seed42_')]
        for treino, mt in M.groupby('treino'):
            modelo = {'effb0': 'B0', 'effb4': 'B4', 'dinov3': 'ViT'}[treino.split('_')[0]]
            for atr, ref_g, prot in (('sex', 'Male', ['Female']), ('age_group', '40-59', ['0-19', '20-39', '60-79', '80+'])):
                ma = mt[mt.atributo == atr]
                gs = sorted(ma.grupo.unique())
                # mesma regra do Cenário 1: achado entra se tiver >= 10 positivos em todos os grupos do atributo
                ach = [a for a, d in ma.groupby('achado') if len(d) == len(gs) and (d.n_pos >= 10).all()]
                tab = {g: ma[(ma.grupo == g) & ma.achado.isin(ach)].set_index('achado').loc[ach] for g in gs}
                der = {g: derivadas(*(t[c].to_numpy(float) for c in ('VP', 'FP', 'FN', 'VN'))) for g, t in tab.items()}
                for g in gs:
                    for k, v in der[g].items():
                        c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=g, metrica=k, valor=np.nanmean(v),
                                       n_achados=len(ach)))
                    if NF in ach:
                        c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=g, metrica='subdiagnostico_NF',
                                       valor=der[g]['FPR'][ach.index(NF)], n_achados=1))
                for g in prot:
                    f, di = fairness(der[g], der[ref_g])
                    for k, v in f.items():
                        c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=(f'{g} / {ref_g}' if k == 'impacto_disparado'
                                                                                             else f'{g} − {ref_g}'),
                                       metrica=k, valor=float(v), n_achados=len(ach)))
                    c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=f'{g} / {ref_g}', metrica='achados_fora_regra_4_5',
                                   valor=int(((di < REGRA_45[0]) | (di > REGRA_45[1])).sum()), n_achados=len(ach)))
                    if NF in ach:
                        c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=f'{g} − {ref_g}', metrica='dif_subdiagnostico_NF',
                                       valor=der[g]['FPR'][ach.index(NF)] - der[ref_g]['FPR'][ach.index(NF)], n_achados=1))
    return pd.DataFrame(c1)


C1_antigo = cenario1([(b, pd.read_csv(a)) for b, a in MATRIZES_ANTIGAS])
# Conferência: TPR médio por sexo do B0 = gabarito da auditoria (0,720 / 0,728 no CheXpert; 0,644 / 0,742 no BRAX),
# feita sobre as matrizes antigas (limiar sem agrupar empates)
for base_nome, g, v in (('CheXpert', 'Female', 0.7202925025563115), ('CheXpert', 'Male', 0.7280574074321907),
                        ('BRAX', 'Female', 0.643699697219185), ('BRAX', 'Male', 0.7423818821565888)):
    q = C1_antigo[(C1_antigo.base == base_nome) & (C1_antigo.modelo == 'B0') & (C1_antigo.grupo == g) & (C1_antigo.metrica == 'TPR')].valor.iloc[0]
    assert abs(q - v) < 1e-9, (base_nome, g, q, v)
print('Conferência do Cenário 1 (TPR por sexo do B0, matrizes antigas) com a auditoria: ok')
C1 = cenario1([(b, HARM[HARM.base == b].drop(columns='base')) for b in ('CheXpert', 'BRAX')])
assert len(C1) == len(C1_antigo)
print(f'Cenário 1 com limiar roc_curve: maior |diferença| para as matrizes antigas = '
      f'{(C1.valor - C1_antigo.valor).abs().max():.4f}')
C1.to_csv(SAIDA / 'fairness_cenario1.csv', index=False)

# =====================================================================================================================
# Cenário 3: tabela por grupo e achado (estimativa pontual)
# =====================================================================================================================
Gt = pd.read_csv(RAIZ / 'entre_bases/por_grupo_achado_entre_bases.csv')
Rt = pd.read_csv(RAIZ / 'entre_bases/resumo_entre_bases.csv')
n_img = Rt.drop_duplicates(['teste', 'grupo']).set_index(['teste', 'grupo']).n_imagens
c3 = []
for (te, tr), d in Gt.groupby(['teste', 'treino']):
    def der_g(g, ach):
        t = d[d.grupo == g].set_index('achado').loc[ach]
        n = n_img[te, g]; pos = t.n_pos.to_numpy(float)
        tp = t.tpr.to_numpy() * pos; fp = t.fpr.to_numpy() * (n - pos)
        return derivadas(tp, fp, pos - tp, (n - pos) - fp)
    for atr, ref_g, prot in (('sexo', 'Male', ['Female']), ('idade', '40-59', ['0-19', '20-39', '60-79', '80+'])):
        ach = sorted(set.intersection(*[set(d[d.grupo == g].achado) for g in [ref_g] + prot]))
        for g in prot:
            f, di = fairness(der_g(g, ach), der_g(ref_g, ach))
            for k, v in f.items():
                c3.append(dict(teste=te, treino=tr, atributo=atr, grupo=(f'{g} / {ref_g}' if k == 'impacto_disparado' else f'{g} − {ref_g}'),
                               metrica=k, valor=float(v), n_achados=len(ach)))
            c3.append(dict(teste=te, treino=tr, atributo=atr, grupo=f'{g} / {ref_g}', metrica='achados_fora_regra_4_5',
                           valor=int(((di < REGRA_45[0]) | (di > REGRA_45[1])).sum()), n_achados=len(ach)))
            if NF in ach:
                i = ach.index(NF)
                c3.append(dict(teste=te, treino=tr, atributo=atr, grupo=f'{g} − {ref_g}', metrica='dif_subdiagnostico_NF',
                               valor=der_g(g, ach)['FPR'][i] - der_g(ref_g, ach)['FPR'][i], n_achados=1))
C3 = pd.DataFrame(c3)
C3.to_csv(SAIDA / 'fairness_cenario3.csv', index=False)
# Conferência: a diferença de TPR e FPR reconstruída tem de bater com a do notebook entre bases
D3 = pd.read_csv(RAIZ / 'entre_bases/diferencas_entre_bases.csv')
for (te, tr, comp, met), v in D3.set_index(['teste', 'treino', 'comparacao', 'metrica']).valor.items():
    nova = {'TPR': 'igualdade_oportunidade', 'FPR': 'dif_FPR'}.get(met)
    if nova and comp in ('Female − Male', '80+ − 40-59'):
        q = C3[(C3.teste == te) & (C3.treino == tr) & (C3.grupo == comp) & (C3.metrica == nova)].valor.iloc[0]
        assert abs(q - v) < 1e-9, (te, tr, comp, met, q, v)
print('Conferência do Cenário 3 com entre_bases: ok')
print('Tabelas em', SAIDA)
