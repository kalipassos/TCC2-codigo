"""Harmonização do limiar de Youden no Cenário 1. Não usa GPU.

O projeto tem duas implementações do limiar de Youden (escolhido na validação, por achado):
  - "equidade": a de notebooks/avaliacao_equidade.ipynb. Percorre os escores ordenados sem agrupar empates. Gerou as
    matrizes de confusão por subgrupo (matrizes_confusao_subgrupos.csv) que analise_fairness.py usa no Cenário 1.
  - "roc_curve": a de sklearn.metrics.roc_curve, usada em todas as outras análises (Cenários 2/2b, subdiagnóstico,
    hipóteses, treino misto, escada).

Este script:
  1. reconstrói as matrizes do Cenário 1 (seed 42, 3 arquiteturas, CheXpert e BRAX) com o limiar "equidade" e confere
     que são idênticas às publicadas (prova de que a reconstrução é fiel);
  2. refaz as matrizes com o limiar "roc_curve";
  3. recalcula as métricas de fairness do Cenário 1 (mesmas funções de analise_fairness.py) com as duas versões e
     grava a comparação.

Entradas (fora do git): cenario1/{chexpert,brax}/<treino>/{test,val}_predictions.csv
Saídas: analises/fairness/matrizes_cenario1_roc_curve.csv     (matrizes harmonizadas; entrada de analise_fairness.py)
        analises/fairness/youden_harmonizado_limiares.csv   (limiar por treino e achado, nas duas versões)
        analises/fairness/youden_harmonizado_cenario1.csv   (métricas de fairness do Cenário 1, nas duas versões)
Uso: python notebooks/analise_youden_harmonizado.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / 'analises' / 'fairness'
NF = 'No Finding'
AGE_BINS, AGE_LABELS = [0, 20, 40, 60, 80, 200], ['0-19', '20-39', '40-59', '60-79', '80+']
MATRIZES = {'CheXpert': RAIZ / 'notebooks/avaliacao/X_frontal_pw50_esauc_reg/matrizes_confusao_subgrupos.csv',
            'BRAX': RAIZ / 'notebooks/X_frontal_pw50_esauc_reg/matrizes_confusao_subgrupos.csv'}
PASTAS = {'CheXpert': RAIZ / 'cenario1/chexpert', 'BRAX': RAIZ / 'cenario1/brax'}


def youden_equidade(y, s):
    """Cópia de youden_threshold em notebooks/avaliacao_equidade.ipynb (sem agrupar empates)."""
    order = np.argsort(-s); ys, ss = y[order], s[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    return ss[np.argmax(tp / max(ys.sum(), 1) - fp / max((1 - ys).sum(), 1))]


def youden_roc(y, s):
    fpr, tpr, th = roc_curve(y, s)
    return th[np.argmax(tpr - fpr)]


def grupos(df):
    age = pd.to_numeric(df['Age'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    return {'sex': df['Sex'].to_numpy(),
            'age_group': pd.cut(age, AGE_BINS, right=False, labels=AGE_LABELS).astype(str).to_numpy()}


def matrizes(base, treino, chaves, regra):
    d = PASTAS[base] / treino
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    va = pd.read_csv(d / 'val_predictions.csv', dtype={'patient': str})
    g = grupos(te)
    achados = sorted(chaves.achado.unique())
    thr = {l: regra(va[f'y_{l}'].to_numpy(), va[f'p_{l}'].to_numpy()) for l in achados}
    out = []
    for _, k in chaves.iterrows():
        m = g[k.atributo] == k.grupo
        y = te[f'y_{k.achado}'].to_numpy()[m] > 0.5
        pr = te[f'p_{k.achado}'].to_numpy()[m] >= thr[k.achado]
        out.append(dict(treino=treino, atributo=k.atributo, grupo=k.grupo, achado=k.achado, n=int(m.sum()),
                        n_pos=int(y.sum()), VP=int((pr & y).sum()), FP=int((pr & ~y).sum()),
                        FN=int((~pr & y).sum()), VN=int((~pr & ~y).sum())))
    return pd.DataFrame(out), thr


# mesmas funções de analise_fairness.py (Cenário 1)
def derivadas(tp, fp, fn, tn):
    with np.errstate(invalid='ignore', divide='ignore'):
        n = tp + fp + fn + tn
        return dict(TPR=tp / (tp + fn), FPR=fp / (fp + tn), FNR=fn / (tp + fn), especificidade=tn / (fp + tn),
                    precisao=tp / (tp + fp), F1=2 * tp / (2 * tp + fp + fn), TPP=(tp + fp) / n)


def fairness(g1, g0):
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


def cenario1(M, base_nome):
    """Igual ao bloco 'Cenário 1' de analise_fairness.py."""
    c1 = []
    for treino, mt in M.groupby('treino'):
        modelo = {'effb0': 'B0', 'effb4': 'B4', 'dinov3': 'ViT'}[treino.split('_')[0]]
        for atr, ref_g, prot in (('sex', 'Male', ['Female']), ('age_group', '40-59', ['0-19', '20-39', '60-79', '80+'])):
            ma = mt[mt.atributo == atr]
            gs = sorted(ma.grupo.unique())
            ach = [a for a, d in ma.groupby('achado') if len(d) == len(gs) and (d.n_pos >= 10).all()]
            tab = {g: ma[(ma.grupo == g) & ma.achado.isin(ach)].set_index('achado').loc[ach] for g in gs}
            der = {g: derivadas(*(t[c].to_numpy(float) for c in ('VP', 'FP', 'FN', 'VN'))) for g, t in tab.items()}
            for g in gs:
                for k, v in der[g].items():
                    c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=g, metrica=k, valor=np.nanmean(v)))
                if NF in ach:
                    c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=g, metrica='subdiagnostico_NF',
                                   valor=der[g]['FPR'][ach.index(NF)]))
            for g in prot:
                f, di = fairness(der[g], der[ref_g])
                for k, v in f.items():
                    c1.append(dict(base=base_nome, modelo=modelo, atributo=atr,
                                   grupo=(f'{g} / {ref_g}' if k == 'impacto_disparado' else f'{g} − {ref_g}'),
                                   metrica=k, valor=float(v)))
                c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=f'{g} / {ref_g}',
                               metrica='achados_fora_regra_4_5', valor=float(((di < 0.8) | (di > 1.25)).sum())))
                if NF in ach:
                    c1.append(dict(base=base_nome, modelo=modelo, atributo=atr, grupo=f'{g} − {ref_g}',
                                   metrica='dif_subdiagnostico_NF',
                                   valor=der[g]['FPR'][ach.index(NF)] - der[ref_g]['FPR'][ach.index(NF)]))
    return c1


if __name__ == '__main__':
    lim, comp, novas = [], [], []
    for base, arq in MATRIZES.items():
        pub = pd.read_csv(arq)
        pub = pub[pub.treino.str.contains('_seed42_') & pub.atributo.isin(['sex', 'age_group'])].reset_index(drop=True)
        versoes = {}
        for nome, regra in (('equidade', youden_equidade), ('roc_curve', youden_roc)):
            partes = []
            for treino, ch in pub.groupby('treino', sort=False):
                m, thr = matrizes(base, treino, ch, regra)
                partes.append(m)
                for l, t in thr.items():
                    lim.append(dict(base=base, treino=treino, achado=l, versao=nome, limiar=float(t)))
            versoes[nome] = pd.concat(partes, ignore_index=True)
        # 1. a reconstrução com o limiar "equidade" reproduz as matrizes publicadas
        rec = versoes['equidade'][pub.columns]
        assert rec.equals(pub), f'{base}: reconstrução difere das matrizes publicadas'
        print(f'{base}: {len(pub)} linhas das matrizes publicadas reproduzidas exatamente com o limiar "equidade"')
        mud = (versoes['roc_curve'][['VP', 'FP', 'FN', 'VN']] != pub[['VP', 'FP', 'FN', 'VN']]).any(axis=1)
        print(f'{base}: com o limiar roc_curve, {int(mud.sum())} de {len(pub)} células (treino × grupo × achado) mudam')
        novas.append(versoes['roc_curve'].assign(base=base))
        a = pd.DataFrame(cenario1(versoes['equidade'], base)); b = pd.DataFrame(cenario1(versoes['roc_curve'], base))
        k = ['base', 'modelo', 'atributo', 'grupo', 'metrica']
        comp.append(a.merge(b, on=k, suffixes=('_equidade', '_roc_curve')))

    L = pd.DataFrame(lim).pivot_table(index=['base', 'treino', 'achado'], columns='versao', values='limiar').reset_index()
    L['diferenca'] = L.roc_curve - L.equidade
    C = pd.concat(comp, ignore_index=True)
    C['diferenca'] = C.valor_roc_curve - C.valor_equidade
    # 3. analises/fairness/fairness_cenario1.csv tem de ser uma das duas versões: "equidade" (versão anterior) ou
    #    "roc_curve" (depois que analise_fairness.py passou a ler as matrizes harmonizadas)
    F = pd.read_csv(SAIDA / 'fairness_cenario1.csv')
    chk = C.merge(F, on=['base', 'modelo', 'atributo', 'grupo', 'metrica'])
    assert len(chk) == len(F)
    igual = {v: np.allclose(chk[f'valor_{v}'], chk.valor, equal_nan=True) for v in ('equidade', 'roc_curve')}
    assert any(igual.values()), 'fairness_cenario1.csv não bate com nenhuma das duas versões'
    print(f'fairness_cenario1.csv ({len(F)} valores) confere com a versão', [v for v, ok in igual.items() if ok])
    SAIDA.mkdir(parents=True, exist_ok=True)
    L.to_csv(SAIDA / 'youden_harmonizado_limiares.csv', index=False)
    C.to_csv(SAIDA / 'youden_harmonizado_cenario1.csv', index=False)
    # matrizes harmonizadas (contagens por grupo, sem dado por imagem), lidas por analise_fairness.py
    N = pd.concat(novas, ignore_index=True)
    N[['base'] + [c for c in N.columns if c != 'base']].to_csv(SAIDA / 'matrizes_cenario1_roc_curve.csv', index=False)
    print(f'\nlimiares: {int((L.diferenca != 0).sum())} de {len(L)} mudam; maior |diferença| = {L.diferenca.abs().max():.4f}')
    print(f'métricas: maior |diferença| = {C.diferenca.abs().max():.4f}')
    print(C.reindex(C.diferenca.abs().sort_values(ascending=False).index).head(15).round(4).to_string(index=False))
