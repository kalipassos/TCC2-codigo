"""Critério de saída da reprodução do treino (seção 6.5 do plano): E2, semente 42, nas duas bases.

- |AUC macro de teste - referência| <= 0,01 (achados com >= 30 positivos no teste);
- disparidade principal dentro do IC 95% publicado da referência:
  BRAX = subdiagnóstico F - M (analises/subdiagnostico/subdiagnostico_sementes.csv, B0 semente 42, 'bruta');
  CheXpert = AUC 80+ - 40-59 no conjunto comum de achados (analises/hipoteses_vies/hipoteses_vies.csv, H4 'bruta');
- melhor época na mesma ordem de grandeza (razão entre 1/10 e 10).
As medidas são recalculadas com a mesma lógica dos scripts de análise; o script confere antes que reproduz o valor
publicado a partir das predições de referência (tolerância 1e-9). Saída: analises/ablacao/reproducao_fase0.csv.
Código de saída 0 só se tudo passar.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum  # noqa: E402

NF = 'No Finding'
L = comum.LABELS
REF = {b: comum.RAIZ / 'cenario1' / b / 'effb0_seed42_uones_frontal_pw50_esauc_reg' for b in ('chexpert', 'brax')}
NOVO = {b: comum.TRABALHO / 'ablacao' / b / 'effb0_seed42_E2_uones_pw50_aug0_rwnenhum' for b in ('chexpert', 'brax')}


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p)
    return th[np.argmax(tpr - fpr)]


def subdiag_fm(d):
    # notebooks/analise_subdiagnostico_equipamento.py (preparar + medidas 'bruta')
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str}); va = pd.read_csv(d / 'val_predictions.csv')
    thr = youden(va[f'y_{NF}'], va[f'p_{NF}'])
    dz = te[(te[f'y_{NF}'] == 0) & te.Sex.isin(['Female', 'Male'])]
    sub = (dz[f'p_{NF}'] >= thr).to_numpy(); fem = (dz.Sex == 'Female').to_numpy()
    return sub[fem].mean() - sub[~fem].mean()


def auc_80_4059(d):
    # notebooks/analise_hipoteses_vies.py, H4 'bruta': achados com >= 30 positivos e >= 10 em cada faixa etária
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    Y = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; P = te[[f'p_{l}' for l in L]].to_numpy()
    faixa = comum.faixa_de(te['Age'])
    G = {f: faixa == f for f in comum.AGE_LABELS}
    elig = [k for k in range(1, len(L)) if Y[:, k].sum() >= 30]
    ks = [k for k in elig if all(Y[G[f], k].sum() >= 10 for f in comum.AGE_LABELS)]
    return float(np.mean([roc_auc_score(Y[G['80+'], k], P[G['80+'], k]) - roc_auc_score(Y[G['40-59'], k],
                                                                                        P[G['40-59'], k]) for k in ks]))


def auc_macro(d):
    te = pd.read_csv(d / 'test_predictions.csv')
    Y = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; P = te[[f'p_{l}' for l in L]].to_numpy()
    return float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(len(L)) if Y[:, k].sum() >= 30]))


def melhor_epoca(d):
    h = pd.read_csv(d / 'history.csv')
    if 'epoca' in h:
        return float(h.loc[h.val_auc_monitor.idxmax(), 'epoca'])
    return float(h.loc[h.val_auc_monitor.idxmax(), 'epoch'] + 1)   # BRAX: épocas a partir de 0


def main():
    sd = pd.read_csv(comum.RAIZ / 'analises/subdiagnostico/subdiagnostico_sementes.csv', dtype={'semente': str})
    sd = sd[(sd.modelo == 'EfficientNet-B0') & (sd.semente == '42') & (sd.medida == 'bruta')].iloc[0]
    hv = pd.read_csv(comum.RAIZ / 'analises/hipoteses_vies/hipoteses_vies.csv', dtype={'semente': str})
    hv = hv[(hv.base == 'chexpert') & (hv.modelo == 'effb0') & (hv.semente == '42') & (hv.hipotese == 'H4')
            & (hv.medida == 'dif_AUC') & (hv.grupo == '80+ − 40-59') & (hv.detalhe == 'bruta')].iloc[0]
    disp = {'brax': ('subdiag_F-M', subdiag_fm, sd), 'chexpert': ('AUC_80+-40-59', auc_80_4059, hv)}
    linhas, tudo_ok = [], True
    for base in ('brax', 'chexpert'):
        nome, fn, pub = disp[base]
        ref_val = fn(REF[base])
        assert abs(ref_val - pub.valor) < 1e-9, f'{base}: {ref_val} não reproduz o valor publicado {pub.valor}'
        if not (NOVO[base] / 'test_predictions.csv').exists():
            print(f'{base}: treino novo ainda não existe ({NOVO[base]})'); tudo_ok = False; continue
        novo_val = fn(NOVO[base])
        a_ref, a_novo = auc_macro(REF[base]), auc_macro(NOVO[base])
        e_ref, e_novo = melhor_epoca(REF[base]), melhor_epoca(NOVO[base])
        crit = dict(auc=abs(a_novo - a_ref) <= 0.01, disparidade=pub.ic_inf <= novo_val <= pub.ic_sup,
                    epoca=0.1 <= e_novo / e_ref <= 10)
        tudo_ok &= all(crit.values())
        linhas.append(dict(base=base, auc_macro_ref=a_ref, auc_macro_novo=a_novo, dif_auc=a_novo - a_ref,
                           criterio_auc=crit['auc'], disparidade=nome, disp_ref=ref_val, disp_ref_ic_inf=pub.ic_inf,
                           disp_ref_ic_sup=pub.ic_sup, disp_novo=novo_val, criterio_disparidade=crit['disparidade'],
                           melhor_epoca_ref=e_ref, melhor_epoca_novo=e_novo, criterio_epoca=crit['epoca'],
                           passou=all(crit.values())))
        print(f"{base}: AUC {a_ref:.4f} -> {a_novo:.4f} ({'ok' if crit['auc'] else 'FALHA'}) | {nome} {ref_val:+.4f} "
              f"[{pub.ic_inf:+.4f}; {pub.ic_sup:+.4f}] -> {novo_val:+.4f} ({'ok' if crit['disparidade'] else 'FALHA'})"
              f" | melhor época {e_ref:g} -> {e_novo:g} ({'ok' if crit['epoca'] else 'FALHA'})", flush=True)
    saida = comum.RAIZ / 'analises' / 'ablacao'; saida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_csv(saida / 'reproducao_fase0.csv', index=False)
    print('FASE 0: PASSOU' if tudo_ok else 'FASE 0: NÃO PASSOU')
    sys.exit(0 if tudo_ok else 1)


if __name__ == '__main__':
    main()
