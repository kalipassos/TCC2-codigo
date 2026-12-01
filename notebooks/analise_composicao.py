"""Composição por sexo e conferência de que as métricas usam os subgrupos de TESTE. Não usa GPU.

Objetivos:
  (2) garantir que as comparações entre subgrupos são feitas no conjunto de TESTE de cada base, não no de treino;
  (4) mostrar como mulheres e homens estão distribuídos na base, e se estão equilibrados no que importa.

Critério de equilíbrio: diferença padronizada (SMD). Para uma proporção, SMD = (p1 − p2) / sqrt((p1(1−p1) + p2(1−p2)) / 2).
|SMD| < 0,1 é o limiar usual de "grupos equilibrados" (Austin, 2009, Statistics in Medicine 28:3083–3107). Também se
reporta o teste z de duas proporções (fundamentação, Eq. ztest), mas ele trata imagens como independentes; o IC da
diferença vem de bootstrap por paciente, que respeita os vários exames do mesmo paciente.

Fontes: train.csv do CheXpert + split salvo (seed 42); matrizes de confusão do Cenário 1 (CheXpert e BRAX); tabelas do
Cenário 3; conjuntos de treino dos Cenários 2 e 2b. BRAX: planilha de metadados + split salvo (seed 42) em dados_brax/
(fora do git, termo de uso do PhysioNet); só tabelas agregadas são gravadas. A prevalência por sexo do BRAX continua
vindo das contagens agregadas do teste do Cenário 1. No BRAX a idade vem em faixas de 5 anos ("85 or more" = 85): a
idade média usa o limite inferior de cada faixa e é aproximada; as faixas deste trabalho coincidem com esses limites.

Uso: python notebooks/analise_composicao.py [--dados "/mnt/d/archive (1)"] [--split ~/tcc2_trabalho/chexpert/split_pacientes_seed42.csv]
Saída: analises/composicao/*.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--dados', default='/mnt/d/archive (1)')
ap.add_argument('--split', default=str(Path.home() / 'tcc2_trabalho' / 'chexpert' / 'split_pacientes_seed42.csv'))
ap.add_argument('--brax', default=str(RAIZ / 'dados_brax'))
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--seed', type=int, default=2026)
ARGS = ap.parse_args()
SAIDA = RAIZ / 'analises' / 'composicao'; SAIDA.mkdir(parents=True, exist_ok=True)
LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other',
          'Fracture', 'Support Devices']
FAIXAS = ['0-19', '20-39', '40-59', '60-79', '80+']


def smd(p1, p2):
    with np.errstate(invalid='ignore', divide='ignore'):
        return (p1 - p2) / np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)


def z_duas_proporcoes(x1, n1, x2, n2):
    p = (x1 + x2) / (n1 + n2)
    z = (x1 / n1 - x2 / n2) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return z, 2 * norm.sf(abs(z))


# ---------------------------------------------------------------------------------------------- CheXpert (por imagem)
m = pd.read_csv(Path(ARGS.dados) / 'train.csv')
m = m[m['Frontal/Lateral'] == 'Frontal'].copy()
m['patient'] = m.Path.str.split('/').str[2]
m['Age'] = m['Age'].where(m['Age'] >= 15)                      # 3 imagens com idade 0 = erro (como nos notebooks)
m[LABELS] = m[LABELS].fillna(0).replace(-1, 1)                  # U-Ones, como no treino
m = m.merge(pd.read_csv(ARGS.split), on='patient', how='left')
m['faixa'] = pd.cut(m.Age, [0, 20, 40, 60, 80, 200], right=False, labels=FAIXAS).astype(object)
m = m[m.Sex.isin(['Female', 'Male'])]
te = m[m.split == 'test']
assert len(te) == 37722 and (te.Sex == 'Female').sum() == 15718, 'split diferente do Cenário 1'

# (4a) sexo por conjunto do split: imagens, pacientes, % mulheres; qui-quadrado entre conjuntos
linhas = []
for sp, d in m.groupby('split'):
    pf_i, pf_p = (d.Sex == 'Female').mean(), d.drop_duplicates('patient').Sex.eq('Female').mean()
    linhas.append(dict(base='CheXpert', conjunto=sp, imagens=len(d), pacientes=d.patient.nunique(),
                       pct_mulheres_imagens=100 * pf_i, pct_mulheres_pacientes=100 * pf_p,
                       idade_media_mulheres=d.Age[d.Sex == 'Female'].mean(), idade_media_homens=d.Age[d.Sex == 'Male'].mean()))
SPL = pd.DataFrame(linhas).set_index('conjunto').loc[['train', 'val', 'test']].reset_index()
tab = pd.crosstab(m.drop_duplicates('patient').split, m.drop_duplicates('patient').Sex)
chi2, p_chi, *_ = chi2_contingency(tab)
SPL['qui2_sexo_entre_conjuntos_p'] = p_chi                          # por paciente (unidade do sorteio do split)
SPL['smd_vs_treino'] = smd(SPL.pct_mulheres_pacientes / 100, SPL.pct_mulheres_pacientes.iloc[0] / 100)
SPL.to_csv(SAIDA / 'sexo_por_conjunto.csv', index=False)

# (4b) prevalência de cada achado por sexo no TESTE (e no treino, para referência): diferença, SMD, z, IC por paciente
rng = np.random.default_rng(ARGS.seed)
prev = []
for sp in ('test', 'train'):
    d = m[m.split == sp]
    pac = pd.factorize(d.patient)[0]; npac = pac.max() + 1
    fem = (d.Sex == 'Female').to_numpy(); Y = d[LABELS].to_numpy(float)
    bt = np.empty((ARGS.bootstrap, len(LABELS)))
    for b in range(ARGS.bootstrap):
        w = rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float)
        bt[b] = (w[fem] @ Y[fem]) / w[fem].sum() - (w[~fem] @ Y[~fem]) / w[~fem].sum()
    for k, l in enumerate(LABELS):
        xf, nf, xm, nm = Y[fem, k].sum(), fem.sum(), Y[~fem, k].sum(), (~fem).sum()
        z, pz = z_duas_proporcoes(xf, nf, xm, nm)
        lo, hi = np.percentile(bt[:, k], [2.5, 97.5])
        prev.append(dict(base='CheXpert', conjunto=sp, achado=l, prev_mulheres=xf / nf, prev_homens=xm / nm,
                         dif=xf / nf - xm / nm, ic_inf=lo, ic_sup=hi, smd=smd(xf / nf, xm / nm), z=z, p_z=pz))
PREV = pd.DataFrame(prev)

# BRAX: só o teste, pelas contagens agregadas do Cenário 1 (n e positivos por sexo e achado)
mb = pd.read_csv(RAIZ / 'notebooks/X_frontal_pw50_esauc_reg/matrizes_confusao_subgrupos.csv')
mb = mb[mb.treino.str.startswith('effb0_seed42') & (mb.atributo == 'sex')].pivot_table(index='achado', columns='grupo', values=['n', 'n_pos'])
for l in mb.index:
    nf, nm = mb.loc[l, ('n', 'Female')], mb.loc[l, ('n', 'Male')]
    xf, xm = mb.loc[l, ('n_pos', 'Female')], mb.loc[l, ('n_pos', 'Male')]
    z, pz = z_duas_proporcoes(xf, nf, xm, nm)
    PREV.loc[len(PREV)] = dict(base='BRAX', conjunto='test', achado=l, prev_mulheres=xf / nf, prev_homens=xm / nm,
                               dif=xf / nf - xm / nm, ic_inf=np.nan, ic_sup=np.nan, smd=smd(xf / nf, xm / nm), z=z, p_z=pz)
PREV['equilibrado_smd_0_1'] = PREV.smd.abs() < 0.1
PREV.to_csv(SAIDA / 'prevalencia_por_sexo.csv', index=False)

# (4c) idade por sexo no teste (as faixas etárias também precisam estar distribuídas de forma parecida)
IDA = (te.groupby(['Sex', 'faixa']).size().unstack('Sex').reindex(FAIXAS))
IDA_pct = IDA / IDA.sum()
IDA_out = pd.DataFrame({'faixa': FAIXAS, 'imagens_mulheres': IDA.Female.values, 'imagens_homens': IDA.Male.values,
                        'pct_mulheres': 100 * IDA_pct.Female.values, 'pct_homens': 100 * IDA_pct.Male.values,
                        'smd': smd(IDA_pct.Female.values, IDA_pct.Male.values)})
IDA_out.insert(0, 'base', 'CheXpert')

# BRAX por imagem (frontais usadas nos treinos = index.csv), mesmas tabelas (4a) e (4c)
B = Path(ARGS.brax)
mb_ = pd.read_csv(B / 'master_spreadsheet_update.csv', index_col=0)
mb_ = mb_[mb_.PngPath.isin(pd.read_csv(B / 'index.csv').key)]
mb_ = mb_.merge(pd.read_csv(B / 'split_pacientes_seed42.csv'), left_on='PatientID', right_on='patient')
mb_['Sex'] = mb_.PatientSex.map({'F': 'Female', 'M': 'Male'})
mb_['Age'] = pd.to_numeric(mb_.PatientAge.astype(str).str.extract(r'(\d+)')[0])
mb_['faixa'] = pd.cut(mb_.Age, [0, 20, 40, 60, 80, 200], right=False, labels=FAIXAS).astype(object)
teb = mb_[mb_.split == 'test']
assert len(teb) == 3892 and (teb.Sex == 'Female').sum() == 1975, 'split do BRAX diferente do Cenário 1'
linhas = []
for sp, d in mb_.groupby('split'):
    linhas.append(dict(base='BRAX', conjunto=sp, imagens=len(d), pacientes=d.patient.nunique(),
                       pct_mulheres_imagens=100 * (d.Sex == 'Female').mean(),
                       pct_mulheres_pacientes=100 * d.drop_duplicates('patient').Sex.eq('Female').mean(),
                       idade_media_mulheres=d.Age[d.Sex == 'Female'].mean(), idade_media_homens=d.Age[d.Sex == 'Male'].mean()))
SPLb = pd.DataFrame(linhas).set_index('conjunto').loc[['train', 'val', 'test']].reset_index()
pb = mb_.drop_duplicates('patient')
SPLb['qui2_sexo_entre_conjuntos_p'] = chi2_contingency(pd.crosstab(pb.split, pb.Sex))[1]
SPLb['smd_vs_treino'] = smd(SPLb.pct_mulheres_pacientes / 100, SPLb.pct_mulheres_pacientes.iloc[0] / 100)
SPL = pd.concat([SPL, SPLb], ignore_index=True)
SPL.to_csv(SAIDA / 'sexo_por_conjunto.csv', index=False)
IB = teb.groupby(['Sex', 'faixa']).size().unstack('Sex').reindex(FAIXAS); IBp = IB / IB.sum()
IDA_out = pd.concat([IDA_out, pd.DataFrame({'base': 'BRAX', 'faixa': FAIXAS, 'imagens_mulheres': IB.Female.values,
                     'imagens_homens': IB.Male.values, 'pct_mulheres': 100 * IBp.Female.values,
                     'pct_homens': 100 * IBp.Male.values, 'smd': smd(IBp.Female.values, IBp.Male.values)})], ignore_index=True)
IDA_out.to_csv(SAIDA / 'idade_por_sexo_teste.csv', index=False)

# (4d) Cenários 2 e 2b: o que muda entre os braços do TREINO (só o grupo manipulado deve mudar)
c2 = pd.read_csv(RAIZ / 'chexpert_larrazabal/conjuntos_treino_rep0.csv')
c2b = pd.read_csv(RAIZ / 'larrazabal_idade/conjuntos_treino_rep0.csv')
amp = []
for nome, c in (('Cenário 2 (sexo)', c2), ('Cenário 2b (idade)', c2b)):
    for l in LABELS:
        amp.append(dict(cenario=nome, achado=l, prev_min=c[l].min(), prev_max=c[l].max(),
                        smd_extremos=smd(c[l].iloc[-1], c[l].iloc[0])))
AMP = pd.DataFrame(amp); AMP.to_csv(SAIDA / 'prevalencia_treino_entre_bracos.csv', index=False)

# ---------------------------------------------------------------------------------------------- (2) só TESTE
conf = []
cont_te = {('sex', g): int((te.Sex == g).sum()) for g in ('Female', 'Male')}
cont_te.update({('age_group', f): int((te.faixa == f).sum()) for f in FAIXAS})
mc = pd.read_csv(RAIZ / 'notebooks/avaliacao/X_frontal_pw50_esauc_reg/matrizes_confusao_subgrupos.csv')
mc = mc[mc.treino.str.contains('_seed42_')]
for (tr, atr, g), d in mc.groupby(['treino', 'atributo', 'grupo']):
    if (atr, g) in cont_te:
        conf.append(dict(cenario='1', base='CheXpert', modelo=tr.split('_')[0], subgrupo=g, n_usado=int(d.n.iloc[0]),
                         n_teste=cont_te[atr, g], n_treino=int(((m.split == 'train') & ((m.Sex if atr == 'sex' else m.faixa) == g)).sum())))
R3 = pd.read_csv(RAIZ / 'entre_bases/resumo_entre_bases.csv')
for _, r in R3[(R3.teste == 'chexpert') & (R3.metrica == 'AUC') & (R3.grupo != 'todos')].iterrows():
    k = ('sex', r.grupo) if r.grupo in ('Female', 'Male') else ('age_group', r.grupo)
    conf.append(dict(cenario='3', base='CheXpert', modelo=f'treinado no {r.treino}', subgrupo=r.grupo,
                     n_usado=int(r.n_imagens), n_teste=cont_te[k], n_treino=np.nan))
# BRAX: o n por subgrupo das métricas do Cenário 1 tem de ser igual ao do teste usado no Cenário 3 (mesmo split)
mbx = pd.read_csv(RAIZ / 'notebooks/X_frontal_pw50_esauc_reg/matrizes_confusao_subgrupos.csv')
mbx = mbx[mbx.treino.str.startswith('effb0_seed42')].groupby(['atributo', 'grupo']).n.first()
nb3 = R3[(R3.teste == 'brax') & (R3.metrica == 'AUC')].drop_duplicates('grupo').set_index('grupo').n_imagens
for (atr, g), n in mbx.items():
    if g in nb3:
        conf.append(dict(cenario='1 e 3', base='BRAX', modelo='effb0', subgrupo=g, n_usado=int(n), n_teste=int(nb3[g]), n_treino=np.nan))
CONF = pd.DataFrame(conf)
CONF['confere'] = CONF.n_usado == CONF.n_teste
CONF.to_csv(SAIDA / 'conferencia_subgrupos_teste.csv', index=False)
assert CONF.confere.all(), CONF[~CONF.confere]

# ---------------------------------------------------------------------------------------------- resumo na tela
pd.set_option('display.width', 200)
print('Sexo por conjunto (frontais):'); print(SPL.round(3).to_string(index=False))
t = PREV[PREV.conjunto == 'test']
for b in ('CheXpert', 'BRAX'):
    tb = t[t.base == b]
    print(f'\n{b}, teste: {tb.equilibrado_smd_0_1.sum()}/{len(tb)} achados com |SMD| < 0,1 entre os sexos; '
          f'maior |SMD| = {tb.smd.abs().max():.3f} ({tb.loc[tb.smd.abs().idxmax(), "achado"]})')
print('\nIdade por sexo no teste:'); print(IDA_out.round(3).to_string(index=False))
print('\nTreino, Cenário 2: maior |SMD| de prevalência entre 0% e 100% de mulheres =',
      round(AMP[AMP.cenario.str.contains('sexo')].smd_extremos.abs().max(), 3))
print('Treino, Cenário 2b: maior |SMD| de prevalência entre 0% e 100% de 80+ =',
      round(AMP[AMP.cenario.str.contains('idade')].smd_extremos.abs().max(), 3))
print(f'\nConferência: {len(CONF)} subgrupos; n usado nas métricas = n do teste em todos: {CONF.confere.all()}')
print('Tabelas em', SAIDA)
