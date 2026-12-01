"""Auditoria independente do Cenário 2b (idade) a partir das tabelas agregadas e do log do notebook.

As predições por imagem ficaram no Drive; o que chegou ao repositório foi a pasta larrazabal_idade/ (CSVs gerados
pela célula de análise) e o notebook com as saídas. Este script confere, sem usar o código do notebook:

  1. Conjuntos de treino: refaz os 15 conjuntos pela regra descrita (default_rng(2000+rep)) e compara com o número
     de imagens impresso no log de cada treino e com a tabela conjuntos_treino_rep0.csv.
  2. Teste: refaz, do train.csv + split salvo, o nº de positivos por faixa × achado e compara com as 1.050 linhas
     de auc_por_faixa_achado.csv (mesmo conjunto de teste em todos os treinos).
  3. Teste anti-fabricação: um AUC verdadeiro é (pares concordantes + ½ empates) / (P·N), logo AUC·P·N·2 tem de
     ser inteiro. Valores digitados ou gerados à mão quase nunca passam nisso.
  4. Log: rodadas contíguas, marca * coerente com o melhor AUC de validação, regra de early stopping, nenhum treino
     no teto de rodadas, treinos distintos entre si.
  5. Estatística: refaz AUC macro, resumo, diferença 80+ − 40–59, Mann–Whitney, inclinação com teste de permutação
     (exato, enumerando as 6^5 permutações) e as tendências por achado.

Uso: python auditoria/auditar_idade.py [--dados "/mnt/d/archive (1)"] [--split ...] [--pasta larrazabal_idade]
Saídas em auditoria/: RELATORIO_IDADE.md, GABARITO_IDADE.md, gabarito_idade.csv, idade_por_achado.csv
"""
import argparse, hashlib, itertools, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--dados', default='/mnt/d/archive (1)')
ap.add_argument('--split', default=str(Path.home() / 'tcc2_trabalho/chexpert/split_pacientes_seed42.csv'))
ap.add_argument('--pasta', default=str(RAIZ / 'larrazabal_idade'))
ap.add_argument('--notebook', default=str(RAIZ / 'notebooks/cenario2b_idade_chexpert.ipynb'))
ARGS = ap.parse_args()
PASTA, SAIDA = Path(ARGS.pasta), RAIZ / 'auditoria'
LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture',
          'Support Devices']
FAIXAS = ['0-19', '20-39', '40-59', '60-79', '80+']
PROPS, REPS, N_ALVO = (0.0, 0.5, 1.0), range(5), 20_000
MAX_RODADAS, MIN_ROUNDS, PATIENCE = 34 * 2, 11, 8
MENOS = '−'
VERIF, GAB = [], []


def verifica(item, ok, obtido='', esperado='', nota=''):
    sit = {True: 'OK', False: 'FALHA'}.get(ok, ok)
    VERIF.append(dict(item=item, situacao=sit, obtido=str(obtido), esperado=str(esperado), nota=nota))
    print(f'[{sit:>5}] {item} | obtido {obtido} | esperado {esperado}', flush=True)


def fmt(v, d=3, sinal=False):
    s = f'{v:+.{d}f}' if sinal else f'{v:.{d}f}'
    return s.replace('.', ',').replace('-', MENOS)


def gab(grupo, nome, v, d=3, sinal=False, impresso=None, como=''):
    # impresso: valor que o notebook mostrou (4 casas); confere se a diferença é ≤ meia unidade da 4ª casa
    sit = '' if impresso is None else ('confere com o notebook' if abs(v - impresso) <= 5e-5 + 1e-9 else 'DIVERGE do notebook')
    GAB.append(dict(grupo=grupo, estatistica=nome, valor=fmt(v, d, sinal), notebook='' if impresso is None else f'{impresso:.4f}',
                    situacao=sit, como_conferir=como, valor_bruto=v))


def faixa(idade):
    return pd.cut(idade, [-1, 19, 39, 59, 79, 200], labels=FAIXAS).astype(object)


# ---------------------------------------------------------------------------------------------------------------------
# Dados e split
# ---------------------------------------------------------------------------------------------------------------------
m = pd.read_csv(Path(ARGS.dados) / 'train.csv')
m = m[m['Frontal/Lateral'] == 'Frontal'].copy()
m['patient'] = m['Path'].str.split('/').str[2]
m[LABELS] = m[LABELS].fillna(0).replace(-1, 1)
pats = np.array(sorted(m['patient'].unique())); np.random.default_rng(42).shuffle(pats)
n_tr, n_va = int(0.7 * len(pats)), int(0.1 * len(pats))
split = pd.Series(['train'] * n_tr + ['val'] * n_va + ['test'] * (len(pats) - n_tr - n_va), index=pats)
salvo = pd.read_csv(ARGS.split, dtype={'patient': str}).set_index('patient')['split']
verifica('split refeito (seed 42) = split salvo', salvo.sort_index().equals(split.sort_index()), f'{len(salvo)} pacientes', 'idênticos')
m['split'] = m['patient'].map(split)

# ---------------------------------------------------------------------------------------------------------------------
# 1. Conjuntos de treino
# ---------------------------------------------------------------------------------------------------------------------
t = m[(m.split == 'train') & m.Sex.isin(['Female', 'Male']) & m.Age.notna()].copy()
t['faixa'] = faixa(t['Age']); e = t[t.faixa.isin(['40-59', '80+'])]
duas = e.groupby('patient')['faixa'].nunique(); e = e[~e.patient.isin(set(duas.index[duas > 1]))]
ipp = e.groupby('patient').size(); info = e.groupby('patient')[['faixa', 'Sex']].first()


def ate_alvo(fila, alvo):
    if alvo <= 0:
        return []
    return list(fila[:int(np.searchsorted(ipp.loc[fila].to_numpy().cumsum(), alvo)) + 1])


def treino(prop, rep):
    rng = np.random.default_rng(2000 + rep); pac = set()
    for fx, alvo in (('80+', prop * N_ALVO), ('40-59', (1 - prop) * N_ALVO)):
        for sexo in ('Female', 'Male'):
            fila = rng.permutation(info.index[(info.faixa == fx) & (info.Sex == sexo)].to_numpy())
            pac |= set(ate_alvo(fila, round(alvo / 2)))
    return e[e.patient.isin(pac)]


def nome(prop, rep):
    return f'effb0_idoso{int(round(prop * 100)):03d}_rep{rep}'


TREINOS = {(p, r): treino(p, r) for r in REPS for p in PROPS}
teste_pac = set(split.index[split == 'test']); val_pac = set(split.index[split == 'val'])
vaz = sum(len(set(d.patient) & (teste_pac | val_pac)) for d in TREINOS.values())
verifica('pacientes de validação/teste em algum conjunto de treino', vaz == 0, vaz, 0)
for r in REPS:
    a, b, c = (set(TREINOS[(p, r)].patient) for p in PROPS)
    jov, ido = set(info.index[info.faixa == '40-59']), set(info.index[info.faixa == '80+'])
    ok = (b & jov) <= a and (b & ido) <= c
    verifica(f'rep {r}: conjuntos aninhados (40–59 do 50% ⊂ 0%; 80+ do 50% ⊂ 100%)', ok, 'sim' if ok else 'não', 'sim')

conj = pd.read_csv(PASTA / 'conjuntos_treino_rep0.csv')
for _, lin in conj.iterrows():
    d = TREINOS[(lin.prop_80mais_alvo, 0)]
    ref = {'imagens': len(d), 'pacientes': d.patient.nunique(), 'pct_80mais_real': round(100 * (d.faixa == '80+').mean(), 1),
           'pct_feminino_real': round(100 * (d.Sex == 'Female').mean(), 1), 'pct_AP': round(100 * (d['AP/PA'] == 'AP').mean(), 1),
           'idade_media': round(d.Age.mean(), 1), **{l: round(d[l].mean(), 3) for l in LABELS}}
    dif = [k for k, v in ref.items() if abs(lin[k] - v) > 1e-9]
    verifica(f'conjuntos_treino_rep0.csv, {int(lin.prop_80mais_alvo * 100)}% de 80+: 21 colunas refeitas', not dif,
             'todas iguais' if not dif else f'diferem: {dif}', 'todas iguais')

# ---------------------------------------------------------------------------------------------------------------------
# 4. Log dos treinos (saída da célula de treino do notebook)
# ---------------------------------------------------------------------------------------------------------------------
nb = json.load(open(ARGS.notebook))
cel = next(c for c in nb['cells'] if c['cell_type'] == 'code' and 'train_run(ARCH' in ''.join(c['source']))
log = re.sub(r'[^\n]*\r', '', ''.join(''.join(o.get('text', '')) for o in cel.get('outputs', [])))
blocos = re.split(r'^===== (\S+) =====$', log, flags=re.M)[1:]
RUNS = {blocos[i]: blocos[i + 1] for i in range(0, len(blocos), 2)}
verifica('treinos no log', len(RUNS) == 15 and set(RUNS) == {nome(p, r) for p in PROPS for r in REPS}, len(RUNS), 15)
AUC_TESTE = {}
problemas = []
for n, txt in RUNS.items():
    p = int(n[11:14]) / 100; r = int(n[-1])
    img = int(re.search(r'\| (\d+) imagens de treino', txt).group(1))
    if img != len(TREINOS[(p, r)]):
        problemas.append(f'{n}: {img} imagens no log, {len(TREINOS[(p, r)])} refeitas')
    rod = [(int(a), float(b), s == '*') for a, b, s in re.findall(r'rodada\s+(\d+) \(época [\d.]+\) \|.*?AUC val \(monitor\) ([\d.]+) \|.*?min ?(\*?)', txt)]
    idx = [a for a, _, _ in rod]
    if idx != list(range(len(idx))):
        problemas.append(f'{n}: rodadas não contíguas')
    melhor, ult_melhor = -1, None
    for a, v, s in rod:
        if s and v < melhor - 1e-9:
            problemas.append(f'{n}: rodada {a} marcada * com AUC val menor que o melhor anterior')
        if not s and v > melhor + 1e-9:
            problemas.append(f'{n}: rodada {a} sem * mas acima do melhor anterior')
        if s:
            melhor, ult_melhor = max(melhor, v), a
    fim = idx[-1]
    if 'Early stopping' not in txt or fim - ult_melhor != PATIENCE or fim + 1 < MIN_ROUNDS or fim + 1 >= MAX_RODADAS:
        problemas.append(f'{n}: early stopping fora da regra (última {fim}, melhor {ult_melhor})')
    AUC_TESTE[n] = float(re.search(r'AUC macro \(14\) ([\d.]+)', txt).group(1))
verifica('log: nº de imagens de treino = conjunto refeito (15 treinos)', not any('imagens' in x for x in problemas),
         'iguais' if not any('imagens' in x for x in problemas) else [x for x in problemas if 'imagens' in x], 'iguais')
verifica('log: rodadas contíguas, marca * coerente, early stopping = 8 rodadas sem melhora, nenhum no teto',
         not [x for x in problemas if 'imagens' not in x], [x for x in problemas if 'imagens' not in x] or 'sem problemas', 'sem problemas')

# ---------------------------------------------------------------------------------------------------------------------
# 2 e 3. Tabela de AUC por faixa × achado
# ---------------------------------------------------------------------------------------------------------------------
A = pd.read_csv(PASTA / 'auc_por_faixa_achado.csv')
te = m[m.split == 'test'].copy(); te['faixa'] = faixa(te['Age'].where(te['Age'] >= 15)); te = te.dropna(subset=['faixa'])
NPOS = te.groupby('faixa')[LABELS].sum().astype(int).stack().rename('n_pos_ref'); NTOT = te.groupby('faixa').size()
verifica('auc_por_faixa_achado.csv: 15 treinos × 5 faixas × 14 achados', len(A) == 1050 and A.groupby(['prop', 'rep']).ngroups == 15,
         f'{len(A)} linhas, {A.groupby(["prop", "rep"]).ngroups} treinos', '1050 linhas, 15 treinos')
J = A.join(NPOS, on=['faixa_teste', 'achado'])
verifica('nº de positivos por faixa × achado = teste refeito do train.csv (todas as linhas)', (J.n_pos == J.n_pos_ref).all(),
         f'{int((J.n_pos == J.n_pos_ref).sum())}/{len(J)} iguais', 'todas iguais')
J['n_neg'] = J.faixa_teste.map(NTOT) - J.n_pos
J['k'] = J.auc * J.n_pos * J.n_neg * 2
J['resto'] = (J.k - J.k.round()).abs()
verifica('AUC·P·N·2 inteiro em todas as linhas (AUC vem de pares reais de imagens)', (J.resto < 1e-4).all(),
         f'maior desvio {J.resto.max():.2e}', '< 1e-4',
         'um número fabricado com 16 casas decimais teria desvio uniforme em [0, 0,5]')
verifica('AUC entre 0 e 1', A.auc.between(0, 1).all(), f'{A.auc.min():.3f} a {A.auc.max():.3f}', '[0, 1]')
V = A.pivot_table(index=['faixa_teste', 'achado'], columns=['prop', 'rep'], values='auc')
cor = V.corr().to_numpy()[np.triu_indices(15, 1)]
verifica('treinos distintos (nenhum par de vetores de AUC idêntico)', (cor < 0.99999).all(), f'correlação máx. {cor.max():.4f}', '< 0,99999')

# ---------------------------------------------------------------------------------------------------------------------
# 5. Estatística refeita
# ---------------------------------------------------------------------------------------------------------------------
M = A.groupby(['prop', 'rep', 'faixa_teste'])['auc'].mean().rename('macro').reset_index()
R = M.groupby(['prop', 'faixa_teste'])['macro'].agg(['mean', 'std'])
cru = pd.read_csv(PASTA / 'resumo_auc_macro_por_faixa.csv', header=None)
res = cru.iloc[3:].set_index(0).astype(float); res.index = res.index.astype(float)
res.columns = pd.MultiIndex.from_arrays([cru.iloc[0, 1:], cru.iloc[1, 1:]])
dif_res = max(abs(float(res[(est, fx)].loc[p]) - round(R.loc[(p, fx), est], 4)) for p in PROPS for fx in FAIXAS for est in ('mean', 'std'))
verifica('resumo_auc_macro_por_faixa.csv = média/DP refeitos', dif_res < 1e-9, f'maior diferença {dif_res:.1e}', '0')
for p in PROPS:
    for fx in FAIXAS:
        gab('AUC macro no teste por faixa (média de 5 repetições)', f'{int(p * 100)}% 80+ no treino → teste {fx}',
            R.loc[(p, fx), 'mean'], d=4, impresso=float(res[('mean', fx)].loc[p]),
            como=f"auc_por_faixa_achado.csv: média de auc por (prop, rep) na faixa {fx}, depois média das 5 reps")

G = M[M.faixa_teste.isin(['40-59', '80+'])].pivot_table(index=['prop', 'rep'], columns='faixa_teste', values='macro')
G = (G['80+'] - G['40-59']).rename('gap')
dg = pd.read_csv(PASTA / 'diferenca_idosa_jovem.csv').set_index(['prop', 'rep'])['idosa_menos_jovem']
verifica('diferenca_idosa_jovem.csv = 80+ − 40–59 refeito (15 treinos)', (dg - G).abs().max() < 1e-12, f'{(dg - G).abs().max():.1e}', '0')
impresso_gap = {0.0: -0.0503, 0.5: -0.0327, 1.0: -0.0170}
for p in PROPS:
    gab('Diferença 80+ − 40–59 (AUC macro)', f'{int(p * 100)}% 80+ no treino', G.loc[p].mean(), d=4, sinal=True,
        impresso=impresso_gap[p], como='média das 5 reps de (macro 80+ − macro 40–59)')

mw = pd.read_csv(PASTA / 'mann_whitney_vs_50.csv')
pior = 0
for _, l in mw.iterrows():
    x = M[(M.faixa_teste == l.faixa_teste) & (M.prop == l.prop)].macro; ref = M[(M.faixa_teste == l.faixa_teste) & (M.prop == 0.5)].macro
    pv = mannwhitneyu(x, ref, alternative='two-sided').pvalue
    pior = max(pior, abs(pv - l.p_mann_whitney), abs(x.mean() - ref.mean() - l.dif_vs_50))
    gab('Contraste contra o braço de 50% (Mann–Whitney, 5 vs 5)', f'{int(l.prop * 100)}% − 50%, teste {l.faixa_teste}',
        x.mean() - ref.mean(), d=4, sinal=True, impresso=round(l.dif_vs_50, 4),
        como=f'p bicaudal = {pv:.4f} (o menor possível com 5 vs 5 é 0,0079)')
verifica('mann_whitney_vs_50.csv = diferenças e p refeitos', pior < 1e-12, f'{pior:.1e}', '0')

Z = G.unstack('prop')[list(PROPS)].to_numpy(); xc = np.array(PROPS) - np.mean(PROPS)
incl = lambda z: float(z.mean(axis=0) @ xc / (xc @ xc))
obs = incl(Z)
perms = list(itertools.permutations(range(3)))
cont = sum(abs(incl(np.array([Z[i, list(pp)] for i, pp in enumerate(comb)]))) >= abs(obs) - 1e-12
           for comb in itertools.product(perms, repeat=len(Z)))
p_exato = cont / len(perms) ** len(Z)
gab('Tendência', 'Inclinação de (80+ − 40–59) por 100 p.p. de 80+ no treino', obs, d=4, sinal=True, impresso=0.0333,
    como='regressão da diferença média sobre 0 / 0,5 / 1')
gab('Tendência', 'p exato da inclinação (6^5 = 7.776 permutações dentro de cada rep)', p_exato, d=4,
    como=f'{cont} de 7.776 permutações tão extremas; o notebook mostrou 0,0005 por Monte Carlo (piso 1/20.001)')
ordem = sum(bool((np.diff(z) > 0).all()) for z in Z)
gab('Tendência', 'Repetições em que a diferença diminui de 0% → 50% → 100%', ordem, d=0, como='5 de 5 = monotônico em todas')
for fx, nomefx in (('80+', 'idosos'), ('40-59', 'meia-idade')):
    for p0, p1 in ((0.0, 0.5), (0.5, 1.0), (0.0, 1.0)):
        gab(f'Ganho/perda do grupo ({nomefx}, teste {fx})', f'{int(p1 * 100)}% − {int(p0 * 100)}%',
            R.loc[(p1, fx), 'mean'] - R.loc[(p0, fx), 'mean'], d=4, sinal=True)

# Por achado: inclinação da diferença 80+ − 40–59
P = A[A.faixa_teste.isin(['40-59', '80+'])].pivot_table(index=['achado', 'prop', 'rep'], columns='faixa_teste', values='auc')
P = (P['80+'] - P['40-59']).rename('gap').reset_index()
por = []
for ach, g in P.groupby('achado'):
    zz = g.pivot(index='rep', columns='prop', values='gap')[list(PROPS)].to_numpy()
    npos = NPOS.loc[('80+', ach)]
    por.append(dict(achado=ach, gap_0=zz[:, 0].mean(), gap_50=zz[:, 1].mean(), gap_100=zz[:, 2].mean(), inclinacao=incl(zz),
                    n_pos_teste_80mais=int(npos), n_pos_teste_40_59=int(NPOS.loc[('40-59', ach)])))
por = pd.DataFrame(por).sort_values('inclinacao', ascending=False); por.to_csv(SAIDA / 'idade_por_achado.csv', index=False)
gab('Por achado', 'Achados em que a diferença 80+ − 40–59 melhora com mais 80+ no treino', int((por.inclinacao > 0).sum()), d=0,
    como='idade_por_achado.csv, coluna inclinacao > 0 (de 14)')
for _, l in por.head(3).iterrows():
    gab('Por achado', f'Maior inclinação: {l.achado}', l.inclinacao, d=3, sinal=True, como=f'{l.n_pos_teste_80mais} positivos 80+ no teste')
for _, l in por.tail(2).iterrows():
    gab('Por achado', f'Menor inclinação: {l.achado}', l.inclinacao, d=3, sinal=True, como=f'{l.n_pos_teste_80mais} positivos 80+ no teste')

# Coerência com o AUC global impresso no log: a média por faixa não é o global, mas a ordem dos braços tem de bater
glob = pd.Series({(int(n[11:14]) / 100, int(n[-1])): v for n, v in AUC_TESTE.items()})
for p in PROPS:
    gab('AUC macro no teste inteiro (log do treino)', f'{int(p * 100)}% 80+ no treino', glob.loc[p].mean(), d=4,
        como='média das 5 linhas "AUC macro (14)" do log')
gab('Dados do teste', 'Imagens de teste com idade 40–59', int(NTOT['40-59']), d=0)
gab('Dados do teste', 'Imagens de teste com idade 80+', int(NTOT['80+']), d=0)

# ---------------------------------------------------------------------------------------------------------------------
# Saídas
# ---------------------------------------------------------------------------------------------------------------------
gdf = pd.DataFrame(GAB); gdf.drop(columns='valor_bruto').to_csv(SAIDA / 'gabarito_idade.csv', index=False)
vdf = pd.DataFrame(VERIF)
hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(PASTA.glob('*.csv'))}
with open(SAIDA / 'RELATORIO_IDADE.md', 'w') as f:
    f.write('# Auditoria do Cenário 2b (idade)\n\n')
    f.write(f"{(vdf.situacao == 'OK').sum()} OK, {(vdf.situacao == 'FALHA').sum()} FALHA. Feita sobre os CSVs agregados "
            'e o log do notebook (as predições por imagem estão no Drive).\n\n| Situação | Verificação | Obtido | Esperado |\n|---|---|---|---|\n')
    for _, v in vdf.iterrows():
        f.write(f'| {v.situacao} | {v["item"]} | {v.obtido} | {v.esperado} |\n')
    f.write('\n## SHA-256 (16 primeiros dígitos) dos CSVs auditados\n\n' + '\n'.join(f'- `{k}` {h}' for k, h in hashes.items()) + '\n')
with open(SAIDA / 'GABARITO_IDADE.md', 'w') as f:
    f.write('# Gabarito — Cenário 2b (idade)\n\nValores refeitos a partir de `larrazabal_idade/auc_por_faixa_achado.csv` '
            '(cuja integridade foi conferida contra o train.csv; ver RELATORIO_IDADE.md). "notebook" é o valor que a célula de '
            'análise imprimiu.\n')
    for grp, g in gdf.groupby('grupo', sort=False):
        f.write(f'\n## {grp}\n\n| Estatística | Valor | Notebook | Situação | Como conferir |\n|---|---|---|---|---|\n')
        for _, l in g.iterrows():
            f.write(f'| {l.estatistica} | {l.valor} | {l.notebook} | {l.situacao} | {l.como_conferir} |\n')
    f.write('\n## Por achado (diferença 80+ − 40–59 por braço)\n\n| Achado | 0% | 50% | 100% | Inclinação | Positivos 80+ no teste |\n|---|---|---|---|---|---|\n')
    for _, l in por.iterrows():
        f.write(f'| {l.achado} | {fmt(l.gap_0, 3, True)} | {fmt(l.gap_50, 3, True)} | {fmt(l.gap_100, 3, True)} | {fmt(l.inclinacao, 3, True)} | {l.n_pos_teste_80mais} |\n')
    f.write('\n## Conferir à mão\n\n```python\nimport pandas as pd\nA = pd.read_csv("larrazabal_idade/auc_por_faixa_achado.csv")\n'
            'M = A.groupby(["prop", "rep", "faixa_teste"]).auc.mean().unstack()\n'
            'print(M.groupby("prop").mean().round(4))                     # AUC macro por faixa e braço\n'
            'print((M["80+"] - M["40-59"]).groupby("prop").mean().round(4))  # diferença 80+ − 40–59\n```\n')
print(f"\n{(vdf.situacao == 'OK').sum()} OK, {(vdf.situacao == 'FALHA').sum()} FALHA | "
      f"{(gdf.situacao == 'confere com o notebook').sum()} conferem, {(gdf.situacao == 'DIVERGE do notebook').sum()} divergem")
