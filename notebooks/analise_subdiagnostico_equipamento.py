"""Subdiagnóstico feminino no BRAX: é explicado pelo equipamento (fabricante) ou pela incidência (AP/PA)? Sem GPU.

Subdiagnóstico (Seyyed-Kalantari et al., 2021) = fração dos pacientes COM algum achado (rótulo "No Finding" = 0) que o
modelo declara "No Finding" (escore >= limiar de Youden da validação). Pergunta: o subdiagnóstico das
mulheres no BRAX pode vir do aparelho? Se a diferença mulheres − homens sumir dentro de cada fabricante (ou de cada
incidência), o fator explica a diferença; se persistir, não explica.

Para cada modelo do Cenário 1 no BRAX (B0, B4, ViT; seed 42) e para o modelo do CheXpert levado ao BRAX (Cenário 3,
se as predições estiverem disponíveis):
  - taxa de subdiagnóstico por sexo, em cada fabricante e em cada incidência;
  - diferença mulheres − homens bruta e padronizada por fabricante / por incidência (padronização direta: média das
    diferenças por estrato, ponderada pela participação do estrato entre as imagens com achado do teste);
  - composição por sexo dentro de cada fabricante e incidência (para ver se o sexo está associado ao equipamento).
IC 95% por bootstrap de pacientes (1.000 reamostragens).

Sementes: os arquivos principais (abaixo) usam só a semente 42, como no texto. Se houver treinos com outras sementes
(B0 e ViT com 43 e 44, de notebooks/treino_brax_sementes.ipynb), sai também subdiagnostico_sementes.csv: as mesmas
medidas por semente e, por arquitetura, a média das sementes, com IC por bootstrap de pacientes pareado (o teste é o
mesmo em todas as sementes, então cada reamostragem usa os mesmos pacientes para todas elas).

Entradas (fora do git; BRAX por imagem não pode ser redistribuído): cenario1/brax/<treino>/{test,val}_predictions.csv
(já trazem Manufacturer e ViewPosition). Saída (só agregados): analises/subdiagnostico/*.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--seed', type=int, default=2026)
ARGS = ap.parse_args()
SAIDA = RAIZ / 'analises' / 'subdiagnostico'; SAIDA.mkdir(parents=True, exist_ok=True)
NF = 'No Finding'
MIN_CELULA = 10      # estrato entra na padronização se tiver >= 10 doentes de cada sexo


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p)
    return th[np.argmax(tpr - fpr)]


def preparar(d):
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    va = pd.read_csv(d / 'val_predictions.csv')
    thr = youden(va[f'y_{NF}'], va[f'p_{NF}'])
    doentes = te[(te[f'y_{NF}'] == 0) & te.Sex.isin(['Female', 'Male'])].reset_index(drop=True)
    doentes['sub'] = (doentes[f'p_{NF}'] >= thr).astype(float)
    doentes['incidencia'] = doentes['ViewPosition'].astype(str).str.upper().str.strip()
    doentes['fabricante'] = 'F' + doentes['Manufacturer'].astype(str)
    return doentes, thr


def estratos_de(doentes):
    estratos = {}
    for fator in ('fabricante', 'incidencia'):
        cats = [c for c, g in doentes.groupby(fator) if (g.Sex == 'Female').sum() >= MIN_CELULA and (g.Sex == 'Male').sum() >= MIN_CELULA]
        estratos[fator] = (cats, np.array([(doentes[fator] == c).mean() for c in cats]))
    return estratos


def medidas(doentes, estratos, w):
    fem = (doentes.Sex == 'Female').to_numpy(); sub = doentes['sub'].to_numpy()
    out = {}
    tx = lambda m: (w * m * sub).sum() / (w * m).sum()
    out['bruta'] = tx(fem) - tx(~fem)
    out['taxa_fem'], out['taxa_masc'] = tx(fem), tx(~fem)
    for fator, (cats, peso) in estratos.items():
        col = doentes[fator].to_numpy()
        difs = []
        for c in cats:
            mc = col == c
            difs.append(tx(fem & mc) - tx(~fem & mc))
            out[f'{fator}:{c}'] = difs[-1]
        out[f'padronizada_{fator}'] = float(np.dot(peso / peso.sum(), difs))
    return out


def resumo(ponto, bt, **chaves):
    res = []
    for k, v in ponto.items():
        x = np.array([b[k] for b in bt]); x = x[np.isfinite(x)]
        lo, hi = np.percentile(x, [2.5, 97.5])
        res.append(dict(**chaves, medida=k, valor=v, ic_inf=lo, ic_sup=hi))
    return res


NOME = {'effb0': 'EfficientNet-B0', 'effb4': 'EfficientNet-B4', 'dinov3': 'DINOv3 ViT-B/16'}
linhas, comp = [], []
for d in sorted((RAIZ / 'cenario1' / 'brax').glob('*_seed42_*')):
    modelo = NOME[d.name.split('_')[0]]
    doentes, thr = preparar(d)
    estratos = estratos_de(doentes)
    for fator in ('fabricante', 'incidencia'):
        for c, g in doentes.groupby(fator):
            comp.append(dict(modelo=modelo, fator=fator, estrato=c, doentes_fem=int((g.Sex == 'Female').sum()),
                             doentes_masc=int((g.Sex == 'Male').sum()), pct_fem=100 * (g.Sex == 'Female').mean(),
                             entra_na_padronizacao=c in estratos[fator][0]))
    pac = pd.factorize(doentes.patient)[0]; npac = pac.max() + 1
    ponto = medidas(doentes, estratos, np.ones(len(doentes)))
    rng = np.random.default_rng(ARGS.seed)
    bt = [medidas(doentes, estratos, rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float)) for _ in range(ARGS.bootstrap)]
    for r in resumo(ponto, bt, modelo=modelo):
        linhas.append(dict(**r, doentes=len(doentes)))
    print(f'{modelo}: limiar {thr:.3f}, {len(doentes)} imagens com achado no teste')

# ---- sementes: por semente e média das sementes de cada arquitetura (bootstrap pareado) ----
sem = []
for arq in ('effb0', 'effb4', 'dinov3'):
    pastas = sorted((RAIZ / 'cenario1' / 'brax').glob(f'{arq}*_seed4[0-9]_uones_frontal_pw50_esauc_reg'))
    if len(pastas) < 2:
        continue
    runs = []
    for d in pastas:
        doentes, thr = preparar(d)
        runs.append((int(d.name.split('_seed')[1][:2]), doentes, estratos_de(doentes), thr))
    ref = runs[0][1]
    for _, dd, _, _ in runs[1:]:          # o teste precisa ser o mesmo, na mesma ordem, para o pareamento
        assert (dd.PngPath.values == ref.PngPath.values).all()
    pac = pd.factorize(ref.patient)[0]; npac = pac.max() + 1
    rng = np.random.default_rng(ARGS.seed)
    W = [rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float) for _ in range(ARGS.bootstrap)]
    pontos = {s: medidas(dd, e, np.ones(len(dd))) for s, dd, e, _ in runs}
    bts = {s: [medidas(dd, e, w) for w in W] for s, dd, e, _ in runs}
    for s, dd, e, thr in runs:
        for r in resumo(pontos[s], bts[s], modelo=NOME[arq], semente=str(s)):
            sem.append(dict(**r, limiar=thr, doentes=len(dd)))
    comuns = set.intersection(*(set(p) for p in pontos.values()))
    media = lambda ds: {k: float(np.mean([x[k] for x in ds])) for k in comuns}
    pm = media(list(pontos.values()))
    bm = [media([bts[s][i] for s in pontos]) for i in range(ARGS.bootstrap)]
    for r in resumo(pm, bm, modelo=NOME[arq], semente='media_' + '_'.join(str(s) for s in pontos)):
        sem.append(dict(**r, limiar=np.nan, doentes=len(ref)))
if sem:
    S = pd.DataFrame(sem); S.to_csv(SAIDA / 'subdiagnostico_sementes.csv', index=False)
    S['txt'] = S.apply(lambda r: f'{r.valor:+.3f} ({r.ic_inf:+.3f} a {r.ic_sup:+.3f})', axis=1)
    m = S.medida.isin(['bruta', 'taxa_fem', 'taxa_masc', 'padronizada_fabricante', 'padronizada_incidencia'])
    print(S[m].pivot_table(index=['modelo', 'semente'], columns='medida', values='txt', aggfunc='first').to_string())

R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'subdiagnostico_sexo_equipamento.csv', index=False)
C = pd.DataFrame(comp); C.to_csv(SAIDA / 'composicao_sexo_equipamento.csv', index=False)
pd.set_option('display.width', 220)
R['txt'] = R.apply(lambda r: f'{r.valor:+.3f} ({r.ic_inf:+.3f} a {r.ic_sup:+.3f})', axis=1)
print(R.pivot_table(index='medida', columns='modelo', values='txt', aggfunc='first').to_string())
print(C[C.modelo == C.modelo.iloc[0]].drop(columns='modelo').round(1).to_string(index=False))
