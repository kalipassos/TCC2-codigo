"""Matrizes de confusão do rótulo "sem achados" por grupo (Cenário 1, EfficientNet-B0, semente 42). Sem GPU.

Lê as predições salvas (cenario1/<base>/<treino>/test_predictions.csv) e usa o limiar único de Youden da validação já
registrado em analises/hipoteses_vies/hipoteses_vies.csv (H1, limiar, todos, unico). Grava só contagens agregadas por
grupo (termos do PhysioNet): analises/matrizes_confusao/matrizes_sem_achados.csv.

Linhas: real (com achado = algum achado; sem achado = "No Finding"); colunas: previsto (com achado / "sem achados").
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
TREINO = 'effb0_seed42_uones_frontal_pw50_esauc_reg'
H = pd.read_csv(RAIZ / 'analises/hipoteses_vies/hipoteses_vies.csv')


def faixa(df):
    return pd.cut(df['Age'], [0, 20, 40, 60, 80, 200], right=False,
                  labels=['0-19', '20-39', '40-59', '60-79', '80+']).astype(str)


linhas = []
for base, atributo, grupos in (('brax', 'sexo', ['Female', 'Male']), ('chexpert', 'faixa', ['20-39', '40-59', '80+'])):
    te = pd.read_csv(RAIZ / 'cenario1' / base / TREINO / 'test_predictions.csv')
    t = H[(H.base == base) & (H.modelo == 'effb0') & (H.semente == 42) & (H.hipotese == 'H1') & (H.medida == 'limiar')
          & (H.grupo == 'todos') & (H.detalhe == 'unico')].valor.iloc[0]
    g = te['Sex'] if atributo == 'sexo' else faixa(te)
    sem_real = te['y_No Finding'].to_numpy() > 0.5
    sem_prev = te['p_No Finding'].to_numpy() >= t
    for gr in grupos:
        m = (g == gr).to_numpy()
        for real, nr in ((False, 'com achado'), (True, 'sem achado')):
            for prev, npv in ((False, 'com achado'), (True, 'sem achados')):
                linhas.append((base, atributo, gr, nr, npv, int((m & (sem_real == real) & (sem_prev == prev)).sum()), t))
out = pd.DataFrame(linhas, columns=['base', 'atributo', 'grupo', 'real', 'previsto', 'n', 'limiar'])
SAIDA = RAIZ / 'analises/matrizes_confusao'; SAIDA.mkdir(parents=True, exist_ok=True)
out.to_csv(SAIDA / 'matrizes_sem_achados.csv', index=False)
print(out.pivot_table(index=['base', 'grupo', 'real'], columns='previsto', values='n'))
