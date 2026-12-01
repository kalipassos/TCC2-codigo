"""Consolidação dos resultados da escada para o texto. Não usa GPU.

1. Classificação em quatro níveis dos contrastes primários (escada e Bloco D). A classificação original do relatório
   usa só o IC sem correção. Aqui ela cruza duas perguntas:
     - o efeito é detectável?  p de Holm < 0,05 (família da escada ou do Bloco D);
     - ele é pequeno?          IC 95% inteiro dentro da margem de equivalência (±0,01 no AUC; ±0,02 nas taxas).
   Daí os quatro níveis:
     relevante                 detectável e o IC passa da margem (o efeito pode ser maior que a margem)
     detectável mas pequeno    detectável e o IC inteiro dentro da margem
     equivalente               não detectável e o IC inteiro dentro da margem
     inconclusivo              não detectável e o IC passa da margem
   Para os detectáveis, a direção diz se o degrau tratado fica mais longe de zero (amplifica) ou mais perto (atenua).
2. Inclinações dos Cenários 2 (sexo, P5) e 2b (idade, D1). A margem de AUC (±0,01) não serve para inclinações (a
   unidade é AUC por 100 p.p.). Aqui a diferença E0 − E2 é comparada com a própria inclinação: o maior valor absoluto
   do IC da diferença, em % da inclinação do E2, é a maior mudança que os dados ainda permitem.
3. Viés por sexo no BRAX em todas as execuções: subdiagnóstico F − M (P1) e TPR macro F − M (P2), com IC por bootstrap
   de pacientes, em cada treino da escada, do Bloco D e do Cenário 1 (B0, B4 e ViT; as predições por imagem do
   Cenário 1 estão em cenario1/brax/, fora do git). Mesma definição e mesmo bootstrap de notebooks/analise_escada.py.
   Gera a contagem de sinais e as médias das sementes por configuração.

Saídas (analises/ablacao/):
  contrastes_4niveis.csv, inclinacoes_relativas.csv, brax_sexo_todas_execucoes.csv, brax_sexo_medias_sementes.csv
Uso: python notebooks/analise_consolidacao_escada.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / 'experimentos'))
import comum  # noqa: E402  (youden por roc_curve, pesos_bootstrap, ic95)

ABL = RAIZ / 'analises' / 'ablacao'
ALFA = 0.05
B, SEED = 1000, 2026      # como em analise_escada.py (B_TREINO = 1000; --seed 2026)


# ------------------------------------------------------------------------------------------------ 1. quatro níveis
def nivel(r):
    sig = r.p_holm < ALFA
    dentro = (-r.margem <= r.ic_inf) and (r.ic_sup <= r.margem)
    if sig:
        return 'detectável mas pequeno' if dentro else 'relevante'
    return 'equivalente' if dentro else 'inconclusivo'


def direcao(r):
    if r.p_holm >= ALFA:
        return ''
    return 'amplifica' if abs(r.media_a) > abs(r.media_b) else 'atenua'


def quatro_niveis():
    partes = []
    for familia, arq in (('escada', 'escada_contrastes.csv'), ('bloco_d', 'bloco_d_contrastes.csv')):
        C = pd.read_csv(ABL / arq)
        C['familia'] = familia
        partes.append(C)
    C = pd.concat(partes, ignore_index=True)
    C['nivel'] = C.apply(nivel, axis=1)
    C['direcao'] = C.apply(direcao, axis=1)
    C = C.rename(columns={'classificacao': 'classificacao_relatorio'})
    cols = ['familia', 'desfecho', 'base', 'descricao', 'contraste', 'media_a', 'media_b', 'estimativa', 'ic_inf',
            'ic_sup', 'margem', 'p_boot', 'p_holm', 'nivel', 'direcao', 'classificacao_relatorio']
    return C[cols]


# ------------------------------------------------------------------------------------------------ 2. inclinações
def inclinacoes():
    out = []
    for cod, arq, desc in (('P5', 'cenario2_e0.csv', 'Cenário 2 (sexo): AUC F − M por 100 p.p. de mulheres'),
                           ('D1', 'cenario2b_e0.csv', 'Cenário 2b (idade): AUC 80+ − 40-59 por 100 p.p. de 80+')):
        T = pd.read_csv(ABL / arq)
        inc = T[T.medida == 'inclinacao_por_100pp'].set_index('degrau')
        d = T[T.medida == 'dif_inclinacao'].iloc[0]
        ref = inc.loc['E2', 'valor']
        out.append(dict(desfecho=cod, descricao=desc,
                        inclinacao_E0=inc.loc['E0', 'valor'], ic_inf_E0=inc.loc['E0', 'ic_inf'],
                        ic_sup_E0=inc.loc['E0', 'ic_sup'], p_perm_E0=inc.loc['E0', 'p_perm'],
                        inclinacao_E2=ref, ic_inf_E2=inc.loc['E2', 'ic_inf'], ic_sup_E2=inc.loc['E2', 'ic_sup'],
                        p_perm_E2=inc.loc['E2', 'p_perm'],
                        dif_E0_E2=d.valor, ic_inf_dif=d.ic_inf, ic_sup_dif=d.ic_sup, p_boot_dif=d.p_boot,
                        dif_pct_da_inclinacao=100 * d.valor / ref,
                        max_mudanca_pct=100 * max(abs(d.ic_inf), abs(d.ic_sup)) / abs(ref)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ 3. sexo no BRAX
def p1_p2(d):
    """P1 e P2 de um treino do BRAX, como em analise_escada.desfechos_treino (valor e IC 95%)."""
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    va = pd.read_csv(d / 'val_predictions.csv', dtype={'patient': str})
    L = [c[2:] for c in te.columns if c.startswith('y_')]
    assert L[0] == 'No Finding'
    Y = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; P = te[[f'p_{l}' for l in L]].to_numpy()
    PR = P >= np.array([comum.youden(va[f'y_{l}'], va[f'p_{l}']) for l in L])
    W = np.vstack([np.ones((1, len(te)), np.float32), comum.pesos_bootstrap(te['patient'], B, SEED)])
    rate = lambda num, den: (W @ num.astype(np.float32)) / (W @ den.astype(np.float32))
    sexo = te.Sex.to_numpy(); F, M = sexo == 'Female', sexo == 'Male'
    doente, sub = ~Y[:, 0], PR[:, 0]
    v1 = rate(doente & F & sub, doente & F) - rate(doente & M & sub, doente & M)
    ks = [k for k in range(len(L)) if (Y[:, k] & F).sum() >= 10 and (Y[:, k] & M).sum() >= 10]
    v2 = np.mean([rate(Y[:, k] & PR[:, k] & F, Y[:, k] & F) - rate(Y[:, k] & PR[:, k] & M, Y[:, k] & M) for k in ks], 0)
    return {cod: (float(v[0]),) + comum.ic95(v[1:]) for cod, v in (('P1', v1), ('P2', v2))}


def brax_sexo():
    lin = []
    # escada (E0, E2, E3, E4) e Bloco D (E4s, ViT E0/E2): valores já calculados no outro PC
    E = pd.read_csv(ABL / 'escada_por_treino.csv'); E = E[E.base == 'brax']
    for _, r in E.iterrows():
        lin.append(dict(origem='escada', arquitetura='B0', configuracao=r.degrau, semente=r.semente, desfecho=r.desfecho,
                        valor=r.valor, ic_inf=r.ic_inf, ic_sup=r.ic_sup, treino=r.treino))
    D = pd.read_csv(ABL / 'bloco_d_por_treino.csv'); D = D[D.base == 'brax']
    for _, r in D.iterrows():
        arq = 'ViT' if r.rotulo.startswith('V') else 'B0'
        cfg = {'V0': 'E0', 'V2': 'E2'}.get(r.rotulo, r.rotulo)
        lin.append(dict(origem='bloco_d', arquitetura=arq, configuracao=cfg, semente=r.semente, desfecho=r.desfecho,
                        valor=r.valor, ic_inf=r.ic_inf, ic_sup=r.ic_sup, treino=r.treino))
    # Cenário 1 (Colab, receita atual = E2): predições locais
    for d in sorted((RAIZ / 'cenario1' / 'brax').glob('*_uones_frontal_pw50_esauc_reg')):
        if not (d / 'val_predictions.csv').exists():
            continue
        arq = {'effb0': 'B0', 'effb4': 'B4', 'dinov3': 'ViT'}[d.name.split('_')[0]]
        sem = int(d.name.split('seed')[1].split('_')[0])
        for cod, (v, lo, hi) in p1_p2(d).items():
            lin.append(dict(origem='cenario1', arquitetura=arq, configuracao='E2', semente=sem, desfecho=cod,
                            valor=v, ic_inf=lo, ic_sup=hi, treino=d.name))
    T = pd.DataFrame(lin)
    # sinal esperado do viés contra as mulheres: P1 > 0 (mais subdiagnóstico), P2 < 0 (menos sensibilidade)
    T['sinal_vies_feminino'] = np.where(T.desfecho == 'P1', T.valor > 0, T.valor < 0)
    T['ic_exclui_zero'] = (T.ic_inf > 0) | (T.ic_sup < 0)
    M = (T.groupby(['origem', 'arquitetura', 'configuracao', 'desfecho'])
         .agg(n_sementes=('valor', 'size'), media=('valor', 'mean'), dp=('valor', 'std'), minimo=('valor', 'min'),
              maximo=('valor', 'max'), com_sinal_feminino=('sinal_vies_feminino', 'sum'),
              ic_exclui_zero=('ic_exclui_zero', 'sum')).reset_index())
    return T, M


if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

    C = quatro_niveis()
    C.to_csv(ABL / 'contrastes_4niveis.csv', index=False)
    print('== 1. Contrastes primários em quatro níveis')
    print(C[['familia', 'desfecho', 'contraste', 'estimativa', 'ic_inf', 'ic_sup', 'margem', 'p_holm', 'nivel', 'direcao',
             'classificacao_relatorio']].round(4).to_string(index=False))
    print(f'\n{len(C)} contrastes: ' + ', '.join(f'{k} {v}' for k, v in C.nivel.value_counts().items()))

    I = inclinacoes()
    I.to_csv(ABL / 'inclinacoes_relativas.csv', index=False)
    print('\n== 2. Inclinações (E0 − E2 em relação à inclinação do E2)')
    print(I[['desfecho', 'inclinacao_E0', 'inclinacao_E2', 'dif_E0_E2', 'ic_inf_dif', 'ic_sup_dif', 'p_boot_dif',
             'dif_pct_da_inclinacao', 'max_mudanca_pct']].round(4).to_string(index=False))

    T, M = brax_sexo()
    T.to_csv(ABL / 'brax_sexo_todas_execucoes.csv', index=False)
    M.to_csv(ABL / 'brax_sexo_medias_sementes.csv', index=False)
    print('\n== 3. Sexo no BRAX: médias das sementes por configuração')
    print(M.round(4).to_string(index=False))
    for cod, nome in (('P1', 'subdiagnóstico F − M > 0'), ('P2', 'TPR macro F − M < 0')):
        t = T[T.desfecho == cod]
        print(f'{cod} ({nome}): {int(t.sinal_vies_feminino.sum())} de {len(t)} execuções; '
              f'IC exclui zero em {int(t.ic_exclui_zero.sum())} (todas no sentido feminino: '
              f'{bool((t[t.ic_exclui_zero].sinal_vies_feminino).all())})')
