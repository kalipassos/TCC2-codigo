"""Análise do Bloco D e do E4. Não usa GPU.

Usa a mesma estatística de analise_escada.py (bootstrap por paciente com semente 2026; contrastes por bootstrap
hierárquico pareado; inclinações com bootstrap hierárquico e permutação dentro da repetição). Cada parte só roda se
houver treinos concluídos.

  D3  U-Zeros no CheXpert (E2 com --incerteza zeros, rótulo "E2z"): E2z − E1 (U-Zeros contra ignorar),
      E2 − E2z (U-Ones contra U-Zeros) e E2z − E0. Desfechos P3 e P4.
  D4  reponderação só por sexo (rótulo "E4s"): E4s − E2 e E4 − E4s. O E4 − E2 dos primários fica na família de
      Holm da escada (analise_escada.py), não aqui.
  Mitigação (E4 e D4 contra o E2, secundários e descritivos, sem Holm):
      custo: AUC macro geral (achados com >= 30 positivos) e ECE geral;
      subdiagnóstico por sexo e por faixa etária (taxa no grupo e diferença contra M / 40-59), nas duas bases.
  D2  ViT (DINOv3 ViT-B/16) no BRAX, E0 contra E2. O E2 da semente 42 é refeito aqui e as sementes 43 e 44 vêm do
      Cenário 1 (Colab), se a semente 42 reproduzir. Desfechos P1 e P2.
  D1  Cenário 2b (idade) com o E0: inclinação da diferença de AUC 80+ − 40-59 em função da proporção de 80+ no
      treino (0, 50, 100%; repetições 0 a 2), E0 contra E2 (E2 = treinos existentes em larrazabal_idade/).

Holm: aplicado à família de contrastes deste script (D3, D4, D2), separada da família principal da escada.

Saídas (só agregados): analises/ablacao/bloco_d_por_treino.csv, bloco_d_contrastes.csv, bloco_d_vit_reproducao.csv,
cenario2b_e0.csv, mitigacao_por_treino.csv, mitigacao_contrastes.csv e as figuras cenario2b_e0 e
mitigacao_subdiagnostico (PNG e PDF).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import analise_escada as E  # noqa: E402  (também carrega experimentos/comum.py e os argumentos comuns)

comum, ARGS, RAIZ, SAIDA = E.comum, E.ARGS, E.RAIZ, E.SAIDA
ABL = E.ABL
BD = ABL / 'bloco_d'
C1_BRAX = RAIZ / 'cenario1' / 'brax'
C2B = RAIZ / 'larrazabal_idade' / 'chexpert_larrazabal_idade'

CONTRASTES_D = [
    ('E2z', 'E1', 'D3 U-Zeros contra ignorar (E2z − E1)'),
    ('E2', 'E2z', 'D3 U-Ones contra U-Zeros (E2 − E2z)'),
    ('E2z', 'E0', 'D3 U-Zeros + pos_weight contra cru (E2z − E0)'),
    ('E4s', 'E2', 'D4 reponderação só sexo (E4s − E2)'),
    ('E4', 'E4s', 'D4 sexo x faixa contra só sexo (E4 − E4s)'),
    ('V2', 'V0', 'D2 receita no ViT (E2 − E0)'),
]


def concluido(d):
    return all((d / f).exists() for f in ('config.json', 'test_predictions.csv', 'val_predictions.csv'))


def treinos_bloco_d():
    """{(base, rótulo, semente): pasta} com os treinos da escada (B0) mais as variantes do Bloco D."""
    runs = dict(E.treinos_da_escada())
    for base in ('brax', 'chexpert'):
        for d in sorted((BD / base).glob('*')):
            if not concluido(d):
                continue
            c = json.load(open(d / 'config.json')); s = int(c['SEED'])
            if c['ARCH'] == 'effb0' and c['DEGRAU'] == 'E2' and c['INCERTEZA'] == 'zeros':
                runs[base, 'E2z', s] = d
            elif c['ARCH'] == 'effb0' and c['DEGRAU'] == 'E4' and c['REPONDERAR'] == 'sexo':
                runs[base, 'E4s', s] = d
            elif c['ARCH'] == 'dinov3_vitb16' and base == 'brax' and c['DEGRAU'] in ('E0', 'E2'):
                runs[base, 'V' + c['DEGRAU'][1], s] = d
    # ViT E2 das sementes 43 e 44: Cenário 1 (Colab), usado só se a semente 42 reproduzir (ver reproducao_vit)
    for s in (43, 44):
        d = C1_BRAX / f'dinov3_vitb16_seed{s}_uones_frontal_pw50_esauc_reg'
        if ('brax', 'V2', s) not in runs and concluido(d):
            runs['brax', 'V2', s] = d
    return runs


def reproducao_vit(runs):
    """Compara o ViT E2 da semente 42 refeito aqui com o do Cenário 1 (Colab): AUC macro de teste e P1."""
    novo = runs.get(('brax', 'V2', 42)); ref = C1_BRAX / 'dinov3_vitb16_seed42_uones_frontal_pw50_esauc_reg'
    if novo is None or novo.parent == C1_BRAX or not concluido(ref):
        return None
    te = pd.read_csv(novo / 'test_predictions.csv', dtype={'patient': str})
    W = comum.pesos_bootstrap(te['patient'], ARGS.bootstrap, ARGS.seed)
    linhas = []
    for nome, d in (('Cenário 1 (Colab)', ref), ('refeito aqui', novo)):
        out, auc_m, _ = E.desfechos_treino('brax', d, W)
        lo, hi = comum.ic95(out['P1'][1][:E.B_TREINO])
        linhas.append(dict(treino=nome, auc_macro=auc_m, P1=out['P1'][0], P1_ic_inf=lo, P1_ic_sup=hi, P2=out['P2'][0],
                           melhor_epoca=json.load(open(d / 'config.json')).get('MELHOR_EPOCA')))
    R = pd.DataFrame(linhas)
    # mesmo critério da Fase 0 (6.5): |ΔAUC| <= 0,005 e P1 novo dentro do IC 95% do de referência
    R['reproduz'] = (abs(R.auc_macro.iloc[1] - R.auc_macro.iloc[0]) <= 0.005
                     and R.P1_ic_inf.iloc[0] <= R.P1.iloc[1] <= R.P1_ic_sup.iloc[0])
    R.to_csv(SAIDA / 'bloco_d_vit_reproducao.csv', index=False)
    return R


def contrastes_bloco_d():
    runs = treinos_bloco_d()
    rep = reproducao_vit(runs)
    if rep is not None and not bool(rep.reproduz.iloc[0]):
        print('AVISO: ViT E2 semente 42 não reproduz o Cenário 1; o D2 usa só treinos desta máquina.')
        for s in (43, 44):
            if runs.get(('brax', 'V2', s)) is not None and runs['brax', 'V2', s].parent == C1_BRAX:
                del runs['brax', 'V2', s]
    rotulos_d = {'E2z', 'E4s', 'V0', 'V2'}
    if not any(k[1] in rotulos_d for k in runs):
        print('Bloco D/E4: nenhum treino concluído.'); return None, None, rep
    rng = np.random.default_rng(ARGS.seed + 3)
    por_treino, boot = [], {}
    for base in ('brax', 'chexpert'):
        ks = sorted(k for k in runs if k[0] == base)
        W, chave_ref = None, None
        for k in ks:
            if W is None:
                te0 = pd.read_csv(runs[k] / 'test_predictions.csv', dtype={'patient': str})
                W = comum.pesos_bootstrap(te0['patient'], ARGS.bootstrap, ARGS.seed)
            out, auc_m, chaves = E.desfechos_treino(base, runs[k], W)
            chave_ref = chaves if chave_ref is None else chave_ref
            assert (chaves == chave_ref).all(), f'teste diferente em {runs[k]}'
            for cod, (v, b) in out.items():
                boot[cod, k[1], k[2]] = (v, b)
                if k[1] in rotulos_d:
                    lo, hi = comum.ic95(b[:E.B_TREINO])
                    por_treino.append(dict(base=base, rotulo=k[1], semente=k[2], desfecho=cod,
                                           descricao=E.DESFECHOS[cod][1], valor=v, ic_inf=lo, ic_sup=hi,
                                           auc_macro=auc_m, treino=runs[k].name,
                                           origem='Colab' if runs[k].parent == C1_BRAX else 'esta máquina'))
    T = pd.DataFrame(por_treino)
    C = pd.DataFrame(E.contrastar(boot, E.DESFECHOS, CONTRASTES_D, rng))
    if len(C):
        C['p_holm'] = E.holm(C.p_boot)
    T.to_csv(SAIDA / 'bloco_d_por_treino.csv', index=False); C.to_csv(SAIDA / 'bloco_d_contrastes.csv', index=False)
    return T, C, rep


# --- Mitigação: custo e subdiagnóstico por grupo (E4 e D4 contra o E2) ---------------------------------------------
CONTRASTES_MIT = [('E4', 'E2', 'E4 reponderação sexo x faixa (E4 − E2)'),
                  ('E4s', 'E2', 'D4 reponderação só sexo (E4s − E2)'),
                  ('E4', 'E4s', 'D4 sexo x faixa contra só sexo (E4 − E4s)'),
                  ('E2', 'E0', 'referência: receita (E2 − E0)')]
MIN_DOENTES = 30   # imagens com achado no grupo para estimar a taxa de subdiagnóstico


def secundarios_treino(base, d, W, nbins=10):
    """Desfechos secundários da mitigação: {código: (descrição, margem, tipo, valor, vetor bootstrap)}.
    tipo 'disparidade' (diferença contra a referência; classificada como atenua/amplifica) ou 'nivel' (taxa, AUC ou
    ECE; classificada como diminui/aumenta). Margens: as do plano (0,01 de AUC; 0,02 de subdiagnóstico); o ECE não tem
    margem fixada antes de rodar, então nunca sai 'equivalente'."""
    te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    va = pd.read_csv(d / 'val_predictions.csv', dtype={'patient': str})
    L = comum.LABELS
    Y = te[[f'y_{l}' for l in L]].to_numpy() > 0.5; P = te[[f'p_{l}' for l in L]].to_numpy()
    thr = np.array([comum.youden(va[f'y_{l}'], va[f'p_{l}']) for l in L]); PR = P >= thr
    one = np.ones((1, len(te)), np.float32)
    rate = lambda Wx, num, den: (Wx @ num.astype(np.float32)) / (Wx @ den.astype(np.float32))
    both = lambda f: (float(f(one)[0]), f(W))
    out = {}
    # custo: AUC macro geral e ECE geral (achados com >= 30 positivos, como em analise_escada.py)
    ks = [k for k in range(len(L)) if Y[:, k].sum() >= 30]
    out['AUC'] = ('AUC macro geral', 0.01, 'nivel',
                  float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in ks])),
                  np.mean([comum.auc_boot(W, Y[:, k], P[:, k]) for k in ks], 0))
    b = np.minimum((P[:, ks] * nbins).astype(int), nbins - 1)
    Sp = np.stack([np.where(b == i, P[:, ks], 0).sum(1) for i in range(nbins)], 1).astype(np.float32)
    Sy = np.stack([np.where(b == i, Y[:, ks], 0).sum(1) for i in range(nbins)], 1).astype(np.float32)
    ece = lambda Wx: np.abs(Wx @ Sp - Wx @ Sy).sum(1) / (Wx.sum(1) * len(ks))
    out['ECE'] = ('ECE geral', np.nan, 'nivel') + both(ece)
    # subdiagnóstico: imagens com achado (No Finding = 0) declaradas No Finding (p >= limiar de Youden)
    doente, sub = ~Y[:, 0], PR[:, 0]
    sexo = te.Sex.to_numpy(); faixa = comum.faixa_de(te['Age'])
    grupos = {'F': sexo == 'Female', 'M': sexo == 'Male'} | {f: faixa == f for f in comum.AGE_LABELS}
    ref = {'F': 'M', 'M': None} | {f: (None if f == '40-59' else '40-59') for f in comum.AGE_LABELS}
    for g, m in grupos.items():
        if (doente & m).sum() < MIN_DOENTES:
            continue
        out[f'SUB_{g}'] = (f'subdiagnóstico {g}', 0.02, 'nivel') + both(lambda Wx: rate(Wx, doente & m & sub, doente & m))
        r = ref[g]
        if r is not None and (doente & grupos[r]).sum() >= MIN_DOENTES:
            mr = grupos[r]
            out[f'GAP_{g}'] = (f'subdiagnóstico {g} − {r}', 0.02, 'disparidade') + both(
                lambda Wx: rate(Wx, doente & m & sub, doente & m) - rate(Wx, doente & mr & sub, doente & mr))
    return out


def classifica_nivel(lo, hi, margem):
    if lo > 0:
        return 'aumenta'
    if hi < 0:
        return 'diminui'
    if np.isfinite(margem) and -margem <= lo and hi <= margem:
        return 'equivalente'
    return 'inconclusivo'


def mitigacao(runs=None):
    runs = treinos_bloco_d() if runs is None else runs
    rotulos = {'E0', 'E2', 'E4', 'E4s'}
    if not any(k[1] in ('E4', 'E4s') for k in runs):
        print('Mitigação: nenhum treino E4 ou E4s concluído.'); return None, None
    rng = np.random.default_rng(ARGS.seed + 5)
    por_treino, boot, desf, tipo = [], {}, {}, {}
    for base in ('brax', 'chexpert'):
        ks = sorted(k for k in runs if k[0] == base and k[1] in rotulos)
        W, chave_ref = None, None
        for k in ks:
            if W is None:
                te0 = pd.read_csv(runs[k] / 'test_predictions.csv', dtype={'patient': str})
                W = comum.pesos_bootstrap(te0['patient'], ARGS.bootstrap, ARGS.seed)
                chave_ref = te0[comum.EXPORT_COLS[base][0]].to_numpy()
            te_k = pd.read_csv(runs[k] / 'test_predictions.csv', usecols=[comum.EXPORT_COLS[base][0]])
            assert (te_k.iloc[:, 0].to_numpy() == chave_ref).all(), f'teste diferente em {runs[k]}'
            for cod, (desc, margem, tp, v, bt) in secundarios_treino(base, runs[k], W).items():
                c = f'{base}:{cod}'; desf[c] = (base, desc, margem); tipo[c] = tp
                boot[c, k[1], k[2]] = (v, bt)
                lo, hi = comum.ic95(bt[:E.B_TREINO])
                por_treino.append(dict(base=base, rotulo=k[1], semente=k[2], desfecho=cod, descricao=desc, valor=v,
                                       ic_inf=lo, ic_sup=hi, treino=runs[k].name))
            del te_k
    T = pd.DataFrame(por_treino)
    C = pd.DataFrame(E.contrastar(boot, desf, CONTRASTES_MIT, rng))
    if len(C):
        C['desfecho'] = C.desfecho.str.split(':').str[1]
        C['tipo'] = [tipo[f'{b}:{d}'] for b, d in zip(C.base, C.desfecho)]
        niv = C.tipo == 'nivel'
        C.loc[niv, 'classificacao'] = [classifica_nivel(lo, hi, m) for lo, hi, m in
                                       zip(C.ic_inf[niv], C.ic_sup[niv], C.margem[niv])]
    T.to_csv(SAIDA / 'mitigacao_por_treino.csv', index=False); C.to_csv(SAIDA / 'mitigacao_contrastes.csv', index=False)
    figura_mitigacao(T)
    return T, C


def figura_mitigacao(T):
    """Subdiagnóstico por grupo (sexo e faixa etária), E0 e E2 contra E4 e E4s, nas duas bases: um ponto por semente
    e a média das sementes (traço)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    COR = {'E0': '#8a8984', 'E2': '#2a78d6', 'E4': '#b3478c', 'E4s': '#d9a13b'}
    INK2, GRID, SURF = '#52514e', '#e6e5e1', '#fcfcfb'
    plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                         'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.titlelocation': 'left', 'axes.titleweight': 'bold',
                         'legend.frameon': False, 'font.size': 9.5})
    gs = ['F', 'M'] + list(comum.AGE_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, base in zip(axes, ('brax', 'chexpert')):
        d = T[(T.base == base) & T.desfecho.str.startswith('SUB_')]
        gb = [g for g in gs if f'SUB_{g}' in set(d.desfecho)]
        degs = [r for r in ('E0', 'E2', 'E4', 'E4s') if r in set(d.rotulo)]
        w = 0.8 / len(degs)
        for j, r in enumerate(degs):
            for i, g in enumerate(gb):
                v = d[(d.rotulo == r) & (d.desfecho == f'SUB_{g}')].valor
                x = i - 0.4 + w * (j + 0.5)
                ax.scatter(np.full(len(v), x), v, s=10, color=COR[r], alpha=0.5, lw=0)
                ax.scatter([x], [v.mean()], s=34, color=COR[r], marker='_', lw=2,
                           label=r if i == 0 else None)
        ax.set_xticks(range(len(gb))); ax.set_xticklabels(gb)
        ax.axvline(1.5, color=INK2, lw=0.6)
        ax.set_title(f'{base}: subdiagnóstico por grupo', fontsize=9.5)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('imagens com achado declaradas No Finding')
    E.salvar(fig, 'mitigacao_subdiagnostico'); plt.close(fig)


# --- D1: Cenário 2b com o E0 --------------------------------------------------------------------------------------
def dif_auc_idade(d, W):
    """AUC macro 80+ − 40-59 como no notebook 2b (célula 16): achados de MONITOR com positivos e negativos na faixa."""
    cfg = json.load(open(d / 'config.json')); te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
    faixa = comum.faixa_de(te['Age'].where(te['Age'] >= 15))
    ponto, bt = {}, {}
    for f in ('80+', '40-59'):
        m = faixa == f; a, ab = [], []
        for l in cfg['MONITOR']:
            y = te[f'y_{l}'].to_numpy()[m]; p = te[f'p_{l}'].to_numpy()[m]
            if 0 < y.sum() < len(y):
                a.append(roc_auc_score(y, p)); ab.append(comum.auc_boot(W[:, m], y > 0.5, p))
        ponto[f], bt[f] = np.mean(a), np.mean(ab, 0)
    return ponto['80+'] - ponto['40-59'], bt['80+'] - bt['40-59'], te['Path'].to_numpy()


def bloco_d1():
    props, reps = (0.0, 0.5, 1.0), (0, 1, 2)
    nome = lambda p, r, sfx: f'effb0_idoso{int(round(p * 100)):03d}_rep{r}{sfx}'
    pastas = {'E2': {(p, r): C2B / nome(p, r, '') for p in props for r in reps},
              'E0': {(p, r): ABL / 'cenario2b_e0' / nome(p, r, '_E0') for p in props for r in reps}}
    pastas = {g: {k: d for k, d in v.items() if (d / 'test_predictions.csv').exists() and (d / 'config.json').exists()}
              for g, v in pastas.items()}
    if not pastas['E0'] or not pastas['E2']:
        print('D1: faltam treinos (E0 do Cenário 2b ou larrazabal_idade/).'); return None
    W, chave, val = None, None, {}
    for g, v in pastas.items():
        for k, d in v.items():
            if W is None:
                te0 = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str})
                W = comum.pesos_bootstrap(te0['patient'], ARGS.bootstrap, ARGS.seed)
            pt, bt, ch = dif_auc_idade(d, W)
            chave = ch if chave is None else chave
            assert (ch == chave).all(), f'teste diferente em {d}'
            val[g, k] = (pt, bt)
    # conferência: o E2 reproduz diferenca_idosa_jovem.csv do Cenário 2b
    ref = pd.read_csv(C2B / 'diferenca_idosa_jovem.csv').set_index(['prop', 'rep']).idosa_menos_jovem
    for (g, (p, r)), (pt, _) in val.items():
        if g == 'E2':
            assert abs(ref[p, r] - pt) < 1e-9, (p, r, ref[p, r], pt)
    linhas = E.analise_inclinacao(val, props, np.random.default_rng(ARGS.seed + 4), 'dif_auc_80mais_40a59')
    R = pd.DataFrame(linhas); R.to_csv(SAIDA / 'cenario2b_e0.csv', index=False)
    figura_d1(R)
    return R


def figura_d1(R):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK2, GRID, SURF = '#52514e', '#e6e5e1', '#fcfcfb'
    COR = {'E0': '#8a8984', 'E2': '#2a78d6'}
    plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                         'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titlelocation': 'left', 'axes.titleweight': 'bold',
                         'legend.frameon': False, 'font.size': 9.5})
    d = R[R.medida == 'dif_auc_80mais_40a59']
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for g in ('E0', 'E2'):
        v = d[d.degrau == g]
        ax.scatter(100 * v.prop.astype(float) + (-2 if g == 'E0' else 2), v.valor, s=16, color=COR[g], alpha=0.5)
        m = v.groupby('prop').valor.mean()
        ax.plot(100 * m.index.astype(float), m.values, color=COR[g], marker='o', lw=2, label=g)
    ax.axhline(0, color=INK2, lw=0.8); ax.legend()
    ax.set_xlabel('% de pacientes 80+ no treino'); ax.set_ylabel('AUC macro 80+ − 40-59')
    ax.set_title('Cenário 2b: E0 (cru) contra E2 (receita atual)')
    E.salvar(fig, 'cenario2b_e0'); plt.close(fig)


if __name__ == '__main__':
    T, C, rep = contrastes_bloco_d()
    if rep is not None:
        print('Reprodução do ViT E2 semente 42:'); print(rep.round(4).to_string(index=False))
    if C is not None and len(C):
        print(C[['desfecho', 'contraste', 'media_a', 'media_b', 'estimativa', 'ic_inf', 'ic_sup', 'p_holm',
                 'classificacao']].round(4).to_string(index=False))
    TM, CM = mitigacao()
    if CM is not None and len(CM):
        print(CM[['base', 'desfecho', 'contraste', 'media_a', 'media_b', 'estimativa', 'ic_inf', 'ic_sup',
                  'classificacao']].round(4).to_string(index=False))
    R = bloco_d1()
    if R is not None:
        print(R[R.prop == 'inclinacao'].round(4).to_string(index=False))
    print('Tabelas em', SAIDA)
