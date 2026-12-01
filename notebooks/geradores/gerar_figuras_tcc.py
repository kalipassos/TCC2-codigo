"""Figuras do capítulo de Resultados do TCC (PDF vetorial em figuras/). Não usa GPU.

Só lê tabelas agregadas do repositório (as mesmas que o notebook de prova real confere com o texto). Sem título dentro
da figura: o que for preciso para entendê-la vai na legenda (orientacoes/orientacoes_tcc2.md). Os valores numéricos
exatos de cada figura estão nas tabelas do capítulo de Resultados do TCC.

Convenções:
- grupo de referência (sexo masculino, faixa de 40 a 59 anos) em cinza; sexo feminino e BRAX em azul; faixa de 80 anos
  ou mais e CheXpert em laranja; arquiteturas com cor e marcador próprios (EfficientNet-B0 azul/círculo,
  EfficientNet-B4 verde-azulado/quadrado, DINOv3 ViT-B/16 laranja/triângulo). Paleta validada para daltonismo.
- padrão de leitura das diferenças: valores multiplicados por 100, isto é, diferenças de AUC em pontos
  (1 ponto = 0,01) e taxas a cada 100 pacientes; eixo simétrico em torno de zero; quando o painel tem uma única
  métrica, o lado desfavorável ao grupo de interesse é sombreado e os dois lados são nomeados ("pior para ...").
  Painéis que misturam métricas com sentidos opostos (por exemplo, TPR e FPR) não são sombreados.

Uso: python notebooks/geradores/gerar_figuras_tcc.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

RAIZ = Path(__file__).resolve().parents[2]
FIG = RAIZ / 'figuras'; FIG.mkdir(exist_ok=True)
AZUL, LARANJA, VERDE, CINZA, TINTA, GRADE = '#2a78d6', '#d9622b', '#1b9e77', '#6b6a66', '#1a1a1a', '#dddcd8'
SOMBRA = '#f4dccf'          # lado desfavorável ao grupo de interesse
K = 100                     # escala das diferenças: pontos de AUC / a cada 100 pacientes
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': CINZA, 'axes.labelcolor': TINTA, 'xtick.color': TINTA,
                     'ytick.color': TINTA, 'axes.grid': True, 'grid.color': GRADE, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'legend.fontsize': 7.5})


def _fmt(v, _=None):
    s = f'{v:.4f}'.rstrip('0').rstrip('.') if abs(v) > 1e-12 else '0'
    return s.replace('.', ',').replace('-', '−')


def _fmt_dif(v, _=None):     # diferenças ×100: sinal explícito, no máximo uma casa
    if abs(v) < 1e-9:
        return '0'
    s = f'{v:+.1f}'.rstrip('0').rstrip('.')
    return s.replace('.', ',').replace('-', '−')


VIRG = FuncFormatter(_fmt)
DIF = FuncFormatter(_fmt_dif)
PCT = FuncFormatter(lambda v, _: f'{v:.0f}')
EIXO_AUC = 'Diferença de AUC (pontos)'
EIXO_TAXA = 'Diferença a cada 100 pacientes'
EIXO_MISTO = 'Diferença (pontos de AUC ou a cada 100 pacientes)'
MODS = ['effb0', 'effb4', 'dinov3_vitb16']
NOME = {'effb0': 'EfficientNet-B0', 'effb4': 'EfficientNet-B4', 'dinov3_vitb16': 'DINOv3 ViT-B/16'}
CURTO = {'effb0': 'B0', 'effb4': 'B4', 'dinov3_vitb16': 'ViT'}
COR_M = {'effb0': AZUL, 'effb4': VERDE, 'dinov3_vitb16': LARANJA}
MRK_M = {'effb0': 'o', 'effb4': 's', 'dinov3_vitb16': '^'}
ACH_PT = {'No Finding': 'Sem achados', 'Enlarged Cardiomediastinum': 'Mediastino alargado', 'Cardiomegaly': 'Cardiomegalia',
          'Lung Opacity': 'Opacidade pulmonar', 'Lung Lesion': 'Lesão pulmonar', 'Edema': 'Edema',
          'Consolidation': 'Consolidação', 'Pneumonia': 'Pneumonia', 'Atelectasis': 'Atelectasia',
          'Pneumothorax': 'Pneumotórax', 'Pleural Effusion': 'Derrame pleural', 'Pleural Other': 'Outras alt. pleurais',
          'Fracture': 'Fratura', 'Support Devices': 'Dispositivos de suporte'}
FAIXAS = ['20-39', '40-59', '60-79', '80+']
FX_PT = {'0-19': '0–19', '20-39': '20–39', '40-59': '40–59', '60-79': '60–79', '80+': '80+'}


def ler(rel, **kw):
    return pd.read_csv(RAIZ / rel, **kw)


def gab(texto):
    g = ler('auditoria/gabarito_valores.csv').drop_duplicates('estatistica').set_index('estatistica')
    r = g.loc[texto]
    return r.valor_bruto, r.ic_inf_bruto, r.ic_sup_bruto


def salvar(fig, nome):
    fig.savefig(FIG / nome, bbox_inches='tight')
    plt.close(fig)
    print('  ', nome)


def eb(ax, x, y, lo, hi, horizontal=True, **kw):
    """Ponto com intervalo de confiança (lo, hi)."""
    x, y, lo, hi = map(np.atleast_1d, (x, y, lo, hi))
    kw = {'fmt': 'o', 'ms': 4.5, 'elinewidth': 1, 'capsize': 0, 'lw': 1, **kw}
    if horizontal:   # x = valor, y = posição
        return ax.errorbar(x, y, xerr=[x - lo, hi - x], **kw)
    return ax.errorbar(x, y, yerr=[y - lo, hi - y], **kw)


def zero(ax, vertical=True):
    (ax.axvline if vertical else ax.axhline)(0, color=CINZA, lw=0.8, zorder=0)


def lados(ax, ruim, grupo, ref, eixo='x', sombra=True, fonte=6.5):
    """Eixo simétrico em torno de zero; nomeia os dois lados e, se sombra, sombreia o lado desfavorável ao grupo.
    ruim = 'neg' (valor negativo é pior para o grupo: AUC, TPR) ou 'pos' (positivo é pior: FPR, subdiagnóstico)."""
    zero(ax, vertical=(eixo == 'x'))
    a, b = ax.get_xlim() if eixo == 'x' else ax.get_ylim()
    lim = max(abs(a), abs(b)) * (1.0 if eixo == 'x' else 1.25)   # no eixo vertical, folga para os rótulos de lado
    (ax.set_xlim if eixo == 'x' else ax.set_ylim)(-lim, lim)
    span = (-lim, 0) if ruim == 'neg' else (0, lim)
    if sombra:
        (ax.axvspan if eixo == 'x' else ax.axhspan)(*span, color=SOMBRA, zorder=0, lw=0)
    pior_g, pior_r = f'pior para {grupo}', f'pior para {ref}'
    neg_txt, pos_txt = (pior_g, pior_r) if ruim == 'neg' else (pior_r, pior_g)
    kw = dict(transform=ax.transAxes, fontsize=fonte, color=CINZA, linespacing=1.0)
    if eixo == 'x':
        ax.text(0.01, 1.005, '← ' + neg_txt.replace('para ', 'para\n', 1), ha='left', va='bottom', **kw)
        ax.text(0.99, 1.005, pos_txt.replace('para ', 'para →\n', 1).replace('pior para →', 'pior para →'), ha='right', va='bottom', **kw)
    else:
        fundo = dict(facecolor='white', alpha=0.75, edgecolor='none', pad=1)
        ax.text(0.02, 0.98, '↑ ' + pos_txt, ha='left', va='top', bbox=fundo, **kw)
        ax.text(0.02, 0.02, '↓ ' + neg_txt, ha='left', va='bottom', bbox=fundo, **kw)


def legenda_modelos(ax_ou_fig, modelos=MODS, **kw):
    h = [Line2D([], [], color=COR_M[m], marker=MRK_M[m], ls='', ms=5, label=NOME[m]) for m in modelos]
    ax_ou_fig.legend(handles=h, **kw)


# ============================================================================================ Cenários 2 e 2b
def fig_cenarios_2():
    """Diferença de AUC entre os grupos em cada braço dos Cenários 2 (sexo) e 2b (idade)."""
    sexo = ler('chexpert_larrazabal/estatistica/diferenca_por_repeticao.csv', index_col='prop')
    idade = (ler('larrazabal_idade/diferenca_idosa_jovem.csv')
             .pivot(index='prop', columns='rep', values='idosa_menos_jovem'))
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
    paineis = ((axs[0], sexo, AZUL, [0, 25, 50, 75, 100], 'AUC Female − Male, % mulheres {}%',
                'Imagens do sexo feminino no treino (%)', '(a) Sexo: feminino − masculino', 'as mulheres', 'os homens'),
               (axs[1], idade, LARANJA, [0, 50, 100], 'AUC 80+ − 40-59, % 80+ {}%',
                'Imagens de 80 anos ou mais no treino (%)', '(b) Idade: 80 anos ou mais − 40 a 59 anos', 'os 80+', '40–59'))
    for ax, tab, cor, props, chave, xl, tit, gr, ref in paineis:
        for rep in tab.columns:
            ax.plot(np.array(tab.index) * 100, K * tab[rep], color=cor, alpha=0.3, lw=0.8)
        v = K * np.array([gab(chave.format(p)) for p in props])
        ax.errorbar(props, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=cor, lw=1.8, marker='o',
                    ms=5, elinewidth=1, capsize=2)
        ax.set_xticks(props); ax.set_xlabel(xl); ax.set_title(tit)
    axs[0].set_ylabel(EIXO_AUC); axs[0].yaxis.set_major_formatter(DIF)
    for ax, (_, _, _, _, _, _, _, gr, ref) in zip(axs, paineis):
        lados(ax, 'neg', gr, ref, eixo='y')
    fig.tight_layout()
    salvar(fig, 'cenarios2_diferenca_auc.pdf')


def fig_c2_brax():
    """Cenário 2 no BRAX: diferença de AUC (com o CheXpert como referência) e subdiagnóstico por sexo em cada braço."""
    D = 'analises/cenario2_brax/estatistica/'
    M = ler(D + 'macro_por_braco.csv'); M = M[M.prop != 'inclinacao'].copy(); M['p'] = M.prop.astype(float) * 100
    sel = lambda met, gr: M[(M.metrica == met) & (M.grupo == gr)].sort_values('p')
    props = [0, 25, 50, 75, 100]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.9))
    # (a) diferença de AUC: BRAX (repetições e média) e CheXpert (média)
    ax = axs[0]
    reps = ler(D + 'diferenca_por_repeticao_auc.csv', index_col='prop')
    for r in reps.columns:
        ax.plot(np.array(reps.index) * 100, K * reps[r], color=AZUL, alpha=0.3, lw=0.8)
    d = sel('auc', 'Female − Male')
    ax.errorbar(d.p, K * d.valor, yerr=[K * (d.valor - d.ic_inf), K * (d.ic_sup - d.valor)], color=AZUL, lw=1.8,
                marker='o', ms=4.5, elinewidth=1, capsize=2, label='BRAX')
    chx = K * np.array([gab(f'AUC Female − Male, % mulheres {p}%')[0] for p in props])
    ax.plot(props, chx, color=CINZA, lw=1.2, ls='--', marker='s', ms=3.5, label='CheXpert')
    ax.set_title('(a) AUC: fem. − masc.'); ax.set_ylabel(EIXO_AUC); ax.yaxis.set_major_formatter(DIF)
    lados(ax, 'neg', 'as mulheres', 'os homens', eixo='y')
    ax.legend(fontsize=6.5, loc='center right', bbox_to_anchor=(1, 0.7), framealpha=0.9)
    # (b) taxa de subdiagnóstico de cada sexo
    ax = axs[1]
    for gr, cor, mk, rot, dx in (('Female', AZUL, 'o', 'Feminino', -1.2), ('Male', CINZA, 's', 'Masculino', 1.2)):
        d = sel('subdiag', gr)
        ax.errorbar(d.p + dx, K * d.valor, yerr=[K * (d.valor - d.ic_inf), K * (d.ic_sup - d.valor)], color=cor, lw=1.4,
                    marker=mk, ms=4, elinewidth=1, capsize=2, label=rot)
    ax.set_ylim(0, 50); ax.set_title('(b) Subdiagnóstico por sexo'); ax.set_ylabel('A cada 100 doentes do grupo')
    ax.legend(fontsize=6.5, loc='lower right')
    # (c) diferença de subdiagnóstico: repetições e média
    ax = axs[2]
    reps = ler(D + 'diferenca_por_repeticao_subdiag.csv', index_col='prop')
    for r in reps.columns:
        ax.plot(np.array(reps.index) * 100, K * reps[r], color=AZUL, alpha=0.3, lw=0.8)
    d = sel('subdiag', 'Female − Male')
    ax.errorbar(d.p, K * d.valor, yerr=[K * (d.valor - d.ic_inf), K * (d.ic_sup - d.valor)], color=AZUL, lw=1.8,
                marker='o', ms=4.5, elinewidth=1, capsize=2)
    ax.set_title('(c) Subdiagnóstico: fem. − masc.'); ax.set_ylabel(EIXO_TAXA); ax.yaxis.set_major_formatter(DIF)
    lados(ax, 'pos', 'as mulheres', 'os homens', eixo='y')
    for ax in axs:
        ax.set_xticks(props); ax.set_xlabel('Imagens do sexo feminino\nno treino (%)', fontsize=7.5)
    fig.tight_layout(w_pad=0.8)
    salvar(fig, 'cenario2_brax.pdf')


def fig_escada():
    """Desfechos primários por configuração da ablação da receita: cada semente e a média."""
    E = ler('analises/ablacao/escada_por_treino.csv')
    paineis = (('P1', '(a) BRAX: subdiagnóstico, fem. − masc.', 'pos', 'as mulheres', 'os homens', EIXO_TAXA),
               ('P2', '(b) BRAX: TPR, fem. − masc.', 'neg', 'as mulheres', 'os homens', EIXO_TAXA),
               ('P3', '(c) CheXpert: AUC, 80+ − 40 a 59 anos', 'neg', 'os 80+', '40–59', EIXO_AUC),
               ('P4', '(d) CheXpert: FPR, 80+ − 40 a 59 anos', 'pos', 'os 80+', '40–59', EIXO_TAXA))
    degraus = ['E0', 'E1', 'E2', 'E3', 'E4']
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.0))
    for ax, (cod, tit, ruim, gr, ref, yl) in zip(axs.ravel(), paineis):
        d = E[E.desfecho == cod]
        ds = [g for g in degraus if g in set(d.degrau)]
        for i, g in enumerate(ds):
            v = K * d[d.degrau == g].valor.to_numpy()
            cor = TINTA if g in ('E0', 'E2') else CINZA
            ax.plot(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, 'o', color=cor, ms=3, alpha=0.55)
            ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=AZUL if cod in ('P1', 'P2') else LARANJA, lw=2)
        ax.set_xticks(range(len(ds)), ds); ax.set_xlim(-0.6, len(ds) - 0.4)
        ax.set_title(tit, fontsize=8.5); ax.yaxis.set_major_formatter(DIF); ax.set_ylabel(yl, fontsize=7.5)
        ax.tick_params(labelsize=8)
        lados(ax, ruim, gr, ref, eixo='y')
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    salvar(fig, 'escada_desfechos.pdf')


# ============================================================================================ composição
def fig_prevalencia():
    P = ler('analises/composicao/prevalencia_por_sexo.csv'); P = P[P.conjunto == 'test']
    fora_brax = {'Enlarged Cardiomediastinum', 'Edema', 'Pneumothorax', 'Pleural Other'}
    ordem = list(ACH_PT)
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.9), sharey=True)
    for ax, base, tit in ((axs[0], 'CheXpert', '(a) CheXpert'), (axs[1], 'BRAX', '(b) BRAX')):
        q = P[P.base == base].set_index('achado')
        for i, a in enumerate(ordem):
            if base == 'BRAX' and a in fora_brax:
                ax.text(0.5, i, '< 30 casos', va='center', fontsize=6.5, color=CINZA)
                continue
            f, m = 100 * q.loc[a, 'prev_mulheres'], 100 * q.loc[a, 'prev_homens']
            ax.plot([f, m], [i, i], color=GRADE, lw=2, zorder=1)
            ax.plot(m, i, 'o', color=CINZA, ms=4.5, zorder=2)
            ax.plot(f, i, 'o', color=AZUL, ms=4.5, zorder=3)
        ax.set_title(tit); ax.set_xlabel('Prevalência no teste (% das imagens)'); ax.xaxis.set_major_formatter(PCT)
        ax.set_xlim(left=0)
    axs[0].set_yticks(range(len(ordem)), [ACH_PT[a] for a in ordem]); axs[0].invert_yaxis()
    axs[1].legend(handles=[Line2D([], [], color=AZUL, marker='o', ls='', label='Feminino'),
                           Line2D([], [], color=CINZA, marker='o', ls='', label='Masculino')], loc='lower right')
    fig.tight_layout(w_pad=1.0)
    salvar(fig, 'composicao_prevalencia.pdf')


def fig_idade_sexo():
    T = ler('analises/composicao/idade_por_sexo_teste.csv')
    w = 0.38
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, base, tit in ((axs[0], 'CheXpert', '(a) CheXpert'), (axs[1], 'BRAX', '(b) BRAX')):
        I = T[T.base == base].reset_index(drop=True); x = np.arange(len(I))
        for dx, col, cor, rot in ((-w / 2, 'pct_mulheres', AZUL, 'Feminino'), (w / 2, 'pct_homens', CINZA, 'Masculino')):
            b = ax.bar(x + dx, I[col], w - 0.04, color=cor, label=rot)
            ax.bar_label(b, labels=[f'{v:.1f}'.replace('.', ',') for v in I[col]], fontsize=6, padding=1.5)
        ax.set_xticks(x, [FX_PT[f] for f in I.faixa]); ax.set_xlabel('Faixa etária (anos)')
        ax.set_title(tit); ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('% das imagens do sexo'); axs[0].yaxis.set_major_formatter(PCT); axs[0].set_ylim(0, 46)
    axs[0].legend(loc='upper left')
    fig.tight_layout(w_pad=1.0)
    salvar(fig, 'composicao_idade_sexo.pdf')


# ============================================================================================ Cenário 1
def fig_c1():
    fontes = (('CheXpert', 'notebooks/avaliacao/X_frontal_pw50_esauc_reg/metricas_bootstrap.csv'),
              ('BRAX', 'notebooks/X_frontal_pw50_esauc_reg/metricas_bootstrap.csv'))
    linhas = []
    for base, arq in fontes:
        d = ler(arq); d = d[d.treino.str.contains('seed42') & (d.achado == '-')]
        for m in MODS:
            x = d[d.treino.str.startswith(m)].set_index(['metrica', 'grupo'])
            v = lambda gr: x.loc[('auc_macro', gr)].valor
            linhas.append((base, m, v('Female'), v('Male'), v('80+'), v('40-59'),
                           x.loc[('dif_auc_macro', 'Female − Male')], x.loc[('dif_auc_macro', '80+ − 40-59')]))
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
    ys = [0, 1, 2, 3.6, 4.6, 5.6]
    vg = lambda a, b, na, nb: f'{na} {a:.3f} · {nb} {b:.3f}'.replace('0.', '0,')
    for k, ax in enumerate(axs):
        for y, (base, m, f, ma, i80, i40, fm, ag) in zip(ys, linhas):
            r = fm if k == 0 else ag
            eb(ax, K * r.valor, y, K * r.ic_inf, K * r.ic_sup, color=COR_M[m], fmt=MRK_M[m])
        ax.set_yticks(ys, [f'{b} · {CURTO[m]}\n' + (vg(f, ma, 'fem.', 'masc.') if k == 0 else vg(i80, i40, '80+', '40–59'))
                           for b, m, f, ma, i80, i40, _, _ in linhas], fontsize=7)
        ax.invert_yaxis(); ax.xaxis.set_major_formatter(DIF); ax.set_xlabel(EIXO_AUC)
        lados(ax, 'neg', 'as mulheres' if k == 0 else 'os 80+', 'os homens' if k == 0 else '40–59')
        ax.set_title(('(a) Sexo: feminino − masculino' if k == 0 else '(b) Idade: 80+ − 40 a 59 anos'), pad=22)
    fig.tight_layout(w_pad=1.5)
    salvar(fig, 'cenario1_diferencas.pdf')


# ============================================================================================ Cenários 2 e 2b: grupos, escores, fairness
def fig_c2_grupos():
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 4.8))
    cfg = (('sexo', [0, 25, 50, 75, 100], '% mulheres {}%', 'Female', 'Male', 'Feminino', 'Masculino', AZUL,
            'Imagens do sexo feminino no treino (%)'),
           ('idade', [0, 50, 100], '% 80+ {}%', '80+', '40-59', '80 anos ou mais', '40 a 59 anos', LARANJA,
            'Imagens de 80 anos ou mais no treino (%)'))
    for j, (exp, props, suf, a, b, ra, rb, cor, xl) in enumerate(cfg):
        ax = axs[0, j]
        for g, c, rot, dx in ((a, cor, ra, -0.8), (b, CINZA, rb, 0.8)):
            v = np.array([gab(f'AUC {g}, {suf.format(p)}') for p in props])
            ax.errorbar(np.array(props) + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c,
                        marker='o', ms=4, lw=1.4, elinewidth=1, label=rot)
        ax.set_title(f'({"ab"[j]}) AUC macro de cada grupo'); ax.set_xticks(props); ax.yaxis.set_major_formatter(VIRG)
        ax.legend(loc='lower center' if exp == 'sexo' else 'lower right')
        ax = axs[1, j]
        for met, ls, mk, dx, sent in (('TPR', '-', 'o', -0.8, 'negativo = menos doentes detectados'),
                                      ('FPR', '--', 's', 0.8, 'negativo = menos falsos positivos')):
            v = K * np.array([gab(f'{met} {a} − {b}, {suf.format(p)}') for p in props])
            ax.errorbar(np.array(props) + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=cor, ls=ls,
                        marker=mk, ms=4, lw=1.4, elinewidth=1, label=f'{met} ({sent})')
        zero(ax, vertical=False); lim = max(abs(np.array(ax.get_ylim()))); ax.set_ylim(-lim, lim)
        ax.set_title(f'({"cd"[j]}) TPR e FPR: ' + ('feminino − masculino' if exp == 'sexo' else '80+ − 40 a 59 anos'))
        ax.set_xticks(props); ax.set_xlabel(xl); ax.yaxis.set_major_formatter(DIF)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), fontsize=6.3)
    axs[1, 0].set_ylabel(EIXO_TAXA, fontsize=7.5)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    salvar(fig, 'cenarios2_grupos.pdf')


def fig_c2_escores():
    C = ler('analises/calibracao/calibracao_por_braco.csv'); C = C[C.grupo.str.contains('−')]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7))
    itens = (('logit_pos', 'Imagens positivas', AZUL, 'o', '-'), ('logit_neg', 'Imagens negativas', LARANJA, 's', '--'),
             ('log_e_o', 'Calibração relativa', CINZA, 'D', ':'))
    for ax, exp, tit, xl in ((axs[0], 'sexo', '(a) Sexo: feminino − masculino', 'Imagens do sexo feminino no treino (%)'),
                             (axs[1], 'idade', '(b) Idade: 80 anos ou mais − 40 a 59 anos',
                              'Imagens de 80 anos ou mais no treino (%)')):
        zero(ax, vertical=False)
        q = C[C.experimento == exp]
        props = sorted(q.prop.unique())
        for k, (med, rot, cor, mk, ls) in enumerate(itens):
            r = q[q.medida == med].set_index('prop').loc[props]
            x = np.array(props) * 100 + (k - 1) * 1.2
            ax.errorbar(x, r.valor, yerr=[r.valor - r.ic_inf, r.ic_sup - r.valor], color=cor, marker=mk, ls=ls, ms=4,
                        lw=1.3, elinewidth=1, label=rot)
        ax.set_xticks([p * 100 for p in props]); ax.set_title(tit); ax.set_xlabel(xl); ax.yaxis.set_major_formatter(VIRG)
    axs[0].set_ylabel('Diferença (escala logit)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    salvar(fig, 'cenarios2_escores.pdf')


def fig_c2_fairness():
    F = ler('analises/fairness/fairness_cenarios_2_2b.csv')
    # (métrica, título, escala, lado ruim para o grupo de interesse ou None, referência da linha)
    paineis = (('paridade_demografica', '(a) Paridade demográfica', K, None, 0),
               ('impacto_disparado', '(b) Impacto disparado (razão)', 1, None, 1),
               ('igualdade_oportunidade', '(c) Igualdade de oportunidade', K, 'neg', 0),
               ('equalized_odds', '(d) Equalized odds', K, None, None),
               ('dif_subdiagnostico_NF', '(e) Subdiagnóstico', K, 'pos', 0),
               ('achados_fora_regra_4_5', '(f) Fora da regra dos 4/5', 1, None, None))
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.6))
    for ax, (met, tit, esc, ruim, ref) in zip(axs.ravel(), paineis):
        for exp, cor, mk, rot in (('sexo', AZUL, 'o', 'Sexo (fem. em relação ao masc.)'),
                                  ('idade', LARANJA, 's', 'Idade (80+ em relação a 40–59)')):
            r = F[(F.experimento == exp) & (F.metrica == met)].sort_values('prop')
            x = r.prop.to_numpy() * 100
            if met == 'achados_fora_regra_4_5':
                ax.plot(x, r.valor, color=cor, marker=mk, ms=4, lw=1.3, label=rot)
            else:
                ax.errorbar(x, esc * r.valor, yerr=[esc * (r.valor - r.ic_inf), esc * (r.ic_sup - r.valor)], color=cor,
                            marker=mk, ms=4, lw=1.3, elinewidth=1, label=rot)
        if ref is not None and ruim is None:
            ax.axhline(ref, color=CINZA, lw=0.8, zorder=0)
        if ruim:
            lados(ax, ruim, 'o grupo', 'a referência', eixo='y', fonte=6)
        ax.set_title(tit, fontsize=8); ax.set_xticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PCT if met in ('equalized_odds', 'achados_fora_regra_4_5') else DIF if esc == K else VIRG)
        ax.tick_params(labelsize=7.5)
    axs[1, 2].set_ylim(-0.5, 14); axs[1, 2].set_yticks(range(0, 15, 2)); axs[1, 2].axhline(0, color=CINZA, lw=0.8, zorder=0)
    for ax in axs[1]:
        ax.set_xlabel('Grupo de interesse no treino (%)', fontsize=7.5)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.0, w_pad=0.8)
    salvar(fig, 'cenarios2_fairness.pdf')


# ============================================================================================ sexo controlado pela idade
def fig_sexo_idade():
    S = ler('analises/sexo_por_idade/dif_sexo_por_faixa.csv')
    fig = plt.figure(figsize=(6.3, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.6, wspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    rots, y = [], 0
    for m in MODS:
        q = S[S.analise == f'Cenário 1 (chexpert, {m})']
        for met in ('AUC', 'TPR', 'FPR'):
            for k, (fx, mk, cor) in enumerate((('todas', 'o', CINZA), ('padronizada', 'o', AZUL), ('80+', '^', LARANJA))):
                r = q[(q.faixa == fx) & (q.metrica == met)].iloc[0]
                eb(ax, K * r.dif_mulheres_menos_homens, y + (k - 1) * 0.22, K * r.ic_inf, K * r.ic_sup, color=cor, fmt=mk,
                   ms=3.8, mfc='white' if fx == 'todas' else cor)
            rots.append((y, f'{CURTO[m]} · {met}')); y += 1
        y += 0.5
    zero(ax); lim = max(abs(np.array(ax.get_xlim()))); ax.set_xlim(-lim, lim)
    ax.set_yticks([a for a, _ in rots], [b for _, b in rots]); ax.invert_yaxis()
    ax.set_title('(a) Cenário 1, por arquitetura'); ax.set_xlabel('Fem. − masc. (pontos de AUC\nou a cada 100 pacientes)')
    ax.xaxis.set_major_formatter(DIF)
    ax.legend(handles=[Line2D([], [], color=CINZA, marker='o', mfc='white', ls='', label='Bruta'),
                       Line2D([], [], color=AZUL, marker='o', ls='', label='Padronizada por idade'),
                       Line2D([], [], color=LARANJA, marker='^', ls='', label='Só 80 anos ou mais')],
              loc='upper center', bbox_to_anchor=(0.45, -0.13), ncol=1)
    ax = fig.add_subplot(gs[0, 1]); zero(ax, vertical=False)
    props = [0, 25, 50, 75, 100]
    q = S[S.analise == 'Cenário 2 (CheXpert, B0)']
    for met, ls in (('TPR', '-'), ('FPR', '--')):
        for fx, cor, mfc in (('todas', CINZA, 'white'), ('padronizada', AZUL, AZUL)):
            r = q[(q.faixa == fx) & (q.metrica == met)].set_index('braco').loc[[f'{p}% mulheres' for p in props]]
            ax.plot(props, K * r.dif_mulheres_menos_homens, color=cor, ls=ls, marker='o', ms=3.5, mfc=mfc, lw=1.2,
                    label=f'{met}, {"bruta" if fx == "todas" else "padronizada"}')
    ax.set_xticks(props); ax.set_xlabel('Sexo feminino no treino (%)'); ax.yaxis.set_major_formatter(DIF)
    ax.set_ylabel('A cada 100 pacientes', fontsize=7.5)
    ax.set_title('(b) Cenário 2, por braço'); ax.legend(fontsize=6.5, loc='upper left', ncol=1)
    ax = fig.add_subplot(gs[1, 1]); zero(ax, vertical=False)
    q = S[(S.analise == 'Cenário 2 (CheXpert, B0)') & (S.braco == '50% mulheres')]
    for k, (met, cor, mk) in enumerate((('AUC', CINZA, 'D'), ('TPR', AZUL, 'o'), ('FPR', LARANJA, 's'))):
        r = q[q.metrica == met].set_index('faixa').loc[FAIXAS]
        x = np.arange(4) + (k - 1) * 0.15
        d = K * r.dif_mulheres_menos_homens
        ax.errorbar(x, d, yerr=[d - K * r.ic_inf, K * r.ic_sup - d], color=cor, fmt=mk, ms=3.8, elinewidth=1, label=met)
    ax.set_xticks(range(4), [FX_PT[f] for f in FAIXAS]); ax.set_xlabel('Faixa etária (anos)')
    ax.yaxis.set_major_formatter(DIF); ax.set_title('(c) Braço de 50%, por faixa')
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.32))
    salvar(fig, 'sexo_controlado_idade.pdf')


# ============================================================================================ subdiagnóstico no BRAX
def fig_subdiag_brax():
    SS = ler('analises/subdiagnostico/subdiagnostico_sementes.csv', dtype={'semente': str})
    U = ler('analises/subdiagnostico/subdiagnostico_sexo_equipamento.csv')
    linhas = []
    for mod, nome in (('effb0', 'EfficientNet-B0'), ('effb4', 'EfficientNet-B4'), ('dinov3_vitb16', 'DINOv3 ViT-B/16')):
        if mod == 'effb4':
            linhas.append((f'{CURTO[mod]} · 42', U[U.modelo == nome].set_index('medida'))); continue
        for s in ('42', '43', '44', 'media_42_43_44'):
            linhas.append((f'{CURTO[mod]} · {"média" if s.startswith("media") else s}',
                           SS[(SS.modelo == nome) & (SS.semente == s)].set_index('medida')))
    ys, y = [], 0
    for rot, _ in linhas:
        ys.append(y); y += 1.6 if 'média' in rot or rot.startswith('B4') else 1
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.6), sharey=True, gridspec_kw={'width_ratios': [1, 1.2]})
    ax = axs[0]
    for y, (rot, q) in zip(ys, linhas):
        f, m = K * q.loc['taxa_fem'].valor, K * q.loc['taxa_masc'].valor
        ax.plot([m, f], [y, y], color=GRADE, lw=2, zorder=1)
        ax.plot(m, y, 'o', color=CINZA, ms=4.5); ax.plot(f, y, 'o', color=AZUL, ms=4.5)
        ax.text(max(f, m) + 1, y, f'{f:.0f} × {m:.0f}', va='center', fontsize=6.5, color=TINTA)
    ax.set_xlim(15, 45)
    ax.set_title('(a) Taxa de subdiagnóstico', pad=14); ax.set_xlabel('A cada 100 doentes do grupo')
    ax.text(0.01, 1.005, 'feminino × masculino', transform=ax.transAxes, fontsize=6.5, color=CINZA, va='bottom')
    ax = axs[1]
    for y, (rot, q) in zip(ys, linhas):
        for k, (med, mk, cor) in enumerate((('bruta', 'o', TINTA), ('padronizada_fabricante', 's', VERDE),
                                            ('padronizada_incidencia', '^', LARANJA))):
            r = q.loc[med]
            eb(ax, K * r.valor, y + (k - 1) * 0.22, K * r.ic_inf, K * r.ic_sup, color=cor, fmt=mk, ms=3.6)
    ax.set_xlabel('Diferença a cada 100 doentes'); ax.xaxis.set_major_formatter(DIF)
    lados(ax, 'pos', 'as mulheres', 'os homens')
    ax.set_title('(b) Diferença fem. − masc.', pad=22)
    axs[0].set_yticks(ys, [r for r, _ in linhas]); axs[0].invert_yaxis()
    axs[0].legend(handles=[Line2D([], [], color=AZUL, marker='o', ls='', label='Feminino'),
                           Line2D([], [], color=CINZA, marker='o', ls='', label='Masculino')],
                  loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.5)
    axs[1].legend(handles=[Line2D([], [], color=TINTA, marker='o', ls='', label='Bruta'),
                           Line2D([], [], color=VERDE, marker='s', ls='', label='Padr. por fabricante'),
                           Line2D([], [], color=LARANJA, marker='^', ls='', label='Padr. por incidência')],
                  loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=3, fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    salvar(fig, 'brax_subdiagnostico_sexo.pdf')


def fig_subdiag_estratos():
    U = ler('analises/subdiagnostico/subdiagnostico_sexo_equipamento.csv')
    Cp = ler('analises/subdiagnostico/composicao_sexo_equipamento.csv')
    Cp = Cp[Cp.modelo == 'EfficientNet-B0'].set_index(['fator', 'estrato'])
    estratos = [('fabricante', f'F{i}', f'Fabricante {i}') for i in (1, 2, 3, 5, 6)] + \
               [('incidencia', 'AP', 'Incidência AP'), ('incidencia', 'PA', 'Incidência PA')]
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ys = [0, 1, 2, 3, 4, 5.6, 6.6]
    for y, (fat, est, _) in zip(ys, estratos):
        for k, m in enumerate(MODS):
            v = K * U[(U.modelo == NOME[m]) & (U.medida == f'{fat}:{est}')].valor.iloc[0]
            ax.plot(v, y + (k - 1) * 0.2, MRK_M[m], color=COR_M[m], ms=4.5)
    ax.set_yticks(ys, [f'{r} ({Cp.loc[(f, e)].doentes_fem} F, {Cp.loc[(f, e)].doentes_masc} M)' for f, e, r in estratos])
    ax.invert_yaxis(); ax.xaxis.set_major_formatter(DIF)
    ax.set_xlabel('Diferença de subdiagnóstico fem. − masc., a cada 100 doentes')
    lados(ax, 'pos', 'as mulheres', 'os homens')
    legenda_modelos(ax, loc='upper center', bbox_to_anchor=(0.4, -0.2), ncol=3)
    fig.tight_layout()
    salvar(fig, 'brax_subdiagnostico_estratos.pdf')


# ============================================================================================ Cenário 3 e treino misto
ORIG = (('propria', 'Própria base', TINTA, 'o'), ('outra', 'Outra base', LARANJA, 's'), ('misto', 'Treino misto', AZUL, '^'))
MET_PT = {'AUC': 'AUC macro', 'TPR': 'TPR (a cada 100)', 'FPR': 'FPR (a cada 100)', 'subdiag': 'Subdiagnóstico (a cada 100)'}


def fig_misto_geral():
    MR = ler('analises/treino_misto/resumo_treino_misto.csv'); MR = MR[MR.grupo == 'todos']
    fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.5))
    for ax, (met, tit) in zip(axs, MET_PT.items()):
        esc = 1 if met == 'AUC' else K
        for i, base in enumerate(('chexpert', 'brax')):
            for k, (mod, rot, cor, mk) in enumerate(ORIG):
                r = MR[(MR.teste == base) & (MR.modelo == mod) & (MR.metrica == met)].iloc[0]
                eb(ax, i + (k - 1) * 0.22, esc * r.valor, esc * r.ic_inf, esc * r.ic_sup, horizontal=False, color=cor,
                   fmt=mk, ms=4.5, label=rot if i == 0 else None)
        ax.set_xticks([0, 1], ['CheXpert', 'BRAX']); ax.set_xlim(-0.5, 1.5); ax.set_title(tit, fontsize=7.5)
        ax.yaxis.set_major_formatter(VIRG if met == 'AUC' else PCT); ax.tick_params(labelsize=7.5); ax.grid(axis='x', visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.6)
    salvar(fig, 'misto_geral.pdf')


def fig_misto_grupos():
    MD = ler('analises/treino_misto/diferencas_treino_misto.csv'); MD = MD[MD.tipo == 'entre grupos']
    linhas = [(c, m) for c in ('Female − Male', '80+ − 40-59') for m in ('AUC', 'TPR', 'FPR', 'subdiag')]
    ys = [0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6]
    rot = {'Female − Male': 'Fem. − masc.', '80+ − 40-59': '80+ − 40–59'}
    met = {'AUC': 'AUC', 'TPR': 'TPR', 'FPR': 'FPR', 'subdiag': 'Subdiagnóstico'}
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, base, tit in ((axs[0], 'chexpert', '(a) Teste do CheXpert'), (axs[1], 'brax', '(b) Teste do BRAX')):
        zero(ax)
        for y, (c, m) in zip(ys, linhas):
            for k, (mod, nome, cor, mk) in enumerate(ORIG):
                r = MD[(MD.teste == base) & (MD.modelo == mod) & (MD.comparacao == c) & (MD.metrica == m)].iloc[0]
                eb(ax, K * r.valor, y + (k - 1) * 0.22, K * r.ic_inf, K * r.ic_sup, color=cor, fmt=mk, ms=3.8)
        lim = max(abs(np.array(ax.get_xlim()))); ax.set_xlim(-lim, lim)
        ax.set_title(tit); ax.xaxis.set_major_formatter(DIF); ax.set_xlabel(EIXO_MISTO, fontsize=7.5)
    axs[0].set_yticks(ys, [f'{rot[c]} · {met[m]}' for c, m in linhas]); axs[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, ls='', label=n) for _, n, c, mk in ORIG], loc='lower center',
               ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    salvar(fig, 'misto_grupos.pdf')


# ============================================================================================ hipóteses
def _H():
    H = ler('analises/hipoteses_vies/hipoteses_vies.csv'); H['detalhe'] = H['detalhe'].fillna('')
    return H[H.semente == 42]


def _h(H, base, med, grupo, det='', modelo='effb0'):
    return H[(H.base == base) & (H.modelo == modelo) & (H.medida == med) & (H.grupo == grupo) & (H.detalhe == det)].iloc[0]


def _forest_modelos(ax, H, itens, ys):
    """itens: (base, medida, grupo, detalhe) por linha; um marcador por arquitetura; valores ×100."""
    for y, (base, med, grupo, det) in zip(ys, itens):
        for k, m in enumerate(MODS):
            r = _h(H, base, med, grupo, det, m)
            eb(ax, K * r.valor, y + (k - 1) * 0.22, K * r.ic_inf, K * r.ic_sup, color=COR_M[m], fmt=MRK_M[m], ms=3.8)
    ax.xaxis.set_major_formatter(DIF)


def fig_hip_sexo_brax():
    H = _H()
    itens = [('brax', 'escore_NF', 'Female − Male', 'com_achado'), ('brax', 'escore_NF', 'Female − Male', 'sem_achado'),
             ('brax', 'AUC_NF', 'Female − Male', ''), ('brax', 'dif_subdiag', 'Female − Male', 'unico'),
             ('brax', 'dif_subdiag', 'Female − Male', 'padronizada_n_achados'), ('brax', 'dif_subdiag', 'Female − Male', 'grupo')]
    rots = ['Escore de "sem achados",\nimagens com achado', 'Escore de "sem achados",\nimagens sem achado',
            'AUC de "sem achados"', 'Subdiagnóstico, bruta', 'Subdiagnóstico, padronizada\npelo número de achados',
            'Subdiagnóstico, com\nlimiar por sexo']
    ys = [0, 1, 2.4, 3.8, 4.8, 5.8]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    _forest_modelos(ax, H, itens, ys)
    zero(ax); lim = max(abs(np.array(ax.get_xlim()))); ax.set_xlim(-lim, lim)
    ax.set_yticks(ys, rots); ax.invert_yaxis()
    ax.set_xlabel('Feminino − masculino (pontos de escore ou de AUC,\nou a cada 100 doentes)', fontsize=7.5)
    legenda_modelos(ax, loc='upper center', bbox_to_anchor=(0.35, -0.22), ncol=3)
    fig.tight_layout()
    salvar(fig, 'hipoteses_sexo_brax.pdf')


def fig_hip_achados():
    H = _H()
    ach = ['Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pleural Effusion',
           'Fracture', 'Support Devices']
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ys = list(range(len(ach)))
    _forest_modelos(ax, H, [('brax', 'subdiag_achado', 'Female − Male', a) for a in ach], ys)
    ax.set_yticks(ys, [ACH_PT[a] for a in ach]); ax.invert_yaxis()
    ax.set_xlabel('Diferença de subdiagnóstico fem. − masc., a cada 100 doentes')
    lados(ax, 'pos', 'as mulheres', 'os homens')
    legenda_modelos(ax, loc='upper center', bbox_to_anchor=(0.4, -0.15), ncol=3)
    fig.tight_layout()
    salvar(fig, 'hipoteses_achados_brax.pdf')


def fig_hip_idade():
    H = _H()
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.0), gridspec_kw={'height_ratios': [1, 1.3]})
    for j, (base, nome) in enumerate((('chexpert', 'CheXpert'), ('brax', 'BRAX'))):
        ax = axs[0, j]
        for m in MODS:
            ax.plot(range(4), [K * _h(H, base, 'subdiag', f, 'unico', m).valor for f in FAIXAS], color=COR_M[m],
                    marker=MRK_M[m], ms=4, lw=1.2)
        ax.set_xticks(range(4), [FX_PT[f] for f in FAIXAS]); ax.set_ylim(bottom=0); ax.yaxis.set_major_formatter(PCT)
        ax.set_title(f'({"ab"[j]}) {nome}: subdiagnóstico'); ax.set_xlabel('Faixa etária (anos)')
        ax = axs[1, j]
        itens = [(base, 'dif_subdiag', p, d) for p in ('20-39 − 40-59', '80+ − 40-59')
                 for d in ('unico', 'padronizada_n_achados', 'grupo')]
        ys = [0, 1, 2, 3.5, 4.5, 5.5]
        _forest_modelos(ax, H, itens, ys)
        ax.set_yticks(ys, ['20–39 − 40–59, bruta', '  padronizada', '  limiar por faixa',
                           '80+ − 40–59, bruta', '  padronizada', '  limiar por faixa'] if j == 0 else [])
        ax.invert_yaxis(); ax.set_xlabel('Diferença a cada 100 doentes')
        lados(ax, 'pos', '20–39 ou 80+', '40–59')
        ax.set_title(f'({"cd"[j]}) {nome}: diferença entre faixas', pad=22)
    axs[0, 0].set_ylabel('A cada 100 doentes da faixa', fontsize=7.5)
    legenda_modelos(fig, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.2, w_pad=1.0)
    salvar(fig, 'hipoteses_idade_subdiagnostico.pdf')


def fig_hip_idade_auc():
    H = _H()
    itens = [(b, 'dif_AUC', '80+ − 40-59', d) for b in ('chexpert', 'brax') for d in ('bruta', 'padronizada_outros_achados')]
    ys = [0, 1, 2.5, 3.5]
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    _forest_modelos(ax, H, itens, ys)
    ax.set_yticks(ys, ['CheXpert, bruta', 'CheXpert, padronizada', 'BRAX, bruta', 'BRAX, padronizada'])
    ax.invert_yaxis(); ax.set_xlabel('Diferença de AUC macro, 80+ − 40 a 59 anos (pontos)')
    lados(ax, 'neg', 'os 80+', '40–59')
    legenda_modelos(ax, loc='upper center', bbox_to_anchor=(0.35, -0.3), ncol=3)
    fig.tight_layout()
    salvar(fig, 'hipoteses_idade_auc.pdf')


def fig_hip_limiar():
    H = _H()
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.7), sharey=True)
    for ax, m in zip(axs, MODS):
        for det, cor, mfc, rot in (('unico', CINZA, 'white', 'limiar único'), ('grupo', LARANJA, LARANJA, 'limiar por faixa')):
            ax.plot(range(4), [K * _h(H, 'chexpert', 'fpr', f, det, m).valor for f in FAIXAS], '-o', color=cor, mfc=mfc,
                    ms=4, lw=1.3, label=f'Falsos positivos, {rot}')
            ax.plot(range(4), [K * _h(H, 'chexpert', 'subdiag', f, det, m).valor for f in FAIXAS], '--s', color=cor, mfc=mfc,
                    ms=3.5, lw=1.1, label=f'Subdiagnóstico, {rot}')
        ax.set_xticks(range(4), [FX_PT[f] for f in FAIXAS]); ax.set_title(NOME[m]); ax.yaxis.set_major_formatter(PCT)
        ax.set_xlabel('Faixa etária (anos)'); ax.set_ylim(0, 50)
    axs[0].set_ylabel('A cada 100 pacientes')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.08), fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    salvar(fig, 'hipoteses_limiar_custo.pdf')


# ============================================================================================ escada e reponderação
def fig_escada_auc_ece():
    E = ler('analises/ablacao/escada_por_treino.csv').drop_duplicates(['base', 'degrau', 'semente'])
    Kc = ler('analises/ablacao/escada_calibracao.csv'); Kc = Kc[Kc.grupo == 'todos']
    degraus = ['E0', 'E1', 'E2', 'E3', 'E4']
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for ax, tab, col, tit in ((axs[0], E, 'auc_macro', '(a) AUC macro geral'), (axs[1], Kc, 'ece', '(b) ECE geral')):
        for base, cor, dx, rot in (('brax', AZUL, -0.13, 'BRAX'), ('chexpert', LARANJA, 0.13, 'CheXpert')):
            for i, g in enumerate(degraus):
                v = tab[(tab.base == base) & (tab.degrau == g)][col].to_numpy()
                if not len(v):
                    continue
                ax.plot(np.full(len(v), i + dx), v, 'o', color=cor, ms=3, alpha=0.45)
                ax.plot([i + dx - 0.1, i + dx + 0.1], [v.mean()] * 2, color=cor, lw=2, label=rot if i == 0 else None)
        ax.set_xticks(range(5), degraus); ax.set_title(tit); ax.yaxis.set_major_formatter(VIRG); ax.set_xlabel('Configuração')
    axs[1].set_ylim(bottom=0); axs[1].legend(loc='center right')
    fig.tight_layout(w_pad=1.2)
    salvar(fig, 'escada_auc_ece.pdf')


def fig_escada_contrastes():
    N = ler('analises/ablacao/contrastes_4niveis.csv')
    N = N[N.familia == 'escada']          # só a ablação principal; as variantes (bloco_d) não entram no texto
    # E5 − E2 (reponderação por grupo e rótulo, teste causal), classificado com a mesma regra dos 4 níveis
    E5 = ler('analises/mecanismos/m6_e5_contrastes.csv'); E5 = E5[E5.contraste.str.startswith('teste causal')].copy()
    dentro = (E5.ic_inf > -E5.margem) & (E5.ic_sup < E5.margem); sig = E5.p_holm < 0.05
    E5['nivel'] = np.where(sig & ~dentro, 'relevante', np.where(sig, 'detectável mas pequeno', np.where(dentro, 'equivalente', 'inconclusivo')))
    E5['familia'] = 'e5'; E5['contraste'] = 'E5 − E2'
    N = pd.concat([N, E5[['familia', 'desfecho', 'contraste', 'estimativa', 'ic_inf', 'ic_sup', 'margem', 'nivel']]], ignore_index=True)
    rot_c = {'receita (E2 − E0)': 'E2 − E0 (receita)', 'aumento (E3 − E2)': 'E3 − E2 (aumento de dados)',
             'mitigação (E4 − E2)': 'E4 − E2 (repond. por grupo)', 'pos_weight (E1 − E0)': 'E1 − E0 (pos_weight)',
             'incerteza (E2 − E1)': 'E2 − E1 (U-Ones)', 'D4 reponderação só sexo (E4s − E2)': 'E4s − E2 (repond. só sexo)',
             'D4 sexo x faixa contra só sexo (E4 − E4s)': 'E4 − E4s (acréscimo da faixa)',
             'D2 receita no ViT (E2 − E0)': 'E2 − E0, ViT', 'D3 U-Zeros contra ignorar (E2z − E1)': 'E2z − E1 (U-Zeros × ignorar)',
             'D3 U-Ones contra U-Zeros (E2 − E2z)': 'E2 − E2z (U-Ones × U-Zeros)',
             'D3 U-Zeros + pos_weight contra cru (E2z − E0)': 'E2z − E0',
             'E5 − E2': 'E5 − E2 (repond. por grupo e rótulo)'}
    estilo = {'relevante': ('o', TINTA, TINTA), 'detectável mas pequeno': ('D', AZUL, AZUL),
              'equivalente': ('o', CINZA, 'white'), 'inconclusivo': ('s', LARANJA, 'white')}
    # (código, título, lado em que a disparidade aumenta, grupo, unidade)
    paineis = (('P1', '(a) BRAX: subdiagnóstico, fem. − masc.', 'pos', 'as mulheres', 'a cada 100'),
               ('P2', '(b) BRAX: TPR, fem. − masc.', 'neg', 'as mulheres', 'a cada 100'),
               ('P3', '(c) CheXpert: AUC, 80+ − 40 a 59 anos', 'neg', 'os 80+', 'pontos'),
               ('P4', '(d) CheXpert: FPR, 80+ − 40 a 59 anos', 'pos', 'os 80+', 'a cada 100'))
    alturas = [len(N[N.desfecho == c]) + 0.6 for c, *_ in paineis]
    fig, axs = plt.subplots(4, 1, figsize=(6.3, 7.2), gridspec_kw={'height_ratios': alturas})
    for ax, (cod, tit, piora, grupo, un) in zip(axs, paineis):
        q = N[N.desfecho == cod].reset_index(drop=True)
        marg = K * q.margem.iloc[0]
        ax.axvspan(-marg, marg, color=GRADE, alpha=0.6, lw=0, zorder=0); zero(ax)
        ys, y, fam0 = [], 0, q.familia.iloc[0]
        for _, r in q.iterrows():
            if r.familia != fam0:
                y += 0.6; fam0 = r.familia
            ys.append(y); y += 1
        for y, (_, r) in zip(ys, q.iterrows()):
            mk, cor, mfc = estilo[r.nivel]
            eb(ax, K * r.estimativa, y, K * r.ic_inf, K * r.ic_sup, color=cor, fmt=mk, mfc=mfc, ms=4.5)
        ax.set_yticks(ys, [rot_c[c] for c in q.contraste], fontsize=7); ax.set_ylim(max(ys) + 0.6, min(ys) - 0.6)
        ax.set_title(f'{tit} ({un})', pad=16); ax.xaxis.set_major_formatter(DIF); ax.xaxis.set_major_locator(MaxNLocator(7))
        lim = max(abs(K * q.ic_inf).max(), abs(K * q.ic_sup).max(), marg) * 1.12
        ax.set_xlim(-lim, lim)
        kw = dict(transform=ax.transAxes, fontsize=6.5, color=CINZA, va='bottom')
        aum, red = f'aumenta a desvantagem d{grupo[0:2] if grupo.startswith("os") else "as"} {grupo.split(" ", 1)[1]}', 'reduz a desvantagem'
        esq, dir_ = (('← ' + aum, red + ' →') if piora == 'neg' else ('← ' + red, aum + ' →'))
        ax.text(0.01, 1.005, esq, ha='left', **kw); ax.text(0.99, 1.005, dir_, ha='right', **kw)
    axs[-1].set_xlabel('Diferença entre configurações (média das sementes)')
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, mfc=f, ls='', label={'relevante': 'Relevante', 'detectável mas pequeno': 'Detectável mas pequena', 'equivalente': 'Equivalente', 'inconclusivo': 'Inconclusiva'}[n])
                        for n, (mk, c, f) in estilo.items()] +
                       [plt.Rectangle((0, 0), 1, 1, color=GRADE, alpha=0.6, label='Margem de equivalência')],
               loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.0)
    salvar(fig, 'escada_contrastes.pdf')


def fig_e4():
    M = ler('analises/ablacao/mitigacao_contrastes.csv'); M = M[M.contraste.str.startswith('E4 rep')]
    itens = [('AUC', 'AUC macro (pontos)'), ('ECE', 'ECE (pontos)'), ('SUB_F', 'Subdiag., feminino'), ('SUB_M', 'Subdiag., masculino'),
             ('GAP_F', 'Subdiag., fem. − masc.'), ('SUB_0-19', 'Subdiag., 0–19'), ('SUB_20-39', 'Subdiag., 20–39'),
             ('SUB_40-59', 'Subdiag., 40–59'), ('SUB_60-79', 'Subdiag., 60–79'), ('SUB_80+', 'Subdiag., 80+'),
             ('GAP_20-39', 'Subdiag., 20–39 − 40–59'), ('GAP_80+', 'Subdiag., 80+ − 40–59')]
    ys, y = [], 0
    for k, _ in itens:
        if k in ('SUB_F', 'SUB_0-19'):
            y += 0.6
        ys.append(y); y += 1
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.7), sharey=True)
    for ax, base, tit, cor in ((axs[0], 'brax', '(a) BRAX', AZUL), (axs[1], 'chexpert', '(b) CheXpert', LARANJA)):
        zero(ax)
        q = M[M.base == base].set_index('desfecho')
        for y, (k, _) in zip(ys, itens):
            r = q.loc[k]
            exclui = r.ic_inf > 0 or r.ic_sup < 0
            eb(ax, K * r.estimativa, y, K * r.ic_inf, K * r.ic_sup, color=cor, mfc=cor if exclui else 'white', ms=4.5)
        lim = max(abs(np.array(ax.get_xlim()))); ax.set_xlim(-lim, lim)
        ax.set_title(tit); ax.xaxis.set_major_formatter(DIF)
        ax.set_xlabel('E4 − E2 (pontos ou a cada 100 doentes)', fontsize=7.5)
    axs[0].set_yticks(ys, [r for _, r in itens]); axs[0].invert_yaxis()
    fig.tight_layout(w_pad=1.0)
    salvar(fig, 'e4_reponderacao.pdf')



# ============================================================================================ Mecanismo (atalho de prevalência)
def fig_mecanismo():
    """Deslocamento de logit nos negativos × diferença de prevalência no treino (Δprior), E2 contra E5."""
    P = ler('analises/mecanismos/m1_pontos.csv'); R = ler('analises/mecanismos/m1_regressao.csv')
    R = R[R.imagens == 'neg']
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0))
    for ax, (base, atr, tit) in zip(axs, (('chexpert', 'faixa', '(a) CheXpert, faixas etárias'), ('brax', 'sexo', '(b) BRAX, sexo'))):
        lim = 0
        for deg, cor, mk, rot in (('E2', AZUL, 'o', 'E2 (receita atual)'), ('E5', LARANJA, 's', 'E5 (reponderação por grupo e rótulo)')):
            q = P[(P.base == base) & (P.atributo == atr) & (P.degrau == deg)]
            r = R[(R.base == base) & (R.atributo == atr) & (R.degrau == deg)].iloc[0]
            ax.scatter(q.dprior, q.neg, s=14, color=cor, marker=mk, alpha=0.75, lw=0, label=rot, zorder=3)
            xs = np.linspace(q.dprior.min(), q.dprior.max(), 50)
            ax.plot(xs, r.intercepto + r.inclinacao * xs, color=cor, lw=1.6, zorder=2)
            lim = max(lim, q.dprior.abs().max(), q.neg.abs().max())
        lim *= 1.08
        ax.plot([-lim, lim], [-lim, lim], color=CINZA, lw=0.8, ls='--', zorder=1)
        ax.axhline(0, color=GRADE, lw=0.8, zorder=0); ax.axvline(0, color=GRADE, lw=0.8, zorder=0)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal', adjustable='box')
        ax.set_title(tit); ax.set_xlabel('Δ prevalência no treino (log-odds)')
        ax.xaxis.set_major_formatter(VIRG); ax.yaxis.set_major_formatter(VIRG)
    axs[0].set_ylabel('Deslocamento do escore (logit)')
    axs[1].legend(loc='lower right', fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    salvar(fig, 'mecanismo_prevalencia.pdf')

# ============================================================================================ Matrizes de confusão
def _matrizes(base, grupos, titulos, nome):
    """Matrizes de confusão do rótulo "sem achados" por grupo (B0, semente 42); cor = % da linha (real)."""
    M = ler('analises/matrizes_confusao/matrizes_sem_achados.csv')
    M = M[M.base == base]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('azul', ['#f3f7fc', AZUL])
    fig, axs = plt.subplots(1, len(grupos), figsize=(2.15 * len(grupos) + 0.4, 2.3), squeeze=False)
    for ax, gr, tit in zip(axs[0], grupos, titulos):
        q = M[M.grupo == gr]
        n = np.array([[q[(q.real == r) & (q.previsto == p)].n.iloc[0] for p in ('com achado', 'sem achados')]
                      for r in ('com achado', 'sem achado')], float)
        pct = n / n.sum(1, keepdims=True)
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(2):
            for j in range(2):
                cor = 'white' if pct[i, j] > 0.55 else TINTA
                ax.text(j, i, f'{int(n[i, j]):,}'.replace(',', '.') + f'\n({100 * pct[i, j]:.1f}%)'.replace('.', ','),
                        ha='center', va='center', fontsize=7.5, color=cor)
        ax.set_xticks([0, 1], ['Com\nachado', 'Sem\nachados'], fontsize=7.5)
        ax.set_yticks([0, 1], ['Com\nachado', 'Sem\nachado'] if ax is axs[0][0] else [], fontsize=7.5)
        ax.tick_params(length=0)
        ax.set_xlabel('Previsto', fontsize=7.5)
        ax.set_title(tit)
    axs[0][0].set_ylabel('Real', fontsize=7.5)
    fig.tight_layout(w_pad=0.8)
    salvar(fig, nome)


def fig_matrizes():
    _matrizes('brax', ['Female', 'Male'], ['(a) Feminino', '(b) Masculino'], 'matriz_sexo_brax.pdf')
    _matrizes('chexpert', ['20-39', '40-59', '80+'], ['(a) 20 a 39 anos', '(b) 40 a 59 anos', '(c) 80 anos ou mais'],
              'matriz_idade_chexpert.pdf')


if __name__ == '__main__':
    print('figuras em', FIG)
    for f in (fig_matrizes, fig_mecanismo, fig_cenarios_2, fig_c2_brax, fig_escada, fig_prevalencia, fig_idade_sexo, fig_c1, fig_c2_grupos, fig_c2_escores,
              fig_c2_fairness, fig_sexo_idade, fig_subdiag_brax, fig_subdiag_estratos, fig_misto_geral, fig_misto_grupos,
              fig_hip_sexo_brax, fig_hip_achados, fig_hip_idade, fig_hip_idade_auc, fig_hip_limiar, fig_escada_auc_ece,
              fig_escada_contrastes, fig_e4):
        f()
