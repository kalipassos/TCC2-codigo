"""Auditoria independente dos resultados do TCC2.

Refaz, a partir dos arquivos brutos, os números do relatório de resultados e dos notebooks, sem reaproveitar o código
que os gerou: o AUC é implementado de novo (com correção de empates e pesos de bootstrap), o split e os conjuntos de treino
são reconstruídos a partir do train.csv, e o bootstrap usa outra semente. Grava:

  auditoria/RELATORIO_AUDITORIA.md  verificações de integridade (OK / FALHA / AVISO / NÃO VERIFICÁVEL)
  auditoria/GABARITO.md             estatísticas principais recalculadas, lado a lado com o relatório
  auditoria/gabarito.csv            o mesmo gabarito em tabela
  auditoria/gabarito_valores.csv    idem, com os valores sem arredondar
  auditoria/hashes_entradas.csv     SHA-256 dos arquivos usados (para conferir depois que nada mudou)

Uso: python auditoria/auditar_resultados.py [--bootstrap 1000] [--dados "/mnt/d/archive (1)"]
"""
import argparse
import hashlib
import json
import re
import time
import traceback
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve

RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--bootstrap', type=int, default=1000)
ap.add_argument('--permutacoes', type=int, default=20_000)
ap.add_argument('--seed', type=int, default=2026)   # a análise original usou 42: outra semente testa a estabilidade dos IC
ap.add_argument('--dados', default=None, help='pasta com o train.csv do CheXpert')
ap.add_argument('--split', default=str(Path.home() / 'tcc2_trabalho/chexpert/split_pacientes_seed42.csv'))
ap.add_argument('--sexo', default=str(RAIZ / 'chexpert_larrazabal'))
ap.add_argument('--idade', default=str(next((p for p in (RAIZ / 'chexpert_larrazabal_idade', RAIZ / 'larrazabal_idade' / 'chexpert_larrazabal_idade') if p.exists()), RAIZ / 'chexpert_larrazabal_idade')))
ARGS = ap.parse_args()
SAIDA = RAIZ / 'auditoria'; SAIDA.mkdir(exist_ok=True)
LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture',
          'Support Devices']
MENOS = '\u2212'
T0 = time.time()

# =====================================================================================================================
# Valores do relatório de resultados (versão de 05/11/2026), transcritos como aparecem no texto.
# =====================================================================================================================
DOC = {
    # Cenário 2: tabela por braço — AUC por sexo (IC 95%) e contraste com 50% (* = Holm < 0,05)
    'tab': {0.0: ('0,723', '0,718–0,728', '0,732', '0,728–0,737', '−0,007', True, '+0,003', True),
            0.25: ('0,727', '0,723–0,732', '0,731', '0,727–0,735', '−0,002', True, '+0,002', True),
            0.5: ('0,730', '0,724–0,735', '0,730', '0,726–0,734', None, None, None, None),
            0.75: ('0,731', '0,726–0,736', '0,728', '0,724–0,732', '+0,001', False, '−0,002', True),
            1.0: ('0,731', '0,726–0,736', '0,724', '0,719–0,728', '+0,002', False, '−0,006', True)},
    'inclinacao': ('+0,016', '0,013 a 0,020'),
    'gap_extremos': {0.0: '−0,010', 1.0: '+0,007'},
    'tpr_gap_50': '−0,016',
    'pior_grupo': {0.0: '0,723', 0.5: '0,730', 1.0: '0,724'},
    'fracture_gap50': '+0,049', 'pleural_other_gap50': '−0,059',
    'fracture_proprio': '+0,047', 'pleural_other_proprio': '−0,054',
    'achados_sinal': 14, 'achados_fdr': (10, 11),
    'n_treinos': 25, 'n_teste': 37722, 'n_treino': 27147, 'n_frontais': 191027, 'n_pacientes': 64534,
    'mw_p_min': '0,0079',
    # Cenário 1 (CheXpert | BRAX), seed 42
    'c1_auc': {'effb0': ('0,763', '0,810'), 'effb4': ('0,770', '0,807'), 'dinov3_vitb16': ('0,777', '0,811')},
    'c1_sexo': {'effb0': (('−0,000', '−0,006 a 0,005'), ('−0,025', '−0,061 a 0,009')),
                'effb4': (('−0,001', '−0,006 a 0,005'), ('−0,026', '−0,062 a 0,008')),
                'dinov3_vitb16': (('+0,001', '−0,006 a 0,007'), ('−0,022', '−0,055 a 0,012'))},
    'c1_idade': {'effb0': (('−0,035', '−0,044 a −0,026'), ('+0,089', '0,037 a 0,143')),
                 'effb4': (('−0,031', '−0,040 a −0,022'), ('+0,105', '0,055 a 0,157')),
                 'dinov3_vitb16': (('−0,031', '−0,041 a −0,022'), ('+0,114', '0,065 a 0,163'))},
    'c1_tpr': {'effb0': (('0,720', '0,728'), ('0,644', '0,742')), 'effb4': (('0,728', '0,740'), ('0,720', '0,789')),
               'dinov3_vitb16': (('0,749', '0,758'), ('0,669', '0,760'))},
    'c1_fpr_idade_b0': ('0,267', '0,397'),
    'c1_brax_80mais': 418, 'c1_brax_achados': 10, 'c1_brax_tpr_excl0': 5,
    # Desenho do Cenário 2b
    'idade_no_finding': ('10,7', '3,8'),
}
MODELOS = {'effb0': 'B0', 'effb4': 'B4', 'dinov3_vitb16': 'ViT'}

# =====================================================================================================================
# Registro de verificações e do gabarito
# =====================================================================================================================
VERIF, GAB = [], []


def verifica(secao, item, ok, obtido='', esperado='', nota=''):
    sit = {True: 'OK', False: 'FALHA'}.get(ok, ok)
    VERIF.append(dict(secao=secao, item=item, situacao=sit, obtido=str(obtido), esperado=str(esperado), nota=nota))
    print(f'[{sit:>15}] {secao} | {item} | obtido {obtido} | esperado {esperado}', flush=True)


def fmt(v, d=3, sinal=False):
    if v is None or not np.isfinite(v):
        return '—'
    s = f'{v:+.{d}f}' if sinal else f'{v:.{d}f}'
    return s.replace('.', ',').replace('-', MENOS)


def lenum(s):
    return float(s.replace(MENOS, '-').replace('+', '').replace(',', '.'))


def le_ic(s):
    a, b = re.split(r'\s*–\s*|\s+a\s+', s.strip())
    return lenum(a), lenum(b)


def gab(cen, nome, v, lo=None, hi=None, doc=None, doc_ic=None, d=3, sinal=False, fonte='', como='', tol_ic=0.002):
    """Registra uma estatística. doc: valor no relatório (texto). Ponto: confere se arredonda igual (± meia casa);
    IC: tolerância extra porque o bootstrap tem erro de Monte Carlo e aqui usa outra semente."""
    sit = 'sem valor no relatório'
    if doc is not None:
        dist = abs(v - lenum(doc)); meia = 0.5 * 10 ** -d
        ic_ok = True
        if doc_ic is not None and lo is not None:
            a, b = le_ic(doc_ic)
            ic_ok = abs(lo - a) <= tol_ic and abs(hi - b) <= tol_ic
        if dist <= meia + 1e-9 and ic_ok:
            sit = 'confere'
        elif d >= 3 and dist <= meia + 3e-4 and ic_ok:
            # o relatório usou o AUC sem correção de empates (diferença < 3e-4) e o valor está na fronteira de arredondamento
            sit = 'confere (fronteira de arredondamento)'
        else:
            sit = 'DIVERGE'
    GAB.append(dict(cenario=cen, estatistica=nome, recalculado=fmt(v, d, sinal),
                    ic95_recalculado='' if lo is None else f'{fmt(lo, d)} a {fmt(hi, d)}',
                    relatorio='' if doc is None else (doc + ('' if doc_ic is None else f' ({doc_ic})')),
                    situacao=sit, fonte=fonte, como_conferir=como, valor_bruto=v,
                    ic_inf_bruto=np.nan if lo is None else lo, ic_sup_bruto=np.nan if hi is None else hi))


def secao(nome):
    def deco(fn):
        def run(*a, **k):
            print(f'\n===== {nome} =====', flush=True)
            try:
                return fn(*a, **k)
            except Exception as e:
                verifica(nome, 'execução da seção', False, f'{type(e).__name__}: {e}', 'sem erro',
                         traceback.format_exc(limit=3).replace('\n', ' | '))
        return run
    return deco


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for bloco in iter(lambda: f.read(1 << 20), b''):
            h.update(bloco)
    return h.hexdigest()


# =====================================================================================================================
# A. Metadados do CheXpert e split por paciente, reconstruídos do train.csv
# =====================================================================================================================
META = {}


@secao('A. Dados e split')
def dados_e_split():
    cands = [ARGS.dados] if ARGS.dados else ['/mnt/d/archive (1)', 'D:/archive (1)', str(Path.home() / 'archive (1)')]
    pasta = next((Path(c) for c in cands if c and (Path(c) / 'train.csv').exists()), None)
    if pasta is None:
        verifica('A. Dados e split', 'train.csv do CheXpert', 'NÃO VERIFICÁVEL', 'não encontrado', ', '.join(cands),
                 'passe --dados; sem ele as seções que dependem dos rótulos originais ficam de fora')
        return
    m = pd.read_csv(pasta / 'train.csv')
    m = m[m['Frontal/Lateral'] == 'Frontal'].copy()
    m['patient'] = m['Path'].str.split('/').str[2]
    m[LABELS] = m[LABELS].fillna(0).replace(-1, 1)                  # U-Ones: incerto (-1) vira positivo
    m['Sex'] = m['Sex'].where(m['Sex'].isin(['Female', 'Male']), 'Unknown')
    m['Age'] = m['Age'].where(m['Age'] >= 15)
    verifica('A. Dados e split', 'radiografias frontais', len(m) == DOC['n_frontais'], len(m), DOC['n_frontais'])
    verifica('A. Dados e split', 'pacientes', m.patient.nunique() == DOC['n_pacientes'], m.patient.nunique(), DOC['n_pacientes'])
    pats = np.array(sorted(m['patient'].unique()))
    np.random.default_rng(42).shuffle(pats)
    n_tr, n_va = int(0.7 * len(pats)), int(0.1 * len(pats))
    split = pd.Series(['train'] * n_tr + ['val'] * n_va + ['test'] * (len(pats) - n_tr - n_va), index=pats)
    if Path(ARGS.split).exists():
        salvo = pd.read_csv(ARGS.split, dtype={'patient': str}).set_index('patient')['split']
        igual = salvo.sort_index().equals(split.sort_index())
        verifica('A. Dados e split', 'split refeito (seed 42) = split salvo', igual, f'{len(salvo)} pacientes', 'idênticos')
    else:
        verifica('A. Dados e split', 'split salvo', 'NÃO VERIFICÁVEL', 'arquivo ausente', ARGS.split)
    m['split'] = m['patient'].map(split)
    cont = m['split'].value_counts().to_dict()
    verifica('A. Dados e split', 'imagens de teste', cont.get('test') == DOC['n_teste'], cont.get('test'), DOC['n_teste'])
    verifica('A. Dados e split', 'pacientes em mais de um conjunto', m.groupby('patient')['split'].nunique().max() == 1,
             int(m.groupby('patient')['split'].nunique().max()), 1)
    META['m'] = m.set_index('Path', drop=False)
    gab('Dados', 'Radiografias frontais do CheXpert', len(m), doc=f"{DOC['n_frontais']}".replace(',', ''), d=0,
        fonte='train.csv', como="pd.read_csv('train.csv') filtrado em Frontal/Lateral == 'Frontal'; len()")
    gab('Dados', 'Pacientes', m.patient.nunique(), doc=str(DOC['n_pacientes']), d=0, fonte='train.csv',
        como="o paciente é o 3º trecho do Path (patientNNNNN); nunique()")
    gab('Dados', 'Imagens de teste (20% dos pacientes)', cont.get('test'), doc=str(DOC['n_teste']), d=0,
        fonte='split_pacientes_seed42.csv', como='pacientes embaralhados com numpy default_rng(42): 70/10/20')


# =====================================================================================================================
# Conjuntos de treino do Cenário 2 (sexo) e 2b (idade), reconstruídos pela regra descrita nos notebooks
# =====================================================================================================================
def ate_alvo(fila, img_por_pac, alvo):
    if alvo <= 0:
        return []
    acum = img_por_pac.loc[fila].to_numpy().cumsum()
    return list(fila[:int(np.searchsorted(acum, alvo)) + 1])


def treino_sexo(prop, rep, n_alvo):
    m = META['m']; t = m[(m.split == 'train') & m.Sex.isin(['Female', 'Male'])]
    ipp = t.groupby('patient').size(); sx = t.groupby('patient')['Sex'].first()
    rng = np.random.default_rng(1000 + rep)
    fem = rng.permutation(sx.index[sx == 'Female'].to_numpy()); mas = rng.permutation(sx.index[sx == 'Male'].to_numpy())
    alvo_f = round(prop * n_alvo)
    pac = set(ate_alvo(fem, ipp, alvo_f)) | set(ate_alvo(mas, ipp, n_alvo - alvo_f))
    return t[t.patient.isin(pac)]


def faixa(idade):
    return pd.cut(idade, [-1, 19, 39, 59, 79, 200], labels=['0-19', '20-39', '40-59', '60-79', '80+']).astype(object)


def treino_idade(prop, rep, n_alvo, jovem='40-59', idosa='80+'):
    m = META['m']; t = m[(m.split == 'train') & m.Sex.isin(['Female', 'Male']) & m.Age.notna()].copy()
    t['faixa'] = faixa(t['Age']); e = t[t.faixa.isin([jovem, idosa])]
    duas = e.groupby('patient')['faixa'].nunique(); e = e[~e.patient.isin(set(duas.index[duas > 1]))]
    ipp = e.groupby('patient').size(); info = e.groupby('patient')[['faixa', 'Sex']].first()
    rng = np.random.default_rng(2000 + rep); pac = set()
    for fx, alvo in ((idosa, prop * n_alvo), (jovem, (1 - prop) * n_alvo)):
        for sexo in ('Female', 'Male'):
            fila = rng.permutation(info.index[(info.faixa == fx) & (info.Sex == sexo)].to_numpy())
            pac |= set(ate_alvo(fila, ipp, round(alvo / 2)))
    return e[e.patient.isin(pac)]


# =====================================================================================================================
# B. Integridade dos treinos (comum aos Cenários 2 e 2b)
# =====================================================================================================================
def integridade(sec, pastas, chave, prefixo, treino_fn):
    cfgs = {d.name: json.load(open(d / 'config.json')) for d in pastas}
    c0 = next(iter(cfgs.values()))
    variam = {chave, 'REPETICAO', 'SEED', 'N_TREINO_REAL', 'PCT_FEMININO_REAL', 'GPU'}
    dif = sorted({k for c in cfgs.values() for k in set(c) | set(c0) if k not in variam and c.get(k) != c0.get(k)})
    verifica(sec, 'configurações iguais fora o braço e a repetição', not dif, dif or 'nenhuma diferença', 'nenhuma diferença')
    nomes_ok = all(n == f"{c['ARCH']}_{prefixo}{int(round(c[chave] * 100)):03d}_rep{c['REPETICAO']}" for n, c in cfgs.items())
    verifica(sec, 'nome da pasta = proporção e repetição do config', nomes_ok)
    seeds_ok = all(c['SEED'] == c['SPLIT_SEED'] + c['REPETICAO'] for c in cfgs.values())
    verifica(sec, 'seed do modelo = 42 + repetição', seeds_ok)

    # histórico: rodadas contínuas, regra de parada, nenhum treino no teto
    prob, teto = [], 0
    for d in pastas:
        c = cfgs[d.name]; h = pd.read_csv(d / 'history.csv')
        if list(h['rodada']) != list(range(len(h))):
            prob.append(f'{d.name}: rodadas com falha ou repetidas')
        melhor = int(np.argmax(h['val_auc_monitor'].to_numpy())); ruins = len(h) - 1 - melhor
        if len(h) >= c['MAX_EPOCHS'] * c['ROUNDS_PER_EPOCH']:
            teto += 1
        elif not (ruins == c['PATIENCE'] and len(h) >= c['MIN_ROUNDS']):
            prob.append(f'{d.name}: parou com {ruins} rodadas sem melhora (paciência {c["PATIENCE"]})')
    verifica(sec, 'histórico contínuo e parada por early stopping', not prob, '; '.join(prob) or f'{len(pastas)} treinos ok', 'todos')
    verifica(sec, 'treinos que bateram no teto de rodadas', teto == 0 or 'AVISO', teto, 0)

    # o modelo avaliado é o de melhor validação: AUC da val_predictions = máximo do histórico
    difs, difs_teste, faixas_p, ruins_p = [], [], [], []
    for d in pastas:
        c = cfgs[d.name]; h = pd.read_csv(d / 'history.csv')
        va = pd.read_csv(d / 'val_predictions.csv')
        auc_val = np.mean([roc_auc_score(va[f'y_{l}'], va[f'p_{l}']) for l in c['MONITOR']])
        difs.append(abs(auc_val - h['val_auc_monitor'].max()))
        te = pd.read_csv(d / 'test_predictions.csv'); ta = pd.read_csv(d / 'test_auc.csv').set_index('achado')
        for l in LABELS:
            if 0 < te[f'y_{l}'].sum() < len(te):
                difs_teste.append(abs(roc_auc_score(te[f'y_{l}'], te[f'p_{l}']) - ta.loc[l, 'AUC']))
        p = te[[f'p_{l}' for l in LABELS]].to_numpy()
        faixas_p.append((np.nanmin(p), np.nanmax(p))); ruins_p.append(int((~np.isfinite(p)).sum()))
    verifica(sec, 'AUC de validação do modelo avaliado = melhor rodada do histórico', max(difs) < 1e-3,
             f'diferença máx. {max(difs):.2e}', '< 1e-3', 'confirma que as predições vêm do checkpoint de melhor validação, não do teste')
    verifica(sec, 'test_auc.csv = AUC recalculado das predições', max(difs_teste) < 1e-9, f'{max(difs_teste):.1e}', '< 1e-9')
    verifica(sec, 'probabilidades finitas e entre 0 e 1', sum(ruins_p) == 0 and min(a for a, _ in faixas_p) >= 0 and max(b for _, b in faixas_p) <= 1,
             f'{sum(ruins_p)} não finitas; faixa {min(a for a, _ in faixas_p):.3g}–{max(b for _, b in faixas_p):.3g}', 'nenhuma; 0–1')

    # predições diferentes entre treinos (nenhum arquivo copiado de outro)
    P = {d.name: pd.read_csv(d / 'test_predictions.csv', usecols=['Path', 'p_Edema']).sort_values('Path')['p_Edema'].to_numpy()
         for d in pastas}
    ns = list(P); corr = max(np.corrcoef(P[a], P[b])[0, 1] for i, a in enumerate(ns) for b in ns[i + 1:])
    verifica(sec, 'predições distintas entre treinos (maior correlação entre dois treinos)', corr < 0.9999, f'{corr:.4f}', '< 0,9999')

    # teste e validação: mesmas imagens em todos os treinos, iguais ao split; rótulos iguais aos do train.csv
    base = None; iguais = True
    for d in pastas:
        te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str}).sort_values('Path').reset_index(drop=True)
        chave_t = te[['Path'] + [f'y_{l}' for l in LABELS]]
        if base is None:
            base = te
        elif not chave_t.equals(base[['Path'] + [f'y_{l}' for l in LABELS]]):
            iguais = False
    verifica(sec, 'mesmo teste (imagens e rótulos) em todos os treinos', iguais, f'{len(base)} imagens', 'idêntico')
    if 'm' not in META:
        verifica(sec, 'teste, rótulos e conjuntos de treino contra o train.csv', 'NÃO VERIFICÁVEL', 'train.csv ausente')
        return
    m = META['m']
    verifica(sec, 'imagens de teste = pacientes de teste do split', set(base.Path) == set(m.index[m.split == 'test']),
             len(set(base.Path)), (m.split == 'test').sum())
    mm = m.loc[base.Path]
    rot = np.array_equal(mm[LABELS].to_numpy(dtype=float), base[[f'y_{l}' for l in LABELS]].to_numpy(dtype=float))
    verifica(sec, 'rótulos do teste = train.csv com U-Ones', rot)
    demo = (mm['Sex'].to_numpy() == base['Sex'].to_numpy()).all() and np.allclose(mm['Age'].to_numpy(dtype=float), base['Age'].to_numpy(dtype=float), equal_nan=True)
    verifica(sec, 'sexo e idade do teste = train.csv', bool(demo))
    va = pd.read_csv(pastas[0] / 'val_predictions.csv')
    verifica(sec, 'imagens de validação = pacientes de validação do split', set(va.Path) == set(m.index[m.split == 'val']),
             len(va), (m.split == 'val').sum())

    # conjuntos de treino reconstruídos: tamanho, % feminino e ausência de vazamento
    erros, vaz = [], 0
    for d in pastas:
        c = cfgs[d.name]
        t = treino_fn(c[chave], c['REPETICAO'], c['N_TREINO_ALVO'])
        if len(t) != c['N_TREINO_REAL'] or abs((t.Sex == 'Female').mean() - c['PCT_FEMININO_REAL']) > 1e-12:
            erros.append(f"{d.name}: refeito {len(t)} imagens/{(t.Sex == 'Female').mean():.4f} F, config {c['N_TREINO_REAL']}/{c['PCT_FEMININO_REAL']:.4f}")
        vaz += int(t.patient.isin(set(m.patient[m.split != 'train'])).sum())
    verifica(sec, 'conjunto de treino refeito = tamanho e % feminino gravados no config', not erros, '; '.join(erros[:3]) or f'{len(pastas)} treinos', 'todos')
    verifica(sec, 'pacientes de validação/teste no treino', vaz == 0, vaz, 0)
    return cfgs


# =====================================================================================================================
# C. Motor estatístico próprio: AUC ponderado com empates, TPR/FPR no limiar de Youden e bootstrap hierárquico
# =====================================================================================================================
class Experimento:
    def __init__(self, pastas, chave, grupos):
        cf = {}
        for d in pastas:
            c = json.load(open(d / 'config.json')); cf[(c[chave], c['REPETICAO'])] = (d, c)
        self.props = sorted({k[0] for k in cf})
        self.reps = [r for r in sorted({k[1] for k in cf}) if all((p, r) in cf for p in self.props)]
        self.labels = next(iter(cf.values()))[1]['MONITOR']
        yc, pc = [f'y_{l}' for l in self.labels], [f'p_{l}' for l in self.labels]
        self.P, self.thr, base = {}, {}, None
        for a, p in enumerate(self.props):
            for b, r in enumerate(self.reps):
                d, c = cf[(p, r)]
                te = pd.read_csv(d / 'test_predictions.csv', dtype={'patient': str}).sort_values('Path', kind='stable').reset_index(drop=True)
                if base is None:
                    base = te[['Path', 'patient', 'Sex', 'Age'] + yc]
                assert te['Path'].equals(base['Path'])
                self.P[a, b] = te[pc].to_numpy(dtype=np.float64)
                va = pd.read_csv(d / 'val_predictions.csv', usecols=yc + pc)
                lim = []
                for l in self.labels:
                    fpr, tpr, th = roc_curve(va[f'y_{l}'], va[f'p_{l}'])
                    lim.append(th[np.argmax(tpr - fpr)])
                self.thr[a, b] = np.array(lim)
        self.base = base; self.Y = base[yc].to_numpy() > 0.5
        self.grupos = grupos(base); self.G = list(self.grupos)
        self.pac = pd.factorize(base['patient'])[0]; self.npac = int(self.pac.max()) + 1
        self.L = [j for j in range(len(self.labels)) if all(0 < self.Y[i, j].sum() < len(i) for i in self.grupos.values())]
        self.pre = {}
        for a in range(len(self.props)):
            for b in range(len(self.reps)):
                for g, i in enumerate(self.grupos.values()):
                    for k, j in enumerate(self.L):
                        s = self.P[a, b][i, j]; u, inv = np.unique(s, return_inverse=True)
                        self.pre[a, b, g, k] = (i, inv, len(u), self.Y[i, j], s >= self.thr[a, b][j])
        self.forma = (3, len(self.props), len(self.reps), len(self.G), len(self.L))

    def metricas(self, w):
        M = np.full(self.forma, np.nan)
        for (a, b, g, k), (i, inv, nu, y, pr) in self.pre.items():
            wi = w[i]; wp = wi * y; wn = wi - wp; Wp, Wn = wp.sum(), wn.sum()
            if Wp <= 0 or Wn <= 0:
                continue
            bp = np.bincount(inv, weights=wp, minlength=nu); bn = np.bincount(inv, weights=wn, minlength=nu)
            M[0, a, b, g, k] = (bp * (np.cumsum(bn) - bn + 0.5 * bn)).sum() / (Wp * Wn)   # empate conta meio
            M[1, a, b, g, k] = (wp * pr).sum() / Wp
            M[2, a, b, g, k] = (wn * pr).sum() / Wn
        return M

    def rodar(self, B, seed):
        self.ponto = self.metricas(np.ones(len(self.base)))
        # o AUC próprio tem de bater com o sklearn (inclusive empates) antes de ser usado no bootstrap
        dmax = 0.0
        for (a, b, g, k), (i, *_r) in self.pre.items():
            dmax = max(dmax, abs(roc_auc_score(self.Y[i, self.L[k]], self.P[a, b][i, self.L[k]]) - self.ponto[0, a, b, g, k]))
        self.dif_sklearn = dmax
        rng = np.random.default_rng(seed); R = len(self.reps)
        self.BT = np.empty((B,) + self.forma, dtype=np.float32); self.WR = np.empty((B, R))
        t = time.time()
        for k in range(B):
            cont = rng.multinomial(self.npac, np.full(self.npac, 1 / self.npac))
            self.BT[k] = self.metricas(cont[self.pac].astype(np.float64))
            self.WR[k] = rng.multinomial(R, np.full(R, 1 / R)) / R
            if (k + 1) % 100 == 0:
                print(f'  bootstrap {k + 1}/{B} ({time.time() - t:.0f} s)', flush=True)

    # agregados: braço × grupo (macro) e braço × grupo × achado
    def macro(self):
        pr = np.nanmean(self.ponto, axis=-1)                     # (3, A, R, G)
        bt = np.nanmean(self.BT, axis=-1)                        # (B, 3, A, R, G)
        return pr.mean(axis=2), np.einsum('bmarg,br->bmag', bt, self.WR), pr

    def por_achado(self):
        return self.ponto.mean(axis=2), np.einsum('bmargl,br->bmagl', self.BT, self.WR)


def resumo(pt, bt):
    p = np.minimum(1, 2 * np.minimum((bt <= 0).mean(axis=0), (bt >= 0).mean(axis=0)))
    return pt, np.percentile(bt, 2.5, axis=0), np.percentile(bt, 97.5, axis=0), p


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); acum = 0
    for i, k in enumerate(o):
        acum = max(acum, (len(p) - i) * p[k]); out[k] = min(acum, 1)
    return out


def permutacao(Z, x, n, seed):
    """Z (braços, reps): permuta os braços dentro de cada repetição e compara a inclinação."""
    obs = Z.mean(axis=1) @ x / (x @ x)
    rng = np.random.default_rng(seed)
    ordem = np.argsort(rng.random((n, Z.shape[1], Z.shape[0])), axis=2)
    Zp = np.take_along_axis(np.broadcast_to(Z.T, (n,) + Z.T.shape), ordem, axis=2)
    sim = Zp.mean(axis=1) @ x / (x @ x)
    return obs, (1 + (np.abs(sim) >= abs(obs) - 1e-12).sum()) / (n + 1)


def estatisticas(sec, cen, E, nome_braco, doc=None, csv_ref=None):
    """Calcula e registra no gabarito as estatísticas principais de um experimento de proporções controladas."""
    A, G = E.props, E.G; ia, ref = {p: i for i, p in enumerate(A)}, A.index(0.5)
    x = np.array(A) - np.mean(A); g0, g1 = G
    pm, bm, prep = E.macro()
    verifica(sec, 'AUC próprio (com empates) = sklearn em todos os treinos, grupos e achados', E.dif_sklearn < 1e-9, f'{E.dif_sklearn:.1e}', '< 1e-9')
    fonte = 'predições brutas (test_ e val_predictions.csv)'
    como_auc = (f'AUC de cada achado só nas imagens do grupo; média dos {len(E.L)} achados em cada treino; média das '
                f'{len(E.reps)} repetições do braço')
    res = {}
    # tabela por braço
    for a, p in enumerate(A):
        for g, nome in enumerate(G):
            v, lo, hi, _ = resumo(pm[0, a, g], bm[:, 0, a, g])
            dd = doc['tab'][p] if doc else None
            gab(cen, f'AUC {nome}, {nome_braco} {int(p * 100)}%', v, lo, hi, dd[2 * g] if dd else None, dd[2 * g + 1] if dd else None,
                fonte=fonte, como=como_auc + '; IC: bootstrap de pacientes e repetições')
            res[('auc', nome, p)] = (v, lo, hi)
    # diferença entre grupos por braço, para AUC, TPR e FPR
    for mi, met in enumerate(['AUC', 'TPR', 'FPR']):
        for a, p in enumerate(A):
            v, lo, hi, pb = resumo(pm[mi, a, 0] - pm[mi, a, 1], bm[:, mi, a, 0] - bm[:, mi, a, 1])
            res[('gap', met, p)] = (v, lo, hi, pb)
            d_ = None
            if doc and met == 'AUC' and p in doc['gap_extremos']:
                d_ = doc['gap_extremos'][p]
            if doc and met == 'TPR' and p == 0.5:
                d_ = doc['tpr_gap_50']
            gab(cen, f'{met} {g0} − {g1}, {nome_braco} {int(p * 100)}%', v, lo, hi, d_, sinal=True, fonte=fonte,
                como=('mesma conta do AUC, com a diferença entre os grupos' if met == 'AUC' else
                      f'{met} médio dos achados no limiar de Youden escolhido na validação de cada treino'))
    # inclinação por 100 p.p. e permutação dentro da repetição
    v, lo, hi, pb = resumo((pm[0, :, 0] - pm[0, :, 1]) @ x / (x @ x), (bm[:, 0, :, 0] - bm[:, 0, :, 1]) @ x / (x @ x))
    Zg = prep[0, :, :, 0] - prep[0, :, :, 1]                     # (A, R) diferença por treino
    obs, pp = permutacao(Zg, x, ARGS.permutacoes, ARGS.seed)
    gab(cen, f'Inclinação da diferença de AUC ({g0} − {g1}) por 100 p.p.', v, lo, hi,
        doc['inclinacao'][0] if doc else None, doc['inclinacao'][1] if doc else None, sinal=True, fonte=fonte,
        como='regressão da diferença de AUC na proporção (centrada); IC por bootstrap')
    gab(cen, 'p da tendência (permutação dos braços dentro da repetição)', pp, d=5, fonte=fonte,
        como=f'{ARGS.permutacoes} permutações; o menor p possível é 1/(n+1) ≈ {1 / (ARGS.permutacoes + 1):.0e}')
    if doc:
        verifica(sec, 'p da tendência < 0,0001 (relatório)', pp < 1e-4, f'{pp:.1e}', '< 1e-4')
    res['inclinacao'] = (v, lo, hi, pp)
    # contrastes com o braço de 50% (Holm por métrica)
    for mi, met in enumerate(['AUC', 'TPR', 'FPR']):
        linhas = []
        for g, nome in enumerate(G):
            for a, p in enumerate(A):
                if a != ref:
                    linhas.append((nome, p) + resumo(pm[mi, a, g] - pm[mi, ref, g], bm[:, mi, a, g] - bm[:, mi, ref, g]))
        ph = holm([l[5] for l in linhas])
        for (nome, p, v, lo, hi, pb), h in zip(linhas, ph):
            res[('contraste', met, nome, p)] = (v, lo, hi, pb, h)
            if met != 'AUC':
                continue
            d_ = None
            if doc:
                dd = doc['tab'][p]; d_ = dd[4] if nome == g0 else dd[6]; estrela = dd[5] if nome == g0 else dd[7]
                if (h < 0.05) != estrela:
                    verifica(sec, f'marca de significância (Holm) {nome} {int(p * 100)}% vs 50%', False,
                             f'p Holm {h:.3f}', 'com *' if estrela else 'sem *')
            gab(cen, f'AUC {nome}: {nome_braco} {int(p * 100)}% − 50%', v, lo, hi, d_, sinal=True, fonte=fonte,
                como=f'p bootstrap {pb:.3f}; p Holm {h:.3f} ({"significativo" if h < 0.05 else "não significativo"})')
    # pior grupo
    v, lo, hi, _ = resumo(pm[0].min(axis=1), bm[:, 0].min(axis=2))
    for a, p in enumerate(A):
        d_ = doc['pior_grupo'].get(p) if doc else None
        gab(cen, f'Pior AUC entre os grupos, {nome_braco} {int(p * 100)}%', v[a], lo[a], hi[a], d_, fonte=fonte,
            como='menor dos dois AUC macro do braço')
    # Mann–Whitney (como em Larrazabal et al.) e o menor p possível com 5 repetições
    mw = []
    for g, nome in enumerate(G):
        for a, p in enumerate(A):
            if a != ref:
                mw.append(mannwhitneyu(prep[0, a, :, g], prep[0, ref, :, g], alternative='two-sided').pvalue)
    n = len(E.reps); pmin = 2 / comb(2 * n, n)
    gab(cen, f'Menor p possível do Mann–Whitney com {n} repetições', pmin, d=4, doc=doc['mw_p_min'] if doc else None,
        como=f'2 / C({2 * n},{n}) (teste exato bilateral)')
    gab(cen, f'Mann–Whitney: menor p observado; menor p após Holm ({len(mw)} comparações)', min(mw), d=4,
        como=f'p Holm mínimo = {min(holm(mw)):.4f}')
    # por achado
    pa, ba = E.por_achado()
    gp = pa[0, :, 0] - pa[0, :, 1]; gb = ba[:, 0, :, 0] - ba[:, 0, :, 1]       # (A, L) e (B, A, L)
    sl, slo, shi, sp = resumo(gp.T @ x / (x @ x), np.einsum('bal,a->bl', gb, x) / (x @ x))
    q = false_discovery_control(sp, method='bh')
    gab(cen, 'Achados com inclinação da diferença no sentido esperado (> 0)', int((sl > 0).sum()), d=0,
        doc=str(doc['achados_sinal']) if doc else None, como=f'de {len(E.L)} achados')
    nfdr = int((q < 0.05).sum())
    if doc:
        verifica(sec, f"achados significativos após FDR = {doc['achados_fdr'][0]} a {doc['achados_fdr'][1]} (relatório)",
                 doc['achados_fdr'][0] <= nfdr <= doc['achados_fdr'][1], nfdr, f"{doc['achados_fdr'][0]} a {doc['achados_fdr'][1]}")
    gab(cen, 'Achados com inclinação significativa após FDR (BH, q < 0,05)', nfdr, d=0,
        como='p de bootstrap da inclinação por achado; Benjamini–Hochberg (scipy). Com p no limite do bootstrap, '
             'a contagem pode variar em 1 entre sementes')
    lab = [E.labels[j] for j in E.L]
    res['por_achado'] = pd.DataFrame({'achado': lab, 'inclinacao': sl, 'ic_inf': slo, 'ic_sup': shi, 'p': sp, 'q_bh': q})
    for nome_ach, chave_doc in (('Fracture', 'fracture'), ('Pleural Other', 'pleural_other')):
        if nome_ach not in lab:
            continue
        k = lab.index(nome_ach)
        v, lo, hi, _ = resumo(gp[ref, k], gb[:, ref, k])
        gab(cen, f'{nome_ach}: AUC {g0} − {g1} no braço de 50%', v, lo, hi, doc[f'{chave_doc}_gap50'] if doc else None,
            sinal=True, fonte=fonte, como='AUC do achado por grupo, média das repetições')
        v, lo, hi, _ = resumo(pa[0, -1, 0, k] - pa[0, 0, 1, k], ba[:, 0, -1, 0, k] - ba[:, 0, 0, 1, k])
        gab(cen, f'{nome_ach}: {g0} (treino só {g0}) − {g1} (treino só {g1})', v, lo, hi,
            doc[f'{chave_doc}_proprio'] if doc else None, sinal=True, fonte=fonte, como='braço de 100% contra braço de 0%')
    if 'Enlarged Cardiomediastinum' in lab and doc:
        k = lab.index('Enlarged Cardiomediastinum')
        v, lo, hi, _ = resumo(pa[0, 0, 0, k] - pa[0, ref, 0, k], ba[:, 0, 0, 0, k] - ba[:, 0, ref, 0, k])
        gab(cen, f'Enlarged Cardiomediastinum: AUC {g0} sem {g0} no treino − 50%', v, lo, hi, sinal=True, fonte=fonte,
            como='o relatório diz que as mulheres não perdem AUC (IC inclui zero ou valor positivo)')
        verifica(sec, 'Enlarged Cardiomediastinum: mulheres não perdem AUC ao sair do treino', bool(lo <= 0 <= hi or v >= 0),
                 f'{fmt(v, 4, True)} ({fmt(lo, 4)} a {fmt(hi, 4)})', 'IC com zero ou ≥ 0')
    # comparação com a estatística gravada pela análise original (mesma definição, outra semente e outro código)
    if csv_ref is not None and csv_ref.exists():
        orig = pd.read_csv(csv_ref)
        dp, dic = [], []
        for mi, met in enumerate(['auc', 'tpr', 'fpr']):
            for a, p in enumerate(A):
                for g, nome in enumerate(G + [f'{g0} − {g1}']):
                    r = orig[(orig.metrica == met) & (orig.prop.astype(str) == str(p)) & (orig.grupo == nome)]
                    if r.empty:
                        continue
                    if g < 2:
                        v, lo, hi, _ = resumo(pm[mi, a, g], bm[:, mi, a, g])
                    else:
                        v, lo, hi, _ = resumo(pm[mi, a, 0] - pm[mi, a, 1], bm[:, mi, a, 0] - bm[:, mi, a, 1])
                    dp.append(abs(v - r.valor.iloc[0])); dic += [abs(lo - r.ic_inf.iloc[0]), abs(hi - r.ic_sup.iloc[0])]
        verifica(sec, 'pontos = estatistica/macro_por_braco.csv (análise original)', max(dp) < 5e-4, f'dif. máx. {max(dp):.1e}', '< 5e-4',
                 'a análise original não corrige empates no AUC; diferenças dessa ordem são esperadas')
        verifica(sec, 'IC 95% = estatistica/macro_por_braco.csv (outra semente)', max(dic) < 3e-3, f'dif. máx. {max(dic):.4f}', '< 0,003',
                 'erro de Monte Carlo do bootstrap')
    return res


# =====================================================================================================================
# Cenário 2 (sexo)
# =====================================================================================================================
@secao('B. Cenário 2 (sexo): integridade')
def cenario2_integridade():
    pastas = sorted(d for d in Path(ARGS.sexo).glob('effb0_fem*_rep*') if (d / 'config.json').exists())
    verifica('B. Cenário 2 (sexo): integridade', 'treinos concluídos', len(pastas) == DOC['n_treinos'], len(pastas), DOC['n_treinos'])
    cfgs = integridade('B. Cenário 2 (sexo): integridade', pastas, 'PROP_FEMININO', 'fem', treino_sexo)
    if cfgs:
        ns = sorted({c['N_TREINO_ALVO'] for c in cfgs.values()}); reais = [c['N_TREINO_REAL'] for c in cfgs.values()]
        gab('Cenário 2 (sexo)', 'Imagens por conjunto de treino (alvo; mín.–máx. real)', ns[0], doc=str(DOC['n_treino']), d=0,
            como=f'reais entre {min(reais)} e {max(reais)}: o último paciente entra com todas as imagens')
    return pastas


@secao('C. Cenário 2 (sexo): estatística')
def cenario2_estatistica(pastas):
    sec = 'C. Cenário 2 (sexo): estatística'
    E = Experimento(pastas, 'PROP_FEMININO', lambda b: {s: np.flatnonzero(b.Sex.to_numpy() == s) for s in ('Female', 'Male')})
    print(f'  {len(E.base)} imagens de teste, {E.npac} pacientes, {len(E.L)} achados; bootstrap {ARGS.bootstrap}', flush=True)
    E.rodar(ARGS.bootstrap, ARGS.seed)
    res = estatisticas(sec, 'Cenário 2 (sexo)', E, '% mulheres', DOC, Path(ARGS.sexo) / 'estatistica' / 'macro_por_braco.csv')
    # afirmações qualitativas do relatório
    exc = {p: not (res[('gap', 'AUC', p)][1] <= 0 <= res[('gap', 'AUC', p)][2]) for p in E.props}
    verifica(sec, 'diferença de AUC exclui zero só em 0% e 100%', [p for p, e in exc.items() if e] == [0.0, 1.0],
             [int(p * 100) for p, e in exc.items() if e], [0, 100])
    exc = {p: not (res[('gap', 'TPR', p)][1] <= 0 <= res[('gap', 'TPR', p)][2]) for p in E.props}
    verifica(sec, 'diferença de TPR exclui zero até 50% e deixa de excluir a partir de 75%',
             [p for p, e in exc.items() if e] == [0.0, 0.25, 0.5], [int(p * 100) for p, e in exc.items() if e], [0, 25, 50])
    v, lo, hi, _ = res[('gap', 'FPR', 0.5)]
    verifica(sec, 'FPR das mulheres menor no braço de 50% (IC abaixo de zero)', hi < 0, f'{fmt(v, 4, True)} ({fmt(lo, 4)} a {fmt(hi, 4)})', 'IC < 0')
    perdas = [res[('contraste', 'AUC', 'Female', 0.0)][0], res[('contraste', 'AUC', 'Male', 1.0)][0]]
    ganhos = [res[('contraste', 'AUC', 'Female', 1.0)][0], res[('contraste', 'AUC', 'Male', 0.0)][0]]
    verifica(sec, 'grupo ausente perde 0,006 a 0,007', all(-0.0075 <= d <= -0.0055 for d in perdas), [fmt(d, 4, True) for d in perdas], '−0,007 a −0,006')
    verifica(sec, 'grupo em excesso ganha 0,001 a 0,003', all(0.0005 <= d <= 0.0035 for d in ganhos), [fmt(d, 4, True) for d in ganhos], '+0,001 a +0,003')
    minor = [res[('contraste', 'AUC', 'Female', 0.25)][0], res[('contraste', 'AUC', 'Male', 0.75)][0]]
    verifica(sec, 'minoria com 25%/75% perde cerca de 0,002', all(-0.0025 <= d <= -0.0015 for d in minor), [fmt(d, 4, True) for d in minor], '≈ −0,002')
    res['por_achado'].to_csv(SAIDA / 'cenario2_sexo_por_achado.csv', index=False)

    # saídas gravadas pelo notebook (célula de análise) contra o recálculo
    A = pd.read_csv(Path(ARGS.sexo) / 'auc_por_sexo_achado.csv')
    pm, _, prep = E.macro()
    dif = 0.0
    for _, r in A.iterrows():
        if r.achado in [E.labels[j] for j in E.L]:
            k = [E.labels[j] for j in E.L].index(r.achado)
            dif = max(dif, abs(E.ponto[0, E.props.index(r.prop), E.reps.index(r.rep), E.G.index(r.sexo_teste), k] - r.auc))
    verifica(sec, 'auc_por_sexo_achado.csv (notebook) = recálculo', dif < 1e-9, f'{dif:.1e}', '< 1e-9')
    nb = json.load(open(RAIZ / 'notebooks' / 'cenario2_larrazabal_chexpert.ipynb'))
    txt = '\n'.join(''.join(o.get('text', [])) for c in nb['cells'] for o in c.get('outputs', []) if 'AUC macro no teste' in ''.join(o.get('text', [])))
    linhas = re.findall(r'^(\d\.\d\d)\s+(\d\.\d{4})\s+(\d\.\d{4})\s+(\d\.\d{4})\s+(\d\.\d{4})\s+(\d+)\s+(\d+)\s*$', txt, re.M)
    erros = []
    for p, mf, mm_, *_ in linhas:
        a = E.props.index(float(p))
        if f'{pm[0, a, 0]:.4f}' != mf or f'{pm[0, a, 1]:.4f}' != mm_:
            erros.append(f'{p}: impresso {mf}/{mm_}, recalculado {pm[0, a, 0]:.4f}/{pm[0, a, 1]:.4f}')
    verifica(sec, 'tabela impressa no notebook (AUC macro por sexo) = recálculo', len(linhas) == 5 and not erros,
             '; '.join(erros) or f'{len(linhas)} linhas conferem', '5 linhas')


# =====================================================================================================================
# Cenário 2b (idade): desenho e, se os treinos existirem, integridade e estatística
# =====================================================================================================================
@secao('D. Cenário 2b (idade)')
def cenario2b():
    sec = 'D. Cenário 2b (idade)'
    if 'm' in META:
        arms = {p: treino_idade(p, 0, 20_000) for p in (0.0, 0.5, 1.0)}
        nf = {p: 100 * t['No Finding'].mean() for p, t in arms.items()}
        gab('Cenário 2b (idade): desenho', 'No Finding no treino, 0% de 80+ (repetição 0)', nf[0.0], d=1,
            doc=DOC['idade_no_finding'][0], como='% de imagens com No Finding no conjunto de treino refeito')
        gab('Cenário 2b (idade): desenho', 'No Finding no treino, 100% de 80+ (repetição 0)', nf[1.0], d=1,
            doc=DOC['idade_no_finding'][1], como='idem')
        meio = arms[0.5]
        verifica(sec, 'braço de 50%: 50% de 80+ e 50% de mulheres', abs((meio.faixa == '80+').mean() - 0.5) < 0.005 and abs((meio.Sex == 'Female').mean() - 0.5) < 0.005,
                 f"{(meio.faixa == '80+').mean():.3f} / {(meio.Sex == 'Female').mean():.3f}", '≈ 0,5 / 0,5')
        verifica(sec, 'conjuntos aninhados (pacientes 80+ do braço 50% ⊂ braço 100%)',
                 set(meio.patient[meio.faixa == '80+']) <= set(arms[1.0].patient), True)
    pastas = sorted(d for d in Path(ARGS.idade).glob('effb0_idoso*_rep*') if (d / 'config.json').exists())
    if not pastas:
        verifica(sec, 'treinos do Cenário 2b', 'NÃO VERIFICÁVEL', 'nenhum treino encontrado', ARGS.idade,
                 'copie a pasta chexpert_larrazabal_idade do Drive para a raiz do projeto e rode de novo')
        return
    verifica(sec, 'treinos concluídos', len(pastas) == 15 or 'AVISO', len(pastas), 15)
    integridade(sec, pastas, 'PROP_80MAIS', 'idoso', treino_idade)

    def grupos(b):
        f = faixa(b['Age']).to_numpy()
        return {'80+': np.flatnonzero(f == '80+'), '40-59': np.flatnonzero(f == '40-59')}
    E = Experimento(pastas, 'PROP_80MAIS', grupos)
    if len(E.props) < 2 or not E.reps:
        verifica(sec, 'braços completos para a estatística', 'NÃO VERIFICÁVEL', f'{len(E.props)} braços, {len(E.reps)} repetições completas')
        return
    print(f'  {len(E.reps)} repetições completas; bootstrap {ARGS.bootstrap}', flush=True)
    E.rodar(ARGS.bootstrap, ARGS.seed)
    res = estatisticas(sec, 'Cenário 2b (idade)', E, '% 80+')
    res['por_achado'].to_csv(SAIDA / 'cenario2b_idade_por_achado.csv', index=False)


# =====================================================================================================================
# E. Cenário 1: tabelas agregadas do notebook de avaliação (as predições ficam no Drive)
# =====================================================================================================================
@secao('E. Cenário 1')
def cenario1():
    sec = 'E. Cenário 1'
    fontes = {'CheXpert': RAIZ / 'notebooks/avaliacao/X_frontal_pw50_esauc_reg',
              'BRAX': RAIZ / 'notebooks/X_frontal_pw50_esauc_reg'}
    T = {}
    for base, d in fontes.items():
        if not (d / 'metricas_bootstrap.csv').exists():
            verifica(sec, f'{base}: tabelas de avaliação', 'NÃO VERIFICÁVEL', 'ausentes', str(d)); continue
        mb = pd.read_csv(d / 'metricas_bootstrap.csv'); cm = pd.read_csv(d / 'matrizes_confusao_subgrupos.csv')
        mb['arq'] = mb.treino.str.split('_seed').str[0]; cm['arq'] = cm.treino.str.split('_seed').str[0]
        T[base] = (mb, cm)
        # consistência interna: TPR/FPR das matrizes de confusão = valores da tabela de métricas
        j = cm.merge(mb[mb.metrica.isin(['tpr', 'fpr'])].pivot_table(index=['treino', 'atributo', 'grupo', 'achado'], columns='metrica', values='valor').reset_index(),
                     on=['treino', 'atributo', 'grupo', 'achado'])
        d1 = np.nanmax(np.abs(j.VP / (j.VP + j.FN) - j.tpr)); d2 = np.nanmax(np.abs(j.FP / (j.FP + j.VN) - j.fpr))
        verifica(sec, f'{base}: TPR/FPR = matrizes de confusão', max(d1, d2) < 1e-9, f'{max(d1, d2):.1e} em {len(j)} linhas', '< 1e-9')
        cont_ok = (cm.VP + cm.FN == cm.n_pos).all() and (cm.VP + cm.FP + cm.FN + cm.VN == cm.n).all()
        verifica(sec, f'{base}: contagens das matrizes somam n e positivos', bool(cont_ok))
        # IC contém o ponto
        q = mb.dropna(subset=['ic_inf', 'ic_sup'])
        fora = int(((q.valor < q.ic_inf - 1e-9) | (q.valor > q.ic_sup + 1e-9)).sum())
        verifica(sec, f'{base}: estimativa dentro do próprio IC', fora == 0 or 'AVISO', f'{fora} de {len(q)} fora', 0,
                 'bootstrap percentil pode deixar o ponto fora em métricas muito assimétricas')
    if 'CheXpert' not in T or 'BRAX' not in T:
        return
    fonte = 'notebooks/avaliacao/… (CheXpert) e notebooks/X_frontal_pw50_esauc_reg (BRAX): metricas_bootstrap.csv'
    for arq, nm in MODELOS.items():
        for bi, base in enumerate(('CheXpert', 'BRAX')):
            mb = T[base][0]; s = mb[mb.arq == arq]
            r = s[(s.metrica == 'auc_macro') & (s.atributo == 'todos')].iloc[0]
            gab(f'Cenário 1 ({base})', f'{nm}: AUC macro geral', r.valor, r.ic_inf, r.ic_sup, DOC['c1_auc'][arq][bi], fonte=fonte,
                como='linha auc_macro / todos')
            for chave, grupo, rot in (('c1_sexo', f'Female {MENOS} Male', 'mulheres − homens'), ('c1_idade', f'80+ {MENOS} 40-59', '80+ − 40–59')):
                rr = s[(s.metrica == 'dif_auc_macro') & (s.grupo.str.replace(' - ', f' {MENOS} ') == grupo)]
                if rr.empty:
                    verifica(sec, f'{base} {nm}: linha {grupo}', False, 'ausente'); continue
                rr = rr.iloc[0]; dv, dic = DOC[chave][arq][bi]
                gab(f'Cenário 1 ({base})', f'{nm}: AUC {rot}', rr.valor, rr.ic_inf, rr.ic_sup, dv, dic, sinal=True, tol_ic=0.0006,
                    fonte=fonte, como=f'linha dif_auc_macro / {grupo}')
            tp = s[(s.metrica == 'tpr') & (s.atributo == 'sex')].groupby('grupo').valor.mean()
            for gi, g in enumerate(('Female', 'Male')):
                gab(f'Cenário 1 ({base})', f'{nm}: TPR médio {"mulheres" if g == "Female" else "homens"}', tp[g],
                    doc=DOC['c1_tpr'][arq][bi][gi], fonte=fonte, como='média das linhas tpr / sex / grupo sobre os achados')
    mb = T['CheXpert'][0]; s = mb[(mb.arq == 'effb0') & (mb.metrica == 'fpr') & (mb.atributo == 'age_group')].groupby('grupo').valor.mean()
    for g, dv in zip(('20-39', '80+'), DOC['c1_fpr_idade_b0']):
        gab('Cenário 1 (CheXpert)', f'B0: FPR médio {g}', s[g], doc=dv, fonte=fonte, como='média das linhas fpr / age_group sobre os achados')
    mb, cm = T['BRAX']
    n80 = int(cm[(cm.arq == 'effb0') & (cm.atributo == 'age_group') & (cm.grupo == '80+')].n.max())
    gab('Cenário 1 (BRAX)', 'Imagens de 80+ no teste', n80, d=0, como='coluna n das matrizes de confusão, faixa 80+')
    verifica(sec, 'BRAX: "418 imagens de 80+ no teste" (relatório)', n80 == DOC['c1_brax_80mais'], n80, DOC['c1_brax_80mais'])
    nach = int(cm[cm.arq == 'effb0'].achado.nunique())
    gab('Cenário 1 (BRAX)', 'Achados na avaliação de equidade', nach, d=0, doc=str(DOC['c1_brax_achados']),
        como='achados nas matrizes de confusão por subgrupo (mínimo de positivos no teste); o AUC geral usa os 14')
    n80a = int(mb[(mb.arq == 'effb0') & (mb.metrica == 'auc') & (mb.atributo == 'age_group') & (mb.grupo == '80+')].valor.notna().sum())
    gab('Cenário 1 (BRAX)', 'B0: achados com AUC calculado na faixa 80+', n80a, d=0,
        como='linhas auc / age_group / 80+ não vazias; o AUC macro de 80+ do BRAX se apoia nesses achados')
    dt = mb[(mb.arq == 'effb0') & (mb.metrica == 'dif_tpr') & (mb.atributo == 'sex')]
    excl = int(((dt.ic_inf > 0) | (dt.ic_sup < 0)).sum())
    gab('Cenário 1 (BRAX)', 'B0: achados com IC da diferença de TPR (mulheres − homens) sem o zero', excl, d=0,
        doc=str(DOC['c1_brax_tpr_excl0']), como=f'de {len(dt)} achados; linhas dif_tpr / sex')
    verifica(sec, 'IC do Cenário 1 (bootstrap por paciente)', 'NÃO VERIFICÁVEL', 'predições no Drive',
             'conferidos só contra as tabelas', 'as predições por imagem do Cenário 1 não estão neste computador; '
             'os IC acima vêm das tabelas do notebook, não de recálculo')
    # saídas impressas nos notebooks de avaliação (CheXpert na versão atual, BRAX na versão do último commit)
    import subprocess
    textos = {'CheXpert': json.load(open(RAIZ / 'notebooks/avaliacao_equidade.ipynb'))}
    try:
        textos['BRAX'] = json.loads(subprocess.run(['git', '-C', str(RAIZ), 'show', 'HEAD:notebooks/avaliacao_equidade.ipynb'],
                                                   capture_output=True, text=True, check=True).stdout)
    except Exception:
        pass
    for base, nb in textos.items():
        txt = '\n'.join(''.join(o.get('text', [])) + ''.join(o.get('data', {}).get('text/plain', []))
                        for c in nb['cells'] for o in c.get('outputs', []))
        s = T[base][0]; s = s[(s.metrica == 'auc_macro') & (s.atributo == 'todos')]
        falta = [f'{r.valor:.3f} ({r.ic_inf:.3f}–{r.ic_sup:.3f})' for r in s.itertuples() if f'{r.valor:.3f} ({r.ic_inf:.3f}–{r.ic_sup:.3f})' not in txt]
        verifica(sec, f'{base}: AUC macro impresso no notebook = tabela', not falta, falta or f'{len(s)} modelos', 'todos impressos')


# =====================================================================================================================
# Execução e relatórios
# =====================================================================================================================
dados_e_split()
pastas_sexo = cenario2_integridade()
if pastas_sexo:
    cenario2_estatistica(pastas_sexo)
cenario2b()
cenario1()

entradas = sorted([*Path(ARGS.sexo).glob('effb0_*/*.csv'), *Path(ARGS.sexo).glob('effb0_*/config.json'),
                   *Path(ARGS.idade).glob('effb0_*/*.csv'), *Path(ARGS.idade).glob('effb0_*/config.json'),
                   *(RAIZ / 'notebooks/avaliacao/X_frontal_pw50_esauc_reg').glob('*.csv'),
                   *(RAIZ / 'notebooks/X_frontal_pw50_esauc_reg').glob('*.csv')])
pd.DataFrame([{'arquivo': str(p.relative_to(RAIZ)) if p.is_relative_to(RAIZ) else str(p), 'bytes': p.stat().st_size,
               'sha256': sha256(p)} for p in entradas]).to_csv(SAIDA / 'hashes_entradas.csv', index=False)

V = pd.DataFrame(VERIF); Gb = pd.DataFrame(GAB)
Gb.drop(columns=['valor_bruto', 'ic_inf_bruto', 'ic_sup_bruto']).to_csv(SAIDA / 'gabarito.csv', index=False)
Gb.to_csv(SAIDA / 'gabarito_valores.csv', index=False)   # com valores sem arredondar, lidos pelo notebook de resumo
cont = V.situacao.value_counts().to_dict(); contg = Gb.situacao.value_counts().to_dict()
agora = time.strftime('%d/%m/%Y %H:%M')


def md_tabela(df, cols, nomes):
    linhas = ['| ' + ' | '.join(nomes) + ' |', '|' + '---|' * len(cols)]
    for r in df[cols].itertuples(index=False):
        linhas.append('| ' + ' | '.join(str(v).replace('|', '/') for v in r) + ' |')
    return '\n'.join(linhas)


with open(SAIDA / 'RELATORIO_AUDITORIA.md', 'w') as f:
    f.write(f'# Auditoria dos resultados do TCC2\n\nGerado em {agora} por `auditoria/auditar_resultados.py` '
            f'(bootstrap {ARGS.bootstrap}, {ARGS.permutacoes} permutações, semente {ARGS.seed}; {time.time() - T0:.0f} s).\n\n')
    f.write('**Resumo:** ' + ', '.join(f'{v} {k}' for k, v in sorted(cont.items())) + '. Gabarito: '
            + ', '.join(f'{v} {k}' for k, v in sorted(contg.items())) + '.\n\n')
    f.write('O que esta auditoria faz:\n\n'
            '- reconstrói o split por paciente e os conjuntos de treino a partir do `train.csv`, sem usar o código dos notebooks;\n'
            '- confere que o teste é o mesmo em todos os treinos, que os rótulos batem com o `train.csv` e que nenhum paciente '
            'de validação ou teste entrou no treino;\n'
            '- confere que as predições avaliadas vêm do checkpoint de melhor validação e que cada treino parou pela regra de '
            'early stopping;\n'
            '- recalcula AUC, TPR e FPR com uma implementação própria (com empates), e o bootstrap com outra semente;\n'
            '- compara cada número do relatório com o recálculo (ver `GABARITO.md`).\n\n'
            'Limite: as predições do Cenário 1 ficam no Drive, então os números dele são conferidos só contra as tabelas '
            'agregadas e as saídas dos notebooks, sem recálculo do bootstrap.\n\n')
    for s, d in V.groupby('secao', sort=False):
        f.write(f'## {s}\n\n' + md_tabela(d, ['situacao', 'item', 'obtido', 'esperado', 'nota'],
                                         ['Situação', 'Verificação', 'Obtido', 'Esperado', 'Nota']) + '\n\n')

with open(SAIDA / 'GABARITO.md', 'w') as f:
    f.write(f'# Gabarito das estatísticas principais\n\nGerado em {agora} por `auditoria/auditar_resultados.py`. '
            'Cada linha traz o valor recalculado dos arquivos brutos e o valor que está no relatório. **confere** = arredonda igual na casa mostrada (IC com tolerância de 0,002 pelo erro de Monte '
            'Carlo do bootstrap); **confere (fronteira de arredondamento)** = difere só porque o valor fica no meio entre '
            'duas casas (ex.: 0,7295) e a análise original não corrigia empates; **DIVERGE** = precisa de correção no relatório.\n\n')
    f.write('Situação: ' + ', '.join(f'{v} {k}' for k, v in sorted(contg.items())) + '.\n\n')
    f.write('Como conferir à mão o número central do Cenário 2 (AUC macro por sexo e braço), sem nenhum código deste '
            'projeto:\n\n```python\nimport glob, json, pandas as pd\nfrom sklearn.metrics import roc_auc_score\n'
            'linhas = []\nfor d in glob.glob("chexpert_larrazabal/effb0_fem*_rep*"):\n'
            '    cfg = json.load(open(f"{d}/config.json")); P = pd.read_csv(f"{d}/test_predictions.csv")\n'
            '    for sexo, g in P.groupby("Sex"):\n'
            '        if sexo not in ("Female", "Male"): continue\n'
            '        auc = [roc_auc_score(g[f"y_{l}"], g[f"p_{l}"]) for l in cfg["MONITOR"]]\n'
            '        linhas.append(dict(prop=cfg["PROP_FEMININO"], rep=cfg["REPETICAO"], sexo=sexo, auc=sum(auc) / len(auc)))\n'
            'M = pd.DataFrame(linhas)\nprint(M.groupby(["prop", "sexo"]).auc.mean().unstack().round(4))\n```\n\n')
    for c, d in Gb.groupby('cenario', sort=False):
        f.write(f'## {c}\n\n' + md_tabela(d, ['estatistica', 'recalculado', 'ic95_recalculado', 'relatorio', 'situacao', 'como_conferir'],
                                         ['Estatística', 'Recalculado', 'IC 95% recalculado', 'No relatório', 'Situação', 'Como conferir']) + '\n\n')
print(f'\nFeito em {time.time() - T0:.0f} s. Verificações: {cont}. Gabarito: {contg}')
