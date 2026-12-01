"""Validação da Fase 0 (seção 6 do plano).

    python experimentos/testes.py unidade       # 6.1, segundos, sem GPU
    python experimentos/testes.py integridade   # 6.2, sem GPU (lê os CSVs e os splits)
    python experimentos/testes.py inferencia    # 6.3, GPU (best.pt de referência do B0 semente 42)

Os testes rápidos de ponta a ponta (6.4) rodam pela fila: rodar_fila.py --fila experimentos/fila_testes.csv.
Saídas agregadas em analises/ablacao/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum  # noqa: E402

SAIDA = comum.RAIZ / 'analises' / 'ablacao'
REF = {b: comum.RAIZ / 'cenario1' / b / 'effb0_seed42_uones_frontal_pw50_esauc_reg' for b in ('chexpert', 'brax')}
REF_PT = {b: comum.TRABALHO / 'referencia' / b / 'effb0_seed42_uones_frontal_pw50_esauc_reg' / 'best.pt'
          for b in ('chexpert', 'brax')}
CHAVE = {'chexpert': 'Path', 'brax': 'PngPath'}
ESPERADO = {'chexpert': dict(test=37_722, val=18_343), 'brax': dict(test=3_892, val=1_889)}


def ok(cond, msg):
    print(('OK   ' if cond else 'FALHA') + ' ' + msg, flush=True)
    if not cond:
        ok.falhas += 1
ok.falhas = 0


def unidade():
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    B, C = 128, 14
    logits = torch.randn(B, C, dtype=torch.float64)
    y = (torch.rand(B, C) < 0.3).double()
    pw = torch.rand(C, dtype=torch.float64) * 49 + 1
    ref = nn.BCEWithLogitsLoss(pos_weight=pw)(logits, y)
    nova = comum.perda(logits, y, torch.ones_like(y), pw)
    ok(abs(float(ref - nova)) < 1e-6, f'perda com máscara 1 = BCEWithLogitsLoss(pos_weight) (dif {float(ref - nova):.2e})')
    ok(abs(float(nn.BCEWithLogitsLoss()(logits, y) - comum.perda(logits, y, torch.ones_like(y)))) < 1e-6,
       'perda sem pos_weight = BCEWithLogitsLoss()')

    # gradiente com 1 e com 4 micro-lotes (máscara e pesos quaisquer), normalizado pelo lote efetivo
    lin = nn.Linear(32, C).double(); x = torch.randn(B, 32, dtype=torch.float64)
    mask = (torch.rand(B, C) > 0.2).double(); w = torch.rand(B, dtype=torch.float64) + 0.5
    lin.zero_grad(); comum.perda(lin(x), y, mask, pw, w).backward()
    g1 = [p.grad.clone() for p in lin.parameters()]
    lin.zero_grad(); den = (mask * w[:, None]).sum()
    for xc, yc, mc, wc in zip(x.split(32), y.split(32), mask.split(32), w.split(32)):
        comum.perda(lin(xc), yc, mc, pw, wc, den).backward()
    dif = max(float((a - p.grad).abs().max()) for a, p in zip(g1, lin.parameters()))
    ok(dif < 1e-5, f'gradiente igual com 1 e 4 micro-lotes (dif máx {dif:.2e})')
    # receita atual com micro-lotes: criterion(...) * len(yc)/len(yb) dá o mesmo que a perda nova
    lin.zero_grad()
    for xc, yc in zip(x.split(32), y.split(32)):
        (nn.BCEWithLogitsLoss(pos_weight=pw)(lin(xc), yc) * len(yc) / B).backward()
    g_ant = [p.grad.clone() for p in lin.parameters()]
    lin.zero_grad(); comum.perda(lin(x), y, torch.ones_like(y), pw).backward()
    dif = max(float((a - p.grad).abs().max()) for a, p in zip(g_ant, lin.parameters()))
    ok(dif < 1e-9, f'gradiente igual ao da receita atual com micro-lotes (dif máx {dif:.2e})')

    # política ignorar: trocar y onde a máscara é 0 não muda a perda
    df = pd.DataFrame({f'yraw_{l}': np.random.default_rng(1).choice([-1, 0, 1, np.nan], 200) for l in comum.LABELS})
    yi, mi = comum.rotulos(df, 'ignorar')
    ok(((mi == 0) == (df.to_numpy() == -1)).all(), 'ignorar: máscara 0 exatamente nos -1')
    lg = torch.randn(200, C, dtype=torch.float64)
    yt, mt = torch.from_numpy(yi).double(), torch.from_numpy(mi).double()
    y2 = yt.clone(); y2[mt == 0] = 1 - y2[mt == 0]
    ok(float(comum.perda(lg, yt, mt, pw)) == float(comum.perda(lg, y2, mt, pw)), 'ignorar: entradas -1 não contribuem')
    yo, mo = comum.rotulos(df, 'ones')
    raw = df.to_numpy()
    ok((yo[raw == -1] == 1).all() and (yo[np.isnan(raw)] == 0).all() and (mo == 1).all(), 'ones: -1 -> 1, vazio -> 0')
    ok(comum.calc_pos_weight(yo, mo).shape == (C,), 'pos_weight por achado')

    # pesos do E4
    rng = np.random.default_rng(2)
    n = 5000
    dfp = pd.DataFrame({'Sex': rng.choice(['Female', 'Male', 'Unknown'], n, p=[0.3, 0.68, 0.02]),
                        'Age': rng.choice([10, 30, 50, 70, 90, np.nan], n, p=[0.01, 0.1, 0.3, 0.4, 0.17, 0.02])})
    dfp['faixa'] = comum.faixa_de(dfp['Age'])
    wv, tab = comum.pesos_demograficos(dfp, 'sexo_faixa', 10)
    desc = ~(dfp['Sex'].isin(['Female', 'Male']) & pd.notna(dfp['faixa'])).to_numpy()
    ok(abs(wv.mean() - 1) < 1e-5, f'E4: média dos pesos = 1 ({wv.mean():.6f})')
    ok((wv[desc] == 1).all(), 'E4: imagens sem grupo com peso 1')
    pre = np.array([v['peso'] for v in tab.values()])
    ok(pre.max() / pre.min() <= 100 + 1e-6, f'E4: corte respeitado (razão máx/mín {pre.max() / pre.min():.1f} <= 100)')
    ok(len(tab) == 10, f'E4: 10 células sexo x faixa ({len(tab)})')

    # Cenário 2: conjunto da repetição 0 igual ao registrado
    ref = pd.read_csv(comum.RAIZ / 'chexpert_larrazabal' / 'conjuntos_treino_rep0.csv')
    m = comum.carregar_meta('chexpert')
    for _, r in ref.iterrows():
        pac = comum.conjunto_treino_c2(m, r.prop_feminino_alvo, 0)
        d = m[(m.split == 'train') & m.patient.isin(pac)]
        got = (len(d), d.patient.nunique(), round(100 * (d.Sex == 'Female').mean(), 1))
        ok(got == (r.imagens, r.pacientes, r.pct_feminino_real),
           f'Cenário 2 rep0 prop {r.prop_feminino_alvo}: {got} = {(r.imagens, r.pacientes, r.pct_feminino_real)}')
    # demais repetições: tamanho e % feminino contra o config.json do treino existente, quando houver
    for cfg_f in sorted((comum.RAIZ / 'chexpert_larrazabal').glob('effb0_fem*_rep*/config.json')):
        cfg = json.load(open(cfg_f))
        prop, rep = cfg.get('PROP_FEMININO'), cfg.get('REPETICAO')
        if prop is None or rep is None:
            continue
        pac = comum.conjunto_treino_c2(m, prop, rep)
        d = m[(m.split == 'train') & m.patient.isin(pac)]
        cmp = {k: cfg[k] for k in ('N_TREINO_REAL', 'N_PACIENTES_TREINO', 'PCT_FEMININO_REAL') if k in cfg}
        # no config do Cenário 2 o PCT_FEMININO_REAL é fração (0 a 1)
        meu = dict(N_TREINO_REAL=len(d), N_PACIENTES_TREINO=d.patient.nunique(),
                   PCT_FEMININO_REAL=float((d.Sex == 'Female').mean()))
        iguais = all(abs(meu[k] - v) < 1e-9 for k, v in cmp.items())
        if cmp:
            ok(iguais, f'Cenário 2 {cfg_f.parent.name}: {meu} vs config {cmp}')
        else:
            print(f'INFO {cfg_f.parent.name}: config sem contagens do treino; gerado {meu}')

    # Cenário 2b (idade): conjuntos contra conjuntos_treino_rep0.csv e os config.json dos 15 treinos (Bloco D1)
    raiz_2b = comum.RAIZ / 'larrazabal_idade' / 'chexpert_larrazabal_idade'
    if (raiz_2b / 'conjuntos_treino_rep0.csv').exists():
        tr = m[m.split == 'train']
        for _, r in pd.read_csv(raiz_2b / 'conjuntos_treino_rep0.csv').iterrows():
            d = tr[tr.Path.isin(comum.conjunto_treino_c2b(m, r.prop_80mais_alvo, 0))]
            got = (len(d), d.patient.nunique(), round(100 * (d.faixa == '80+').mean(), 1),
                   round(100 * (d.Sex == 'Female').mean(), 1))
            esp = (r.imagens, r.pacientes, r.pct_80mais_real, r.pct_feminino_real)
            ok(got == esp, f'Cenário 2b rep0 prop {r.prop_80mais_alvo}: {got} = {esp}')
        for cfg_f in sorted(raiz_2b.glob('effb0_idoso*_rep*/config.json')):
            cfg = json.load(open(cfg_f))
            d = tr[tr.Path.isin(comum.conjunto_treino_c2b(m, cfg['PROP_80MAIS'], cfg['REPETICAO']))]
            meu = (len(d), float((d.Sex == 'Female').mean()))
            ok(meu[0] == cfg['N_TREINO_REAL'] and abs(meu[1] - cfg['PCT_FEMININO_REAL']) < 1e-9,
               f'Cenário 2b {cfg_f.parent.name}: {meu} vs config {(cfg["N_TREINO_REAL"], cfg["PCT_FEMININO_REAL"])}')
    else:
        print('INFO Cenário 2b: larrazabal_idade/ ausente; conferência pulada')


def integridade():
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas, inc = [], []
    for base in ('chexpert', 'brax'):
        m = comum.carregar_meta(base)
        for s in ('test', 'val'):
            ref = pd.read_csv(REF[base] / f'{s}_predictions.csv', dtype={'patient': str})
            novo = m[m.split == s].reset_index(drop=True)
            yu, _ = comum.rotulos(novo, 'ones')
            mesmas = len(ref) == len(novo) and (ref[CHAVE[base]].to_numpy() == novo[CHAVE[base]].to_numpy()).all()
            ok(len(ref) == ESPERADO[base][s], f'{base} {s}: referência com {len(ref)} linhas (esperado {ESPERADO[base][s]})')
            ok(mesmas, f'{base} {s}: mesmas chaves ({CHAVE[base]}) e ordem que a referência ({len(novo)} linhas)')
            if mesmas:
                ry = ref[[f'y_{l}' for l in comum.LABELS]].to_numpy()
                ok((ry == yu).all(), f'{base} {s}: y_* (U-Ones) idênticos à referência')
            raw = novo[[f'yraw_{l}' for l in comum.LABELS]].to_numpy()
            linhas.append(dict(base=base, conjunto=s, linhas=len(novo), iguais_referencia=bool(mesmas),
                               **{l: int((raw[:, j] == -1).sum()) for j, l in enumerate(comum.LABELS)}))
        tr = m[m.split == 'train']
        raw = tr[[f'yraw_{l}' for l in comum.LABELS]].to_numpy()
        linhas.append(dict(base=base, conjunto='train', linhas=len(tr), iguais_referencia=None,
                           **{l: int((raw[:, j] == -1).sum()) for j, l in enumerate(comum.LABELS)}))
        if base == 'chexpert':   # -1 por sexo e faixa etária no teste
            te = m[m.split == 'test']
            for attr in ('Sex', 'faixa'):
                for g, d in te.groupby(attr):
                    r = d[[f'yraw_{l}' for l in comum.LABELS]].to_numpy()
                    for j, l in enumerate(comum.LABELS):
                        inc.append(dict(base=base, conjunto='test', atributo=attr, grupo=g, achado=l, n=len(d),
                                        n_incerto=int((r[:, j] == -1).sum()),
                                        pct_incerto=float((r[:, j] == -1).mean())))
    t = pd.DataFrame(linhas); t.to_csv(SAIDA / 'incertos_por_conjunto.csv', index=False)
    pd.DataFrame(inc).to_csv(SAIDA / 'incertos_chexpert_teste_por_grupo.csv', index=False)
    print(t[['base', 'conjunto', 'linhas']].assign(total_incertos=t[comum.LABELS].sum(1)).to_string(index=False))
    brax_fr = t[t.base == 'brax'][comum.LABELS].to_numpy().sum()
    print(f'BRAX: {brax_fr} rótulos -1 nas frontais (esperado ~16)')


def inferencia():
    from sklearn.metrics import roc_auc_score
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    for base in ('chexpert', 'brax'):
        if not REF_PT[base].exists():
            print(f'INFO {base}: {REF_PT[base]} não existe — 6.3 pulado'); continue
        df, p = comum.inferir(base, 'effb0', REF_PT[base], 'test')
        ref = pd.read_csv(REF[base] / 'test_predictions.csv', dtype={'patient': str})
        assert (ref[CHAVE[base]].to_numpy() == df[CHAVE[base]].to_numpy()).all()
        rp = ref[[f'p_{l}' for l in comum.LABELS]].to_numpy(); ry = ref[[f'y_{l}' for l in comum.LABELS]].to_numpy()
        cor = [np.corrcoef(rp[:, j], p[:, j])[0, 1] for j in range(len(comum.LABELS))]
        elig = [j for j in range(len(comum.LABELS)) if ry[:, j].sum() >= 30]
        auc_r = np.mean([roc_auc_score(ry[:, j], rp[:, j]) for j in elig])
        auc_n = np.mean([roc_auc_score(ry[:, j], p[:, j]) for j in elig])
        # Critério nos achados elegíveis (>= 30 positivos no teste). Nos achados quase sem positivos do BRAX (escores
        # médios de 1-3%), o ruído do fp16 entre GPUs (T4/CUDA x ROCm) leva a correlação a ~0,998: só informativo.
        cor_el = min(cor[j] for j in elig)
        ok(cor_el > 0.999, f'{base}: correlação mínima nos {len(elig)} achados elegíveis {cor_el:.5f} > 0,999 '
                           f'(todos os 14: {min(cor):.5f})')
        ok(abs(auc_n - auc_r) < 0.003, f'{base}: |ΔAUC macro| {abs(auc_n - auc_r):.5f} < 0,003 '
                                       f'(ref {auc_r:.4f}, novo {auc_n:.4f})')
        linhas.append(dict(base=base, cor_min_elegiveis=cor_el, cor_min_14=min(cor), cor_media=float(np.mean(cor)),
                           **{f'cor_{l}': c for l, c in zip(comum.LABELS, cor)}, auc_macro_ref=auc_r,
                           auc_macro_novo=auc_n, dif_max_prob=float(np.abs(rp - p).max())))
    pd.DataFrame(linhas).to_csv(SAIDA / 'reproducao_inferencia.csv', index=False)


def ponta_a_ponta():
    """6.4: confere as saídas dos treinos de experimentos/fila_testes.csv."""
    raiz = comum.TRABALHO / 'ablacao_testes'
    fila = pd.read_csv(Path(__file__).with_name('fila_testes.csv'))
    for _, r in fila.iterrows():
        c2 = pd.notna(r.cenario2_prop)
        d = comum.DEGRAUS[r.degrau]
        nome = comum.nome_treino(r.arch, int(r.seed), r.degrau, d['incerteza'], d['pos_weight'], d['aumento'],
                                 d['reponderar'], r.cenario2_prop if c2 else None,
                                 int(r.cenario2_rep) if c2 else None)
        rd = raiz / ('cenario2_e0' if c2 else r.base) / nome
        if not (rd / 'config.json').exists():
            ok(False, f'{nome} ({r.base}): sem config.json — o treino não terminou'); continue
        cfg = json.load(open(rd / 'config.json'))
        te = pd.read_csv(rd / 'test_predictions.csv', nrows=5)
        ok(all(f'yraw_{l}' in te for l in comum.LABELS) and all(f'p_{l}' in te for l in comum.LABELS),
           f'{nome} ({r.base}): predições com yraw_* e p_*')
        chaves = ('GIT_HASH', 'GPU', 'TORCH', 'POS_WEIGHT_POR_ACHADO', 'INCERTOS_POR_ACHADO', 'MONITOR', 'N_TREINO',
                  'PESOS_REPONDERACAO', 'ENTRADAS_MASCARADAS_TREINO')
        ok(all(k in cfg for k in chaves), f'{nome}: config.json completo')
        if d['incerteza'] == 'ignorar':
            esperado = sum(cfg['INCERTOS_POR_ACHADO']['train'].values())
            ok(cfg['ENTRADAS_MASCARADAS_TREINO'] == esperado,
               f'{nome}: máscara remove {cfg["ENTRADAS_MASCARADAS_TREINO"]} entradas (= {esperado} rótulos -1 no treino)')
        ok((cfg['POS_WEIGHT_POR_ACHADO'] is None) == (not d['pos_weight']), f'{nome}: pos_weight '
           f'{"desligado" if not d["pos_weight"] else "ligado"} como no degrau')
        if r.degrau == 'E4':
            ok(len(cfg['PESOS_REPONDERACAO']) > 0, f'{nome}: pesos de reponderação registrados')
        if c2:
            ok(abs(cfg['PCT_FEMININO_TREINO'] - r.cenario2_prop) < 0.01,
               f'{nome}: % feminino do treino {cfg["PCT_FEMININO_TREINO"]:.4f} ~ {r.cenario2_prop}')


if __name__ == '__main__':
    {'unidade': unidade, 'integridade': integridade, 'inferencia': inferencia,
     'ponta_a_ponta': ponta_a_ponta}[sys.argv[1]]()
    print(f'\n{ok.falhas} falha(s)')
    sys.exit(1 if ok.falhas else 0)
