"""Gera notebooks/cenario4_treino_misto.ipynb (python notebooks/geradores/gerar_treino_misto.py).

Reaproveita, sem alterar a lógica, as células já validadas do Cenário 2 (imports, cache do CheXpert, laço de treino por
rodadas com checkpoint retomável) e troca só o que muda no treino misto: dados das duas bases, dataset com dois caches,
harmonização opcional de intensidade, critério de seleção pela média das validações das duas bases e exportação das
predições de teste separadas por base. Cada troca é conferida (a frase original tem de existir exatamente uma vez).
"""
import json
from pathlib import Path

import nbformat as nbf

AQUI = Path(__file__).resolve().parents[1]
base = json.load(open(AQUI / 'cenario2_larrazabal_chexpert.ipynb'))
src = lambda i: ''.join(base['cells'][i]['source'])
IMPORTS, CACHE_CX, TREINO = src(3), src(8), src(10)


def troca(texto, velho, novo):
    assert texto.count(velho) == 1, f'trecho não encontrado (ou repetido): {velho[:80]!r}'
    return texto.replace(velho, novo)


nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Cenário 4 — treino misto (CheXpert + BRAX)

**Pergunta:** treinar com as duas bases ao mesmo tempo melhora o desempenho e a equidade em cada uma, em relação ao
modelo treinado só na própria base (Cenário 1) e ao modelo levado de uma base para a outra (Cenário 3)?

**Desenho**

| Item | Escolha |
|---|---|
| Treino | treino do CheXpert **+** treino do BRAX, cada um com o seu split por paciente (seed 42) do Cenário 1 |
| Composição | as bases entram como vêm (`COMPOSICAO = 'natural'`): o BRAX fica com ~9% das imagens de treino; nada é reamostrado |
| Validação | validação do CheXpert + validação do BRAX; o melhor checkpoint é escolhido pela **média do AUC de validação das duas bases** (pela validação combinada, a escolha seria guiada quase só pelo CheXpert) |
| Teste | o teste de **cada base separado**, os mesmos do Cenário 1 → comparação direta com os modelos de uma base só |
| Rótulos | os 14 achados do CheXpert nas duas bases (o BRAX usa o mesmo rotulador, adaptado); vazio → 0; incerto → 1 (U-Ones) |
| Imagens | as mesmas dos Cenários 1 e 3: CheXpert = JPEG em tons de cinza, 224 px; BRAX = PNG normalizado por mínimo–máximo, 224 px (cache do Drive) |
| Harmonização | `HARMONIZACAO = 'equalizacao'`: equalização global de histograma em cada imagem, nas duas bases, no treino e no teste. As imagens do CheXpert já vêm equalizadas (a equalização muda em média 0,007 por pixel), então o lado do CheXpert fica igual ao do Cenário 1; as do BRAX variam muito de brilho e contraste entre si e passam a ter o mesmo padrão. `'nenhuma'` mantém as imagens como nos Cenários 1 e 3 |
| Receita | a mesma de todos os treinos (AdamW, lr 1e-4/1e-5, `pos_weight` ≤ 50 calculado no treino misto, AMP, sem aumento de dados) |

**Saídas** em `$TCC2_DRIVE/TCC2/misto/<treino>/`: `test_predictions_chexpert.csv`, `test_predictions_brax.csv`,
`val_predictions.csv`, `test_auc.csv` (por base), `history.csv`, `config.json`, `best.pt`. As predições por imagem do
BRAX ficam só no Drive (termo de uso do PhysioNet).

**Como rodar:** Colab com GPU (A100 de preferência; T4 também funciona, mais devagar), *Executar tudo*. Um treino que parou no limite de épocas é reaberto e continua da última rodada quando o limite aumenta. O treino grava
checkpoint a cada rodada e retoma de onde parou se a sessão cair: basta rodar de novo. O tempo por rodada aparece na
primeira rodada; com ele dá para estimar o total (o treino para sozinho por *early stopping*).
""")

md('## 1. Configuração')
code(r"""
import os, sys
from pathlib import Path
os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
import shutil
try:
    import google.colab   # noqa: F401
    EM_COLAB = True
except ImportError:
    EM_COLAB = False

def acha_train_csv(raiz):
    for c in [raiz / 'train.csv', *raiz.glob('*/train.csv'), *raiz.glob('*/*/train.csv')]:
        if c.exists():
            return c.parent
    return None

# --- O que treinar -------------------------------------------------------------------------------------------------
TREINOS = [dict(arch='effb0', seed=42)]      # ex.: + dict(arch='dinov3_vitb16', seed=42)
COMPOSICAO = 'natural'                       # as bases entram como vêm (sem reamostrar)
HARMONIZACAO = 'equalizacao'                 # 'equalizacao', 'percentil' ou 'nenhuma' (ver a checagem de intensidade na seção 3)
LIMITE_PACIENTES = int(os.environ['LIMITE_TESTE']) if 'LIMITE_TESTE' in os.environ else None   # ex.: 1500 para um teste rápido

if EM_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_DIR = Path(os.environ.get('TCC2_DRIVE', '/content/drive/MyDrive/tcc2'))
    DATA_ZIP  = DRIVE_DIR / 'chexpert.zip'
    local_data = Path('/content/chexpert'); pronto = local_data / '.descompactado'
    if not pronto.exists():
        shutil.rmtree(local_data, ignore_errors=True); local_data.mkdir(parents=True)
        print(f'Copiando {DATA_ZIP} para o disco do Colab e descompactando (~10–20 min)...')
        shutil.copy(DATA_ZIP, '/content/chexpert.zip')
        shutil.unpack_archive('/content/chexpert.zip', str(local_data))
        os.remove('/content/chexpert.zip'); pronto.touch()
    DATA_ROOT  = acha_train_csv(local_data)
    WORK_DIR   = DRIVE_DIR / 'TCC2'
    SPLIT_CX   = WORK_DIR / 'chexpert' / 'split_pacientes_seed42.csv'
    BRAX_META  = DRIVE_DIR / 'physionet_org' / 'files' / 'brax' / '1.1.0' / 'master_spreadsheet_update.csv'
    SPLIT_BX   = DRIVE_DIR / 'physionet_org' / 'TCC2' / 'brax_effb0' / 'split_pacientes_seed42.csv'
    BRAX_CACHE = DRIVE_DIR / 'physionet_org' / 'TCC2' / 'cache_brax_224'
    OUT_DIR    = WORK_DIR / 'misto'
    CACHE_ROOT = Path('/content/cache')
else:
    # Teste local: CheXpert em D:\archive (1); BRAX com a planilha, o split e os shards do cache copiados para dados_brax/
    RAIZ = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
    CANDIDATOS_DADOS = [Path('D:/archive (1)'), Path('/mnt/d/archive (1)')]
    DATA_ROOT  = next((p for p in CANDIDATOS_DADOS if (p / 'train.csv').exists()), CANDIDATOS_DADOS[0])
    WORK_DIR   = (DATA_ROOT.parent / 'tcc2_trabalho') if os.name == 'nt' else (Path.home() / 'tcc2_trabalho')
    SPLIT_CX   = WORK_DIR / 'chexpert' / 'split_pacientes_seed42.csv'
    BRAX_META  = RAIZ / 'dados_brax' / 'master_spreadsheet_update.csv'
    SPLIT_BX   = RAIZ / 'dados_brax' / 'split_pacientes_seed42.csv'
    BRAX_CACHE = RAIZ / 'dados_brax'
    OUT_DIR    = WORK_DIR / 'misto'
    CACHE_ROOT = WORK_DIR / 'cache'

CSV_FILE = DATA_ROOT / 'train.csv'
PATH_PREFIX = 'CheXpert-v1.0-small/'

ARCHS = {
    'effb0':         dict(fonte='torchvision', nome='efficientnet_b0', img=224, mem_img=0.075),
    'dinov3_vitb16': dict(fonte='timm', nome='vit_base_patch16_dinov3.lvd1689m', img=224, mem_img=0.185),
}

# --- Protocolo (o mesmo dos outros cenários) -----------------------------------------------------------------------
SPLIT_SEED  = 42
UNCERTAIN   = 'ones'
SPLIT       = (0.70, 0.10, 0.20)
POS_WEIGHT_MAX = 50
BATCH_SIZE  = 128
LR          = 1e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-2
AUGMENT     = False
MIN_POS_VAL = 20            # achados com menos positivos na validação de uma base ficam fora do AUC monitorado dela

# --- Volume do treino misto (~148 mil imagens): igual ao CheXpert do Cenário 1 -------------------------------------
ROUNDS_PER_EPOCH = 4        # 4 validações por época
MAX_EPOCHS  = int(os.environ.get('MAX_EPOCAS_TESTE', 25))   # mesmo limite do CheXpert no Cenário 1 (o B0 parou na época 15,5)
MIN_ROUNDS  = 8             # nunca para antes de 2 épocas
PATIENCE    = 6             # 1,5 época sem melhora
SCHED_PATIENCE = 2
WARMUP_ROUNDS = 1
NUM_WORKERS = 0 if os.name == 'nt' else 2

LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion',
          'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion',
          'Pleural Other', 'Fracture', 'Support Devices']
EXPORT_COLS = ['id', 'fonte', 'patient', 'Sex', 'Age', 'view_group', 'Manufacturer']
FONTES = ['chexpert', 'brax']

def run_name(arch, seed):
    return f'{arch}_seed{seed}_misto_{COMPOSICAO}_harm{HARMONIZACAO}_uones_frontal_pw{POS_WEIGHT_MAX}_esauc_reg'

if LIMITE_PACIENTES:
    OUT_DIR, CACHE_ROOT = OUT_DIR.parent / f'misto_teste{LIMITE_PACIENTES}', CACHE_ROOT / f'misto_teste{LIMITE_PACIENTES}'
OUT_DIR.mkdir(parents=True, exist_ok=True); CACHE_ROOT.mkdir(parents=True, exist_ok=True)
print('CheXpert:', DATA_ROOT, '| BRAX:', BRAX_META.parent, '| saída:', OUT_DIR)
""")

code(IMPORTS)

md(r"""
## 2. Metadados e split por paciente das duas bases

Os splits são os salvos no Cenário 1 (não são refeitos): assim os testes são exatamente os mesmos dos Cenários 1 e 3.
""")
code(r"""
# --- CheXpert ---
meta_all = pd.read_csv(CSV_FILE)
meta_all = meta_all[meta_all['Frontal/Lateral'] == 'Frontal'].copy()
meta_all['key'] = meta_all['Path'].str.replace(PATH_PREFIX, '', regex=False)
meta_all['img_path'] = [str(DATA_ROOT / k) for k in meta_all['key']]
meta_all['patient'] = meta_all['key'].str.split('/').str[1]
meta_all['view_group'] = meta_all['AP/PA'].where(meta_all['AP/PA'].isin(['AP', 'PA']), 'outra')
meta_all['Age'] = meta_all['Age'].where(meta_all['Age'] >= 15)
meta_all['Sex'] = meta_all['Sex'].where(meta_all['Sex'].isin(['Male', 'Female']), 'Unknown')
meta_all[LABELS] = meta_all[LABELS].fillna(0).replace(-1, 1).astype(np.float32)          # U-Ones
split_cx = pd.read_csv(SPLIT_CX, dtype={'patient': str})
meta_all = meta_all.merge(split_cx, on='patient', how='left')
assert meta_all['split'].notna().all(), 'pacientes do CheXpert fora do split salvo'
meta_all['id'] = meta_all['Path']; meta_all['fonte'] = 'chexpert'; meta_all['Manufacturer'] = np.nan

# --- BRAX (mesma leitura do notebook de treino do BRAX e do Cenário 3) ---
mb = pd.read_csv(BRAX_META)
mb['key'] = mb['PngPath'].astype(str).str.replace('\\', '/', regex=False).str.lstrip('/')
mb['patient'] = mb['PatientID'].astype(str)
mb['Sex'] = mb['PatientSex'].map({'M': 'Male', 'F': 'Female', 'O': 'Other'}).fillna('Unknown')
mb['Age'] = mb['PatientAge']
vp = mb['ViewPosition'].fillna('').astype(str).str.upper().str.strip()
mb['view_group'] = np.select([vp.isin(('PA', 'AP')), vp.isin(('L', 'LL', 'RL')), vp == ''],
                             ['frontal', 'lateral', 'sem_incidencia'], default='outra')
mb[LABELS] = mb[LABELS].apply(pd.to_numeric, errors='coerce').fillna(0).replace(-1, 1).astype(np.float32)
mb = mb.merge(pd.read_csv(SPLIT_BX, dtype={'patient': str}), on='patient', how='left')
meta_brax = mb[mb['view_group'] == 'frontal'].reset_index(drop=True)          # mesma ordem do cache do BRAX
meta_brax['view_group'] = vp[mb['view_group'] == 'frontal'].to_numpy()         # PA/AP, como no CheXpert
meta_brax['id'] = meta_brax['PngPath']; meta_brax['fonte'] = 'brax'
assert meta_brax['split'].notna().all(), 'pacientes do BRAX fora do split salvo'

if LIMITE_PACIENTES:
    for nome in ('meta_all', 'meta_brax'):
        d = globals()[nome]
        keep = pd.Series(sorted(d['patient'].unique())).sample(min(LIMITE_PACIENTES, d['patient'].nunique()), random_state=SPLIT_SEED)
        globals()[nome] = d[d['patient'].isin(set(keep))].reset_index(drop=True)
for nome, d in (('CheXpert', meta_all), ('BRAX', meta_brax)):
    print(f'{nome}: {len(d)} imagens frontais | {d.patient.nunique()} pacientes | {d.split.value_counts().to_dict()}')
""")

md(r"""
## 3. Cache das imagens e checagem de intensidade

O CheXpert é lido do zip e gravado num cache uint8 (como nos outros cenários). O BRAX vem do cache já usado no seu
treino (`cache_brax_224`, as mesmas imagens que o modelo do BRAX viu), copiado para o disco da sessão.

A checagem mostra a distribuição de intensidade das duas bases antes e depois da harmonização. Se um classificador
simples (regressão logística sobre o histograma) separa as bases com AUC perto de 1, o modelo misto também poderia
reconhecer a base pela aparência da imagem.
""")
code(CACHE_CX + r"""

def build_cache_brax(size=224):
    assert size == 224, 'o cache do BRAX existe só em 224 px'
    d = CACHE_ROOT / 'brax_frontal_224'; d.mkdir(parents=True, exist_ok=True)
    mm_path, ok_path = d / 'images.npy', d / 'ok.npy'
    idx = pd.read_csv(BRAX_CACHE / 'index.csv')['key']
    todas = pd.read_csv(BRAX_META)
    todas_fr = todas[todas['ViewPosition'].fillna('').astype(str).str.upper().str.strip().isin(('PA', 'AP'))]
    chaves = todas_fr['PngPath'].astype(str).str.replace('\\', '/', regex=False).str.lstrip('/').tolist()
    assert idx.tolist() == chaves, 'O cache do BRAX não corresponde às imagens frontais da planilha'
    pos = pd.Series(np.arange(len(idx)), index=idx)
    if not (mm_path.exists() and ok_path.exists()):
        n = len(idx); mm = np.lib.format.open_memmap(str(mm_path), mode='w+', dtype=np.uint8, shape=(n, size, size))
        ok = np.zeros(n, bool)
        for s in tqdm(range((n + 9_999) // 10_000), desc='BRAX: copiando o cache'):
            f = BRAX_CACHE / f'shard_{s:03d}.npz'
            if not f.exists():
                print(f'(shard {f.name} ausente: imagens dele ficam de fora — só aceitável no teste local)'); continue
            z = np.load(f); a = s * 10_000; b = a + len(z['imgs'])
            mm[a:b] = z['imgs']; ok[a:b] = z['ok']
        mm.flush(); del mm; np.save(ok_path, ok)
    ok = np.load(ok_path)
    meta = meta_brax.assign(cache_idx=pos.loc[meta_brax['key']].to_numpy())
    leg = ok[meta['cache_idx'].to_numpy()]
    if EM_COLAB:
        assert leg.mean() >= 0.999, f'{(~leg).sum()} imagens do BRAX ilegíveis no cache'
    if (~leg).any():
        print(f'BRAX: removendo {(~leg).sum()} imagens sem cache')
    return meta[leg].reset_index(drop=True), mm_path

def build_cache_misto(size):
    cx, cx_mm = build_cache(size)
    bx, bx_mm = build_cache_brax(size)
    cols = sorted(set(EXPORT_COLS) | set(LABELS) | {'split', 'cache_idx', 'key'})
    meta = pd.concat([cx[cols], bx[cols]], ignore_index=True)
    return meta, {'chexpert': cx_mm, 'brax': bx_mm}
""")

code(r"""
# Checagem de intensidade (sem GPU): 2.000 imagens de treino de cada base
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

def percentil_np(x):            # mesma conta da harmonização 'percentil' feita na GPU (x em [0, 1])
    lo, hi = np.percentile(x.reshape(len(x), -1), [1, 99], axis=1)
    return np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-3)[:, None, None], 0, 1)

def equaliza_np(x):             # mesma conta da harmonização 'equalizacao' feita na GPU (x em [0, 1], de uint8)
    out = np.empty_like(x)
    for i, im in enumerate(np.round(x * 255).astype(np.uint8)):
        h = np.bincount(im.ravel(), minlength=256); cdf = h.cumsum(); c0 = cdf[im.min()]
        out[i] = ((cdf - c0) / max(cdf[-1] - c0, 1))[im]
    return out

meta_chk, mm_chk = build_cache_misto(224)
amostra = {f: meta_chk[(meta_chk.fonte == f) & (meta_chk.split == 'train')].sample(2000, random_state=0, replace=False)
           if ((meta_chk.fonte == f) & (meta_chk.split == 'train')).sum() >= 2000 else
           meta_chk[(meta_chk.fonte == f) & (meta_chk.split == 'train')] for f in FONTES}
imgs = {f: np.load(mm_chk[f], mmap_mode='r')[np.sort(a['cache_idx'].to_numpy())].astype(np.float32) / 255 for f, a in amostra.items()}
linhas = []
for modo, fn in (('nenhuma', lambda x: x), ('percentil', percentil_np), ('equalizacao', equaliza_np)):
    H, y = [], []
    for k, f in enumerate(FONTES):
        x = fn(imgs[f])
        linhas.append(dict(harmonizacao=modo, base=f, media=x.mean(), dp_entre_imagens=x.mean(axis=(1, 2)).std(),
                           contraste_medio=x.std(axis=(1, 2)).mean(), p01=np.percentile(x, 1), p50=np.percentile(x, 50), p99=np.percentile(x, 99)))
        H.append(np.stack([np.histogram(i, bins=32, range=(0, 1))[0] / i.size for i in x])); y += [k] * len(x)
    H = np.concatenate(H); y = np.array(y)
    p = cross_val_predict(LogisticRegression(max_iter=2000), H, y, cv=5, method='predict_proba')[:, 1]
    linhas.append(dict(harmonizacao=modo, base='AUC para separar as bases pelo histograma', media=roc_auc_score(y, p)))
INTENS = pd.DataFrame(linhas); print(INTENS.round(3).to_string(index=False))
INTENS.to_csv(OUT_DIR / f'checagem_intensidade.csv', index=False)
""")

md('## 4. Modelo, treino por rodadas e avaliação (mesmo laço dos outros cenários)')

treino = TREINO
treino = troca(treino, """class CXRCache(Dataset):
    def __init__(self, df, mm_path):
        self.idx = df['cache_idx'].to_numpy()
        self.y = torch.from_numpy(df[LABELS].to_numpy(np.float32))
        self.mm_path, self.mm = str(mm_path), None
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        if self.mm is None:   # aberto em cada worker
            self.mm = np.load(self.mm_path, mmap_mode='r')
        return torch.from_numpy(np.array(self.mm[self.idx[i]])), self.y[i]""",
"""class CXRCache(Dataset):
    # treino misto: cada imagem vem do cache da sua base (coluna fonte)
    def __init__(self, df, mm_paths):
        self.idx = df['cache_idx'].to_numpy()
        self.fonte = df['fonte'].map({f: k for k, f in enumerate(FONTES)}).to_numpy()
        self.y = torch.from_numpy(df[LABELS].to_numpy(np.float32))
        self.mm_paths, self.mm = [str(mm_paths[f]) for f in FONTES], None
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        if self.mm is None:   # aberto em cada worker
            self.mm = [np.load(p, mmap_mode='r') for p in self.mm_paths]
        return torch.from_numpy(np.array(self.mm[self.fonte[i]][self.idx[i]])), self.y[i]""")
treino = troca(treino, """    x = x.to(device, non_blocking=True).float().div_(255).unsqueeze(1)
""", """    if HARMONIZACAO == 'equalizacao':   # equalização global de histograma de cada imagem (as duas bases, treino e teste)
        xb = x.to(device, non_blocking=True); n_img = xb.shape[0]; flat = xb.reshape(n_img, -1).long()
        cnt = torch.zeros(n_img, 256, device=device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
        cdf = cnt.cumsum(1); c0 = cdf.gather(1, flat.min(1, keepdim=True).values)
        lut = (cdf - c0) / (cdf[:, -1:] - c0).clamp_min(1)
        x = lut.gather(1, flat).view(n_img, 1, *xb.shape[1:])
    else:
        x = x.to(device, non_blocking=True).float().div_(255).unsqueeze(1)
    if HARMONIZACAO == 'percentil':   # percentis 1 e 99 de cada imagem -> 0 e 1 (as duas bases, treino e teste)
        q = torch.quantile(x.flatten(1), torch.tensor([0.01, 0.99], device=device), dim=1)
        x = ((x - q[0].view(-1, 1, 1, 1)) / (q[1] - q[0]).clamp_min(1e-3).view(-1, 1, 1, 1)).clamp_(0, 1)
""")
treino = troca(treino, "    meta, mm_path = build_cache(img)\n", "    meta, mm_path = build_cache_misto(img)\n")
treino = troca(treino, """    yv_all = dfs['val'][LABELS].to_numpy()
    monitor_idx = [j for j in range(len(LABELS)) if yv_all[:, j].sum() >= MIN_POS_VAL]
""", """    yv_all = dfs['val'][LABELS].to_numpy()
    fonte_val = dfs['val']['fonte'].to_numpy()
    # achados monitorados em cada base: >= MIN_POS_VAL positivos na validação DAQUELA base
    mon = {f: [j for j in range(len(LABELS)) if yv_all[fonte_val == f, j].sum() >= MIN_POS_VAL] for f in FONTES}
    monitor_idx = sorted(set().union(*mon.values()))
    def score_misto(yv, pv):   # média, entre as bases, do AUC macro de validação de cada base
        return float(np.mean([np.nanmean([per_class_auc(yv[fonte_val == f], pv[fonte_val == f])[j] for j in mon[f]]) for f in FONTES]))
""")
treino = troca(treino, "        score = float(np.nanmean([aucs[j] for j in monitor_idx]))\n",
                       "        score = score_misto(yv, pv)\n")
treino = troca(treino, """        pred.to_csv(run_dir / f'{s}_predictions.csv', index=False)
        if s == 'test':
            res = pd.DataFrame({'achado': LABELS, 'n_pos_teste': ys.sum(0).astype(int), 'AUC': per_class_auc(ys, ps)})
            res.to_csv(run_dir / 'test_auc.csv', index=False)
            mon = [LABELS[j] for j in monitor_idx]
            print(f'[{run_dir.name}] perda teste {loss:.4f} | AUC macro (monitorados) '
                  f'{res[res.achado.isin(mon)].AUC.mean():.4f} | AUC macro (14) {res.AUC.mean():.4f}')""",
"""        if s == 'val':
            pred.to_csv(run_dir / 'val_predictions.csv', index=False)
        else:   # teste: um arquivo por base (os mesmos testes dos Cenários 1 e 3)
            res = []
            for f in FONTES:
                m = (pred['fonte'] == f).to_numpy()
                pred[m].to_csv(run_dir / f'test_predictions_{f}.csv', index=False)
                r = pd.DataFrame({'base': f, 'achado': LABELS, 'n_pos_teste': ys[m].sum(0).astype(int), 'AUC': per_class_auc(ys[m], ps[m])})
                res.append(r)
                ok30 = r[r.n_pos_teste >= 30]
                print(f'[{run_dir.name}] teste {f}: {m.sum()} imagens | AUC macro ({len(ok30)} achados com >= 30 positivos) {ok30.AUC.mean():.4f}')
            pd.concat(res).to_csv(run_dir / 'test_auc.csv', index=False)""")
treino = troca(treino, "json.dump(dict(DATASET='CheXpert', ", "json.dump(dict(DATASET='CheXpert+BRAX', COMPOSICAO=COMPOSICAO, HARMONIZACAO=HARMONIZACAO, ")
treino = troca(treino, "MIN_POS_VAL=MIN_POS_VAL, MONITOR=[LABELS[j] for j in monitor_idx], ",
                       "MIN_POS_VAL=MIN_POS_VAL, MONITOR={f: [LABELS[j] for j in mon[f]] for f in FONTES}, ")
treino = troca(treino, "PCT_FEMININO_REAL=float((dfs['train']['Sex'] == 'Female').mean()),",
                       "PCT_FEMININO_REAL=float((dfs['train']['Sex'] == 'Female').mean()), "
                       "PCT_BRAX_TREINO=float((dfs['train']['fonte'] == 'brax').mean()),")
code(treino)

md(r"""
## 5. Treinos

**Pode interromper quando precisar:** cada treino grava um checkpoint por rodada e retoma de onde parou. Depois de
interromper, reinicie a sessão e rode tudo de novo.
""")
code(r"""
for t in TREINOS:
    train_run(t['arch'], seed=t['seed'], extra_cfg=dict(CENARIO='misto'))
""")

md(r"""
## 6. Resumo rápido

AUC macro de teste por base (achados com ≥ 30 positivos no teste daquela base). A comparação completa com os Cenários
1 e 3 (AUC, TPR, FPR e métricas de *fairness* por sexo e idade, com intervalos) é feita depois, localmente, com as
predições.
""")
code(r"""
for d in sorted(OUT_DIR.glob('*_misto_*')):
    f = d / 'test_auc.csv'
    if f.exists():
        r = pd.read_csv(f); r = r[r.n_pos_teste >= 30]
        print(d.name, '|', ' | '.join(f'{b}: {g.AUC.mean():.4f} ({len(g)} achados)' for b, g in r.groupby('base')))
""")

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}, 'accelerator': 'GPU', 'colab': {'gpuType': 'A100'}}
nbf.write(nb, str(AQUI / 'cenario4_treino_misto.ipynb'))
print('ok')
