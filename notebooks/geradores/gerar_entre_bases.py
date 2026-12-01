"""Gera o notebook a partir deste script (python notebooks/geradores/gerar_entre_bases.py). Edite aqui e rode de novo. Atenção: o notebook gerado sai sem as saídas da execução no Colab."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Cenário 3 — avaliação entre bases (CheXpert ↔ BRAX)

**Pergunta:** um modelo treinado numa base funciona na outra? E as diferenças entre grupos (sexo e idade) mudam quando
o modelo é levado para outro hospital?

**O que este notebook faz:** só **inferência**, sem treino. Ele usa os modelos do Cenário 1 (seed 42) e roda:

| Modelo treinado em | Testado em |
|---|---|
| CheXpert | teste do CheXpert (na própria base, referência) e teste do BRAX |
| BRAX | teste do BRAX (na própria base, referência) e teste do CheXpert |

Os conjuntos de teste são os mesmos do Cenário 1 (split 70/10/20 por paciente, seed 42, só frontais).

**Conferência embutida:** antes de analisar, o notebook compara as predições na própria base com as que o treino
salvou (`test_predictions.csv`). Se não baterem, ele para com erro: isso pegaria um pré-processamento ou um
checkpoint diferente do usado no Cenário 1.

**Como rodar:** Colab com GPU T4, *Executar tudo*. Leva ~30–40 min, a maior parte copiando o zip do CheXpert
(~11 GB) e lendo as imagens de teste. Custo: ~4–5 unidades.

**Rodando de novo:** se as predições por imagem já estiverem em `entre_bases/predicoes/`, o notebook as reaproveita
(`REUSAR_PREDICOES = True`): não copia o zip, não lê imagens e não precisa de GPU; só refaz a análise (~5–10 min).

**Saídas** em `$TCC2_DRIVE/TCC2/entre_bases/`:
- `predicoes/`: predições por imagem (as do BRAX ficam só no Drive, por causa do termo de uso do PhysioNet);
- `resumo_entre_bases.csv`, `diferencas_entre_bases.csv` e `por_achado_entre_bases.csv`: só números agregados,
  que podem ir para o repositório.
""")

code(r"""
import os, sys, json, time, zipfile, threading, shutil, subprocess
from pathlib import Path
try:
    import google.colab  # noqa: F401
    EM_COLAB = True
except ImportError:
    EM_COLAB = False

# --- Modelos avaliados ----------------------------------------------------------------------------------------
# B0 é o principal. O ViT entra se ARCHS_AVAL incluir 'dinov3_vitb16' (confira antes qual execução do ViT no CheXpert
# é a oficial). O B4 usa 380 px e exigiria outro cache; ficou de fora.
ARCHS_AVAL = ['effb0']
RUN_SUFFIX = '_seed42_uones_frontal_pw50_esauc_reg'

REUSAR_PREDICOES = True   # usa as predições já salvas em predicoes/, se existirem todas (pula imagens e GPU)
N_BOOT     = 1000    # bootstrap por paciente (pareado entre os dois modelos testados na mesma base)
BOOT_SEED  = 2026
MIN_POS    = 30      # achado entra no AUC macro da base de teste se tiver >= 30 positivos nela
MIN_POS_GRUPO = 10   # e, dentro de um grupo, >= 10 positivos e >= 10 negativos
AGE_BINS, AGE_LABELS = [0, 20, 40, 60, 80, 200], ['0-19', '20-39', '40-59', '60-79', '80+']

LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
          'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other',
          'Fracture', 'Support Devices']

if EM_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    KALI = Path(os.environ.get('TCC2_DRIVE', '/content/drive/MyDrive/tcc2'))
    CFG = {
        'chexpert': dict(runs=KALI / 'TCC2' / 'chexpert', zip=KALI / 'chexpert.zip',
                         split=KALI / 'TCC2' / 'chexpert' / 'split_pacientes_seed42.csv'),
        'brax': dict(runs=KALI / 'physionet_org' / 'TCC2' / 'brax_effb0',
                     data=KALI / 'physionet_org' / 'files' / 'brax' / '1.1.0',
                     cache=KALI / 'physionet_org' / 'TCC2' / 'cache_brax_224',
                     split=KALI / 'physionet_org' / 'TCC2' / 'brax_effb0' / 'split_pacientes_seed42.csv'),
    }
    SAIDA = KALI / 'TCC2' / 'entre_bases'
    LIMITE_TESTE = None
else:
    # Teste local (sem BRAX): só CheXpert -> CheXpert numa amostra, para conferir carregamento e pré-processamento
    CFG = {'chexpert': dict(runs=Path(os.environ.get('RUNS_CHEXPERT', '/mnt/d/relatorio_chexpert_TCC2 (1)/chexpert')),
                            dados=Path('/mnt/d/archive (1)'),
                            split=Path.home() / 'tcc2_trabalho' / 'chexpert' / 'split_pacientes_seed42.csv')}
    SAIDA = Path(os.environ.get('SAIDA_TESTE', '/tmp/entre_bases_teste'))
    LIMITE_TESTE = int(os.environ.get('LIMITE_TESTE', 1500))
    N_BOOT = 50
    if os.environ.get('TESTE_DUAS_BASES'):   # só para testar a comparação entre modelos: uma 'base' cópia do CheXpert
        CFG['copia'] = dict(CFG['chexpert'])
(SAIDA / 'predicoes').mkdir(parents=True, exist_ok=True)
BASES = list(CFG)
ARQ_PRED = {(a, tr, te): SAIDA / 'predicoes' / f'{a}_treino_{tr}_teste_{te}.csv'
            for a in ARCHS_AVAL for tr in BASES for te in BASES}
REUSAR = REUSAR_PREDICOES and all(f.exists() for f in ARQ_PRED.values())
print('Bases disponíveis:', BASES, '| modelos:', ARCHS_AVAL, '| saída:', SAIDA)
print('Reaproveitando as predições salvas (sem imagens nem GPU).' if REUSAR else 'Vai ler as imagens e rodar a inferência.')
""")

code(r"""
if EM_COLAB:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0.20'], check=True)
import numpy as np
import pandas as pd
import torch, torch.nn as nn, timm
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
from torchvision.models import efficientnet_b0, efficientnet_b4

Image.MAX_IMAGE_PIXELS = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('torch', torch.__version__, '|', torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU')

ARCHS = {'effb0': dict(fonte='torchvision', nome='efficientnet_b0', img=224),
         'effb4': dict(fonte='torchvision', nome='efficientnet_b4', img=380),
         'dinov3_vitb16': dict(fonte='timm', nome='vit_base_patch16_dinov3.lvd1689m', img=224)}

def build_model(arch):
    # mesma arquitetura dos treinos; os pesos vêm do best.pt (pré-treino não é baixado)
    a = ARCHS[arch]
    if a['fonte'] == 'torchvision':
        model = {'efficientnet_b0': efficientnet_b0, 'efficientnet_b4': efficientnet_b4}[a['nome']](weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABELS))
    else:
        model = timm.create_model(a['nome'], pretrained=False, num_classes=len(LABELS))
    return model

def load_model(arch, base):
    d = CFG[base]['runs'] / f'{arch}{RUN_SUFFIX}'
    ck = torch.load(d / 'best.pt', map_location='cpu', weights_only=False)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    m = build_model(arch); m.load_state_dict(sd)
    return m.to(device).eval(), d

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

@torch.no_grad()
def predict(model, imgs, bs=128):
    # imgs: uint8 (N, H, W), já no tamanho do modelo; mesma normalização dos treinos (ImageNet, cinza -> 3 canais)
    out = []
    for i in tqdm(range(0, len(imgs), bs), desc='inferência', leave=False, mininterval=10):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
        x = ((x - MEAN) / STD).to(device)
        if device == 'cuda':
            with torch.autocast('cuda', dtype=torch.float16):
                lg = model(x.contiguous(memory_format=torch.channels_last))
        else:
            lg = model(x)
        out.append(torch.sigmoid(lg.float()).cpu().numpy())
    return np.concatenate(out)
""")

md(r"""
## 1. Conjuntos de teste

Cada base usa o **próprio** pré-processamento do treino (CheXpert: JPG em tons de cinza; BRAX: PNG de 8 ou 16 bits
normalizado para 0–255), redimensionado para 224 px com o mesmo filtro. Assim, o modelo vê a imagem da outra base do
jeito que ela seria preparada para ele.
""")

code(r"""
def load_img_chexpert(f, size=224):
    # igual ao treino do CheXpert: decodifica o JPEG já reduzido, converte para cinza e redimensiona (bilinear)
    with Image.open(f) as im:
        im.draft('L', (size * 2, size * 2)); im = im.convert('L')
        return np.asarray(im.resize((size, size), Image.BILINEAR, reducing_gap=3.0), dtype=np.uint8)

def meta_chexpert(csv):
    m = pd.read_csv(csv)
    m = m[m['Frontal/Lateral'] == 'Frontal'].copy()
    m['key'] = m['Path'].str.replace('CheXpert-v1.0-small/', '', regex=False)
    m['patient'] = m['key'].str.split('/').str[1]
    m['Age'] = m['Age'].where(m['Age'] >= 15)
    m['Sex'] = m['Sex'].where(m['Sex'].isin(['Male', 'Female']), 'Unknown')
    m[LABELS] = m[LABELS].fillna(0).replace(-1, 1).astype(np.float32)      # U-Ones, como no treino
    split = pd.read_csv(CFG['chexpert']['split'], dtype={'patient': str})
    m = m.merge(split, on='patient', how='left')
    return m[m['split'] == 'test'].reset_index(drop=True)

TESTE = {}
if 'chexpert' in BASES and not REUSAR:
    t0 = time.time()
    if EM_COLAB:
        local_zip = Path('/content/chexpert.zip')
        if not local_zip.exists():
            print('Copiando o zip do CheXpert para o disco do Colab (~5–10 min)...')
            shutil.copy(CFG['chexpert']['zip'], local_zip)
        z = zipfile.ZipFile(local_zip)
        csv_name = min((n for n in z.namelist() if n.endswith('train.csv')), key=len)
        prefixo = csv_name[:-len('train.csv')]
        with z.open(csv_name) as f:
            te = meta_chexpert(f)
        tl = threading.local()
        def ler(key):
            if not hasattr(tl, 'z'):
                tl.z = zipfile.ZipFile(local_zip)       # um handle por thread (ZipFile não é thread-safe)
            with tl.z.open(prefixo + key) as f:
                return load_img_chexpert(f)
    else:
        te = meta_chexpert(CFG['chexpert']['dados'] / 'train.csv')
        def ler(key):
            return load_img_chexpert(CFG['chexpert']['dados'] / key)
    if LIMITE_TESTE:
        te = te.sample(LIMITE_TESTE, random_state=0).reset_index(drop=True)
    with ThreadPoolExecutor(16) as ex:
        imgs = np.stack(list(tqdm(ex.map(ler, te['key']), total=len(te), desc='CheXpert: imagens de teste', mininterval=10)))
    te['id'] = te['Path']
    TESTE['chexpert'] = (te, imgs)
    if 'copia' in CFG:
        TESTE['copia'] = (te, imgs)
    print(f'CheXpert: {len(te)} imagens de teste, {te.patient.nunique()} pacientes ({(time.time() - t0) / 60:.1f} min)')

if 'brax' in BASES and not REUSAR:
    t0 = time.time()
    m = pd.read_csv(CFG['brax']['data'] / 'master_spreadsheet_update.csv')
    m['key'] = m['PngPath'].astype(str).str.replace('\\', '/', regex=False).str.lstrip('/')
    m['patient'] = m['PatientID'].astype(str)
    m['Sex'] = m['PatientSex'].map({'M': 'Male', 'F': 'Female', 'O': 'Other'}).fillna('Unknown')
    m['Age'] = m['PatientAge']
    vp = m['ViewPosition'].fillna('').astype(str).str.upper().str.strip()
    m['view_group'] = np.select([vp.isin(('PA', 'AP')), vp.isin(('L', 'LL', 'RL')), vp == ''],
                                ['frontal', 'lateral', 'sem_incidencia'], default='outra')
    m[LABELS] = m[LABELS].apply(pd.to_numeric, errors='coerce').fillna(0).replace(-1, 1).astype(np.float32)
    split = pd.read_csv(CFG['brax']['split'], dtype={'patient': str})
    m = m.merge(split, on='patient', how='left')
    fr = m[m['view_group'] == 'frontal'].reset_index(drop=True)          # mesma ordem do cache do treino
    idx = pd.read_csv(CFG['brax']['cache'] / 'index.csv')['key']
    assert idx.tolist() == fr['key'].tolist(), 'O cache do BRAX não corresponde às imagens frontais do CSV'
    sel = np.flatnonzero(fr['split'].to_numpy() == 'test')
    SHARD = 10_000; imgs = np.empty((len(sel), 224, 224), np.uint8); ok = np.ones(len(sel), bool)
    for s in tqdm(sorted(set(sel // SHARD)), desc='BRAX: lendo cache'):
        zz = np.load(CFG['brax']['cache'] / f'shard_{s:03d}.npz')
        q = np.flatnonzero(sel // SHARD == s)
        imgs[q] = zz['imgs'][sel[q] - s * SHARD]; ok[q] = zz['ok'][sel[q] - s * SHARD]
    te = fr.iloc[sel].reset_index(drop=True)
    if (~ok).any():
        print(f'BRAX: {(~ok).sum()} imagens ilegíveis no cache (removidas, como no treino)')
    te, imgs = te[ok].reset_index(drop=True), imgs[ok]
    te['id'] = te['PngPath']
    TESTE['brax'] = (te, imgs)
    print(f'BRAX: {len(te)} imagens de teste, {te.patient.nunique()} pacientes ({(time.time() - t0) / 60:.1f} min)')
""")

md(r"""
## 2. Inferência e conferência com o Cenário 1
""")

code(r"""
PRED = {}   # (arch, base_treino, base_teste) -> DataFrame com id, patient, Sex, Age, y_*, p_*
if REUSAR:
    for k, f in ARQ_PRED.items():
        PRED[k] = pd.read_csv(f, dtype={'id': str, 'patient': str, 'Age': str})
        print(f'{k[0]}: treino {k[1]} -> teste {k[2]}: {len(PRED[k])} imagens (predições salvas)')
for arch in ([] if REUSAR else ARCHS_AVAL):
    for b_tr in BASES:
        model, run_dir = load_model(arch, b_tr)
        for b_te in BASES:
            te, imgs = TESTE[b_te]
            t0 = time.time(); p = predict(model, imgs)
            df = te[['id', 'patient', 'Sex', 'Age']].copy()
            for j, l in enumerate(LABELS):
                df[f'y_{l}'] = te[l].to_numpy(); df[f'p_{l}'] = p[:, j]
            PRED[arch, b_tr, b_te] = df
            df.to_csv(ARQ_PRED[arch, b_tr, b_te], index=False)
            print(f'{arch}: treino {b_tr} -> teste {b_te}: {len(df)} imagens ({time.time() - t0:.0f} s)')
            if b_tr == b_te:
                # Conferência: a predição na própria base tem de reproduzir a do treino (Cenário 1)
                ref = pd.read_csv(run_dir / 'test_predictions.csv')
                ref['id'] = ref['Path'] if 'Path' in ref else ref['PngPath']
                j = df.merge(ref, on='id', suffixes=('', '_ref'))
                assert len(j) == len(df), f'{len(df) - len(j)} imagens de teste sem predição salva no Cenário 1'
                # Pequenas diferenças são esperadas (versão do Pillow na decodificação/redimensionamento e meia precisão);
                # um checkpoint ou pré-processamento errado derrubaria a correlação e mudaria o AUC
                dlab = max(np.abs(j[f'y_{l}'] - j[f'y_{l}_ref']).max() for l in LABELS)
                cor = min(np.corrcoef(j[f'p_{l}'], j[f'p_{l}_ref'])[0, 1] for l in LABELS)
                dauc = max(abs(roc_auc_score(j[f'y_{l}'], j[f'p_{l}']) - roc_auc_score(j[f'y_{l}'], j[f'p_{l}_ref']))
                           for l in LABELS if 0 < j[f'y_{l}'].sum() < len(j))
                print(f'   conferência com o Cenário 1: correlação mínima {cor:.5f}; maior diferença de AUC {dauc:.4f}; '
                      f'diferença mediana de probabilidade {np.median(np.abs(j[[f"p_{l}" for l in LABELS]].to_numpy() - j[[f"p_{l}_ref" for l in LABELS]].to_numpy())):.1e}')
                assert dlab == 0, 'Rótulos do teste diferentes do Cenário 1'
                assert cor > 0.999 and dauc < 0.003, 'Predições diferentes do Cenário 1: checkpoint ou pré-processamento não conferem'
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()
""")

md(r"""
## 3. Métricas por grupo, com intervalos

Para cada base de teste, comparamos o modelo **da própria base** com o modelo **da outra base**, nas mesmas imagens.

- **AUC macro:** média dos achados com ≥ 30 positivos na base de teste (o mesmo conjunto para os dois modelos).
  Nos grupos, vale a regra do Cenário 1: dentro de sexo ou de idade, só entram os achados com ≥ 10 positivos em
  **todos** os grupos do atributo, para que os grupos sejam comparados no mesmo conjunto de achados.
- **TPR e FPR:** no limiar de Youden escolhido na **validação da base onde o modelo foi treinado** (o modelo é
  levado "como está", sem reajuste para o novo hospital).
- **Intervalos de 95%:** bootstrap que sorteia pacientes do teste. O mesmo sorteio vale para os dois modelos,
  então a diferença "outra base − própria base" tem IC pareado.
""")

code(r"""
def add_grupos(df):
    df = df.copy()
    idade = pd.to_numeric(df['Age'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')   # BRAX: faixas de 5 anos
    df['faixa'] = pd.cut(idade, AGE_BINS, right=False, labels=AGE_LABELS).astype(object)
    return df

def limiares(arch, b_tr):
    v = pd.read_csv(CFG[b_tr]['runs'] / f'{arch}{RUN_SUFFIX}' / 'val_predictions.csv')
    th = {}
    for l in LABELS:
        y, p = v[f'y_{l}'].to_numpy(), v[f'p_{l}'].to_numpy()
        if 0 < y.sum() < len(y):
            fpr, tpr, t = roc_curve(y, p); th[l] = t[np.argmax(tpr - fpr)]
    return th

def auc_w(inv, nu, y, w):
    # AUC com pesos de bootstrap (empates contam meio), igual ao sklearn quando todos os pesos são 1
    wp, wn = w * y, w * (1 - y); Wp, Wn = wp.sum(), wn.sum()
    if Wp <= 0 or Wn <= 0:
        return np.nan
    bp = np.bincount(inv, weights=wp, minlength=nu); bn = np.bincount(inv, weights=wn, minlength=nu)
    return float((bp * (np.cumsum(bn) - bn + 0.5 * bn)).sum() / (Wp * Wn))

linhas, difs, por_achado, por_grupo_achado = [], [], [], []
for b_te in BASES:
    for arch in ARCHS_AVAL:
        mods = [b for b in BASES]                                  # modelos treinados em cada base
        dfs = {b_tr: add_grupos(PRED[arch, b_tr, b_te]) for b_tr in mods}
        base = dfs[b_te]
        grupos = {'todos': np.ones(len(base), bool),
                  'Female': base['Sex'].to_numpy() == 'Female', 'Male': base['Sex'].to_numpy() == 'Male',
                  **{f: base['faixa'].to_numpy() == f for f in AGE_LABELS}}
        Y = base[[f'y_{l}' for l in LABELS]].to_numpy() > 0.5
        elig = [k for k, l in enumerate(LABELS) if Y[:, k].sum() >= MIN_POS]
        # Mesma regra do Cenário 1 (avaliacao_equidade): dentro de um atributo, um achado só entra se tiver
        # >= MIN_POS_GRUPO positivos em TODOS os grupos do atributo. Assim todos os grupos (e as diferenças entre
        # eles) usam o mesmo conjunto de achados; senão, a composição de achados confunde a comparação.
        ATRIB = {'todos': ['todos'], 'sexo': ['Female', 'Male'], 'idade': AGE_LABELS}
        ks_atrib = {a: [k for k in elig if all(Y[grupos[g], k].sum() >= MIN_POS_GRUPO for g in gs)]
                    for a, gs in ATRIB.items()}
        ks_grupo = {g: ks_atrib[a] for a, gs in ATRIB.items() for g in gs}
        for a in ('sexo', 'idade'):
            print(f'teste {b_te}, {a}: {len(ks_atrib[a])} achados comparáveis entre todos os grupos: '
                  f'{[LABELS[k] for k in ks_atrib[a]]}')
        pac = pd.factorize(base['patient'])[0]; npac = pac.max() + 1
        th = {b_tr: limiares(arch, b_tr) for b_tr in mods}
        # pré-cálculo: para cada modelo, grupo e achado elegível no grupo
        pre = {}
        for b_tr in mods:
            P = dfs[b_tr][[f'p_{l}' for l in LABELS]].to_numpy()
            for g, mk in grupos.items():
                ii = np.flatnonzero(mk)
                for k in ks_grupo[g]:
                    y = Y[ii, k]
                    s = P[ii, k]; u, inv = np.unique(s, return_inverse=True)
                    pr = s >= th[b_tr].get(LABELS[k], np.inf)
                    pre[b_tr, g, k] = (ii, inv, len(u), y.astype(float), pr)
        # só achados avaliáveis nos dois modelos em cada grupo (igual por construção, mas garante a comparação)
        def metricas(w):
            out = {}
            for (b_tr, g, k), (ii, inv, nu, y, pr) in pre.items():
                wi = w[ii]
                out[b_tr, g, k] = (auc_w(inv, nu, y, wi), (wi * y * pr).sum() / (wi * y).sum(),
                                   (wi * (1 - y) * pr).sum() / (wi * (1 - y)).sum())
            return out
        def macro(out):
            M = {}
            for b_tr in mods:
                for g in grupos:
                    ks = [k for k in ks_grupo[g] if (b_tr, g, k) in out]
                    if ks:
                        M[b_tr, g] = np.nanmean([[out[b_tr, g, k][i] for i in range(3)] for k in ks], axis=0)
            return M
        ponto = metricas(np.ones(len(base))); Mp = macro(ponto)
        rng = np.random.default_rng(BOOT_SEED); BT = []
        for _ in tqdm(range(N_BOOT), desc=f'{arch}, teste {b_te}: bootstrap', mininterval=10):
            w = rng.multinomial(npac, np.full(npac, 1 / npac))[pac].astype(float)
            BT.append(macro(metricas(w)))
        def ic(f):
            v = np.array([f(b) for b in BT], dtype=float); v = v[np.isfinite(v)]
            return np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
        for (b_tr, g), v in Mp.items():
            for i, met in enumerate(['AUC', 'TPR', 'FPR']):
                lo, hi = ic(lambda b: b.get((b_tr, g), [np.nan] * 3)[i])
                linhas.append(dict(arch=arch, teste=b_te, treino=b_tr, grupo=g, metrica=met, valor=v[i], ic_inf=lo, ic_sup=hi,
                                   n_imagens=int(grupos[g].sum())))
        # diferenças: entre grupos (dentro de cada modelo) e entre modelos (outra base − própria base)
        pares = [('Female', 'Male'), ('80+', '40-59'), ('0-19', '40-59'), ('20-39', '40-59'), ('60-79', '40-59')]
        for b_tr in mods:
            for g1, g0 in pares:
                if (b_tr, g1) in Mp and (b_tr, g0) in Mp:
                    for i, met in enumerate(['AUC', 'TPR', 'FPR']):
                        lo, hi = ic(lambda b: b[b_tr, g1][i] - b[b_tr, g0][i] if (b_tr, g1) in b and (b_tr, g0) in b else np.nan)
                        difs.append(dict(arch=arch, teste=b_te, treino=b_tr, comparacao=f'{g1} − {g0}', metrica=met,
                                         valor=Mp[b_tr, g1][i] - Mp[b_tr, g0][i], ic_inf=lo, ic_sup=hi))
        outras = [b for b in mods if b != b_te]
        for g in (grupos if outras else []):
            outra = outras[0]
            if (outra, g) in Mp and (b_te, g) in Mp:
                for i, met in enumerate(['AUC', 'TPR', 'FPR']):
                    lo, hi = ic(lambda b: b[outra, g][i] - b[b_te, g][i] if (outra, g) in b and (b_te, g) in b else np.nan)
                    difs.append(dict(arch=arch, teste=b_te, treino=f'{outra} − {b_te}', comparacao=f'outra base − própria, grupo {g}',
                                     metrica=met, valor=Mp[outra, g][i] - Mp[b_te, g][i], ic_inf=lo, ic_sup=hi))
        for (b_tr, g, k), v in ponto.items():
            por_grupo_achado.append(dict(arch=arch, teste=b_te, treino=b_tr, grupo=g, achado=LABELS[k],
                                         n_pos=int(Y[grupos[g], k].sum()), auc=v[0], tpr=v[1], fpr=v[2]))
        for b_tr in mods:
            for k in elig:
                if (b_tr, 'todos', k) in ponto:
                    por_achado.append(dict(arch=arch, teste=b_te, treino=b_tr, achado=LABELS[k], n_pos=int(Y[:, k].sum()),
                                           auc=ponto[b_tr, 'todos', k][0]))
        # o AUC próprio tem de bater com o sklearn
        for (b_tr, g, k), (ii, inv, nu, y, pr) in list(pre.items())[:50]:
            P = dfs[b_tr][f'p_{LABELS[k]}'].to_numpy()[ii]
            assert abs(roc_auc_score(y, P) - ponto[b_tr, g, k][0]) < 1e-9
        print(f'{arch}, teste {b_te}: {len(elig)} achados elegíveis: {[LABELS[k] for k in elig]}')

R = pd.DataFrame(linhas); D = pd.DataFrame(difs); A = pd.DataFrame(por_achado); G = pd.DataFrame(por_grupo_achado)
R.to_csv(SAIDA / 'resumo_entre_bases.csv', index=False)
D.to_csv(SAIDA / 'diferencas_entre_bases.csv', index=False)
A.to_csv(SAIDA / 'por_achado_entre_bases.csv', index=False)
G.to_csv(SAIDA / 'por_grupo_achado_entre_bases.csv', index=False)
print('Tabelas agregadas salvas em', SAIDA)
""")

md(r"""
## 4. Resultados
""")

code(r"""
fmt = lambda r: f"{r.valor:.3f} ({r.ic_inf:.3f} a {r.ic_sup:.3f})"

# Conferência: na própria base, as diferenças entre grupos têm de bater com as do Cenário 1 (avaliacao_equidade)
for arch in ARCHS_AVAL:
    for b in BASES:
        f = CFG[b]['runs'] / 'avaliacao' / 'X_frontal_pw50_esauc_reg' / 'metricas_bootstrap.csv'
        if not f.exists():
            print(f'(sem {f} para conferir)'); continue
        c1 = pd.read_csv(f)
        c1 = c1[(c1.treino == f'{arch}{RUN_SUFFIX}') & (c1.metrica == 'dif_auc_macro')].set_index('grupo')['valor']
        for comp in ('Female − Male', '80+ − 40-59'):
            v = D[(D.arch == arch) & (D.teste == b) & (D.treino == b) & (D.comparacao == comp) & (D.metrica == 'AUC')].valor
            if comp in c1 and len(v):
                print(f'{arch}, {b}, {comp}: aqui {v.iloc[0]:+.4f} | Cenário 1 {c1[comp]:+.4f}')
                assert abs(v.iloc[0] - c1[comp]) < 0.003, 'Diferença entre grupos não confere com o Cenário 1'
for arch in ARCHS_AVAL:
    print(f'\n=== {arch}: AUC macro, IC 95% ===')
    t = R[(R.arch == arch) & (R.metrica == 'AUC') & R.grupo.isin(['todos', 'Female', 'Male', '40-59', '80+'])].copy()
    t['txt'] = t.apply(fmt, axis=1)
    print(t.pivot_table(index=['teste', 'treino'], columns='grupo', values='txt', aggfunc='first')
           [['todos', 'Female', 'Male', '40-59', '80+']].to_string())
    print(f'\n=== {arch}: diferenças entre grupos (dentro de cada modelo) ===')
    d = D[(D.arch == arch) & D.comparacao.isin(['Female − Male', '80+ − 40-59'])].copy(); d['txt'] = d.apply(fmt, axis=1)
    print(d.pivot_table(index=['teste', 'treino', 'comparacao'], columns='metrica', values='txt', aggfunc='first').to_string())
    print(f'\n=== {arch}: perda ao levar o modelo para a outra base (outra − própria) ===')
    d = D[(D.arch == arch) & D.comparacao.str.startswith('outra base') & (D.metrica == 'AUC')].copy(); d['txt'] = d.apply(fmt, axis=1)
    print(d[['teste', 'comparacao', 'txt']].to_string(index=False))
""")

code(r"""
import matplotlib.pyplot as plt
AZUL, LARANJA, TINTA2, GRADE, FUNDO = '#2a78d6', '#eb6834', '#52514e', '#e6e5e1', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': FUNDO, 'axes.facecolor': FUNDO, 'axes.edgecolor': GRADE, 'axes.grid': True,
                     'grid.color': GRADE, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
arch = ARCHS_AVAL[0]
fig, axs = plt.subplots(1, len(BASES), figsize=(5.5 * len(BASES), 3.8), sharey=True, squeeze=False)
for ax, b_te in zip(axs[0], BASES):
    for b_tr, cor in zip(BASES, (AZUL, LARANJA)):
        t = R[(R.arch == arch) & (R.metrica == 'AUC') & (R.teste == b_te) & (R.treino == b_tr) & R.grupo.isin(AGE_LABELS)]
        t = t.set_index('grupo').reindex(AGE_LABELS).dropna(subset=['valor'])
        x = [AGE_LABELS.index(g) for g in t.index]
        ax.errorbar(x, t.valor, yerr=[t.valor - t.ic_inf, t.ic_sup - t.valor], color=cor, lw=2, marker='o', ms=7,
                    label=f'treinado no {b_tr}' + (' (própria base)' if b_tr == b_te else ''))
    ax.set_xticks(range(len(AGE_LABELS)), AGE_LABELS); ax.set_title(f'Teste no {b_te}', loc='left', fontweight='bold')
    ax.legend(loc='lower left')
axs[0][0].set_ylabel('AUC macro')
fig.suptitle(f'{arch}: AUC por faixa etária, modelo da própria base × da outra base', x=0.01, ha='left', fontweight='bold')
plt.tight_layout(); plt.show()
""")

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}, 'accelerator': 'GPU', 'colab': {'gpuType': 'T4'}}
nbf.write(nb, str(Path(__file__).resolve().parents[1] / 'cenario3_entre_bases.ipynb'))
print('ok')
