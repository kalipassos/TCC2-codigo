"""Código comum da ablação da receita de treino (escada de tratamentos E0 a E5).

Porte dos notebooks, não reescrita:
- CheXpert: notebooks/treino_chexpert_arquiteturas.ipynb (células 2, 3, 5, 6, 8 e 10);
- BRAX: notebooks/treino_brax_arquiteturas.ipynb (células 3, 4, 6, 7, 9 e 11);
- Cenário 2: notebooks/cenario2_larrazabal_chexpert.ipynb (células 2, 10 e 12).
As diferenças entre os laços do CheXpert (rodadas) e do BRAX (épocas) estão em experimentos/DIFERENCAS.md e são
preservadas aqui. O que muda em relação aos notebooks é só o que a escada pede: rótulos com três estados, máscara do
rótulo incerto, pos_weight opcional, aumento de dados opcional e peso de amostra (E4).
"""
import os

# AMD/ROCm (RX 9070 XT): a busca NORMAL do MIOpen é ~1,5-2x mais rápida que FAST nas CNNs (B0: 633 vs 433 img/s).
os.environ.setdefault('MIOPEN_FIND_MODE', 'NORMAL')

import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent

# --- Caminhos (podem ser trocados por variáveis de ambiente) --------------------------------------------------
TRABALHO = Path(os.environ.get('TCC2_TRABALHO', str(Path(__file__).resolve().parents[1] / 'trabalho')))
CHEXPERT_DADOS = Path(os.environ.get('TCC2_CHEXPERT', str(Path(__file__).resolve().parents[1] / 'dados' / 'chexpert')))
BRAX_CSV = Path(os.environ.get('TCC2_BRAX_CSV', TRABALHO / 'dados/brax/master_spreadsheet_update.csv'))
BRAX_SHARDS = Path(os.environ.get('TCC2_BRAX_SHARDS', TRABALHO / 'dados/brax/cache_brax_224'))
CACHE = TRABALHO / 'cache'
SPLITS = {'chexpert': RAIZ / 'cenario1/chexpert/split_pacientes_seed42.csv',
          'brax': RAIZ / 'cenario1/brax/split_pacientes_seed42.csv'}
PATH_PREFIX = 'CheXpert-v1.0-small/'

LABELS = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion',
          'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion',
          'Pleural Other', 'Fracture', 'Support Devices']
EXPORT_COLS = {'chexpert': ['Path', 'patient', 'Sex', 'Age', 'AP/PA', 'view_group'],
               'brax': ['PngPath', 'patient', 'AccessionNumber', 'Sex', 'Age', 'ViewPosition', 'view_group',
                        'Manufacturer']}
AGE_BINS, AGE_LABELS = [0, 20, 40, 60, 80, 200], ['0-19', '20-39', '40-59', '60-79', '80+']

# mem_img: memória de treino por imagem (GB, com AMP); define o micro-lote automático (CheXpert). No BRAX o micro-lote
# era fixo por arquitetura e dá o mesmo valor numa GPU de 16 GB (B0 128, ViT 64).
ARCHS = {
    'effb0':         dict(fonte='torchvision', nome='efficientnet_b0', img=224, mem_img=0.075, micro_brax=128),
    'dinov3_vitb16': dict(fonte='timm', nome='vit_base_patch16_dinov3.lvd1689m', img=224, mem_img=0.185, micro_brax=64),
}

# Cronograma de cada base, exatamente como nos notebooks. Unidade = rodada (CheXpert) ou época (BRAX).
CRONOGRAMA = {
    'chexpert': dict(modo='rodadas', por_epoca=4, max_epocas=25, min_unidades=8, paciencia=6, sched_paciencia=2,
                     aquecimento=1),
    'cenario2': dict(modo='rodadas', por_epoca=2, max_epocas=25, min_unidades=8, paciencia=6, sched_paciencia=2,
                     aquecimento=1),
    # Cenário 2b (idade): notebooks/cenario2b_idade_chexpert.ipynb, células 2 e 12 (20 mil imagens, 2 rodadas por época)
    'cenario2b': dict(modo='rodadas', por_epoca=2, max_epocas=34, min_unidades=11, paciencia=8, sched_paciencia=3,
                      aquecimento=1),
    'brax':     dict(modo='epocas', por_epoca=1, max_epocas=50, min_unidades=8, paciencia=6, sched_paciencia=2,
                     aquecimento=1),
}
SPLIT_SEED = 42
BATCH_SIZE = 128
LR, LR_BACKBONE, WEIGHT_DECAY = 1e-4, 1e-5, 1e-2
MIN_POS_VAL = 20
NUM_WORKERS = 2
SHARD = 10_000

# Cenário 2 (Larrazabal): mesmo tamanho de treino e mesma montagem por paciente do notebook do Cenário 2
N_TREINO_C2 = 27_147
N_TREINO_C2B, FAIXA_JOVEM_C2B, FAIXA_IDOSA_C2B = 20_000, '40-59', '80+'

DEGRAUS = {   # tabela 2.1 do plano
    'E0': dict(incerteza='ignorar', pos_weight=False, aumento=False, reponderar='nenhum'),
    'E1': dict(incerteza='ignorar', pos_weight=True, aumento=False, reponderar='nenhum'),
    'E2': dict(incerteza='ones', pos_weight=True, aumento=False, reponderar='nenhum'),
    'E3': dict(incerteza='ones', pos_weight=True, aumento=True, reponderar='nenhum'),
    'E4': dict(incerteza='ones', pos_weight=True, aumento=False, reponderar='sexo_faixa'),
    # E5 (teste causal): o E4 condicionado ao rótulo (pesos_condicionais)
    'E5': dict(incerteza='ones', pos_weight=True, aumento=False, reponderar='sexo_faixa_rotulo'),
}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def nome_treino(arch, seed, degrau, incerteza, pos_weight, aumento, reponderar, cenario2_prop=None, cenario2_rep=None,
                pos_weight_max=50, cenario2b_prop=None, cenario2b_rep=None):
    if cenario2b_prop is not None:
        return f'{arch}_idoso{int(round(cenario2b_prop * 100)):03d}_rep{cenario2b_rep}_{degrau}'
    if cenario2_prop is not None:
        return f'{arch}_fem{int(round(cenario2_prop * 100)):03d}_rep{cenario2_rep}_{degrau}'
    return (f'{arch}_seed{seed}_{degrau}_u{incerteza}_pw{pos_weight_max if pos_weight else 0}'
            f'_aug{int(aumento)}_rw{reponderar}')


def faixa_de(age):
    # mesma conversão de notebooks/analise_hipoteses_vies.py (BRAX: faixas de 5 anos, '85 or more' -> 85)
    idade = pd.to_numeric(pd.Series(age).astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    return pd.cut(idade, AGE_BINS, right=False, labels=AGE_LABELS).astype(object).to_numpy()


# --- Metadados e rótulos -----------------------------------------------------------------------------------------
def carregar_meta(base):
    """Imagens frontais da base com split, metadados e rótulos brutos (`yraw_*`: -1, 0, 1 ou NaN)."""
    if base == 'chexpert':
        m = pd.read_csv(CHEXPERT_DADOS / 'train.csv')
        m = m[m['Frontal/Lateral'] == 'Frontal'].copy()
        m['key'] = m['Path'].str.replace(PATH_PREFIX, '', regex=False)
        m['img_path'] = [str(CHEXPERT_DADOS / k) for k in m['key']]
        m['patient'] = m['key'].str.split('/').str[1]
        m['view_group'] = m['AP/PA'].where(m['AP/PA'].isin(['AP', 'PA']), 'outra')
        m['Age'] = m['Age'].where(m['Age'] >= 15)   # idade 0 = erro de registro (3 imagens)
        m['Sex'] = m['Sex'].where(m['Sex'].isin(['Male', 'Female']), 'Unknown')
        raw = m[LABELS].astype(float)
    else:
        m = pd.read_csv(BRAX_CSV)
        m['key'] = m['PngPath'].astype(str).str.replace('\\', '/', regex=False).str.lstrip('/')
        m['patient'] = m['PatientID'].astype(str)
        m['Sex'] = m['PatientSex'].map({'M': 'Male', 'F': 'Female', 'O': 'Other'}).fillna('Unknown')
        m['Age'] = m['PatientAge']
        vp = m['ViewPosition'].fillna('').astype(str).str.upper().str.strip()
        m['view_group'] = np.select([vp.isin(('PA', 'AP')), vp.isin(('L', 'LL', 'RL')), vp == ''],
                                    ['frontal', 'lateral', 'sem_incidencia'], default='outra')
        raw = m[LABELS].apply(pd.to_numeric, errors='coerce')
        m = m[m['view_group'] == 'frontal'].copy()
        raw = raw.loc[m.index]
    for l in LABELS:
        m[f'yraw_{l}'] = raw[l].to_numpy()
    split = pd.read_csv(SPLITS[base], dtype={'patient': str})
    m = m.merge(split, on='patient', how='left').reset_index(drop=True)
    assert m['split'].notna().all(), f'Há pacientes fora do split salvo ({SPLITS[base]})'
    m['faixa'] = faixa_de(m['Age'])
    return m


def rotulos(m, politica):
    """(y, máscara) a partir dos rótulos brutos. Vazio -> 0 (máscara 1); -1 conforme a política."""
    raw = m[[f'yraw_{l}' for l in LABELS]].to_numpy(np.float64)
    y = np.nan_to_num(raw, nan=0.0)
    mask = np.ones_like(y, dtype=np.float32)
    inc = y == -1
    if politica == 'ones':
        y[inc] = 1
    elif politica == 'zeros':
        y[inc] = 0
    elif politica == 'ignorar':
        y[inc] = 0; mask[inc] = 0
    else:
        raise ValueError(politica)
    return y.astype(np.float32), mask


def limitar_pacientes(m, n):
    # mesmo sorteio do LIMITE_PACIENTES dos notebooks (pacientes ordenados, random_state = SPLIT_SEED)
    keep = pd.Series(sorted(m['patient'].unique())).sample(n, random_state=SPLIT_SEED)
    return m[m['patient'].isin(set(keep))].reset_index(drop=True)


# --- Cache das imagens (uint8, memmap) ---------------------------------------------------------------------------
def _load_jpg(path, size):
    from PIL import Image
    for attempt in range(3):
        try:
            with Image.open(path) as im:
                im.draft('L', (size * 2, size * 2))
                im = im.convert('L')
                return np.asarray(im.resize((size, size), Image.BILINEAR, reducing_gap=3.0), dtype=np.uint8), True
        except Exception as e:
            err = e; time.sleep(0.5 * (attempt + 1))
    print('Falha:', path, err)
    return np.zeros((size, size), np.uint8), False


def cache_chexpert(m, size=224):
    d = CACHE / f'chexpert_frontal_{size}'; d.mkdir(parents=True, exist_ok=True)
    index = d / 'index.csv'
    if index.exists():
        assert pd.read_csv(index)['key'].tolist() == m['key'].tolist(), \
            f'O cache {d} foi gerado com outro conjunto de imagens.'
    else:
        m[['key']].to_csv(index, index=False)
    n = len(m); mm_path, ok_path = d / 'images.npy', d / 'ok.npy'
    if not (mm_path.exists() and ok_path.exists()):
        for f in d.glob('bloco_*.ok'):
            f.unlink()
        np.lib.format.open_memmap(str(mm_path), mode='w+', dtype=np.uint8, shape=(n, size, size)).flush()
        np.save(ok_path, np.zeros(n, bool))
    paths = m['img_path'].tolist(); n_shards = (n + SHARD - 1) // SHARD
    todo = [s for s in range(n_shards) if not (d / f'bloco_{s:03d}.ok').exists()]
    if todo:
        mm = np.load(mm_path, mmap_mode='r+'); ok = np.load(ok_path)
        for s in todo:
            a, b = s * SHARD, min((s + 1) * SHARD, n)
            log(f'cache {size}px: bloco {s + 1}/{n_shards}')
            with ThreadPoolExecutor(16) as ex:
                out = list(ex.map(lambda p: _load_jpg(p, size), paths[a:b]))
            mm[a:b] = np.stack([o[0] for o in out]); ok[a:b] = [o[1] for o in out]
            mm.flush(); np.save(ok_path, ok); (d / f'bloco_{s:03d}.ok').touch()
        del mm
    return np.load(ok_path), mm_path


def cache_brax(m, size=224):
    # junta os shards do Drive (physionet_org/TCC2/cache_brax_224) num memmap local, uma vez
    d = CACHE / f'brax_frontal_{size}'; d.mkdir(parents=True, exist_ok=True)
    idx_shards = pd.read_csv(BRAX_SHARDS / 'index.csv')['key'].tolist()
    assert idx_shards == m['key'].tolist(), 'A ordem do index.csv do cache do BRAX não coincide com as frontais'
    mm_path, ok_path = d / 'images.npy', d / 'ok.npy'
    if not ok_path.exists():
        n = len(m); n_shards = (n + SHARD - 1) // SHARD
        mm = np.lib.format.open_memmap(str(mm_path), mode='w+', dtype=np.uint8, shape=(n, size, size))
        oks = []
        for s in range(n_shards):
            z = np.load(BRAX_SHARDS / f'shard_{s:03d}.npz')
            mm[s * SHARD:s * SHARD + len(z['imgs'])] = z['imgs']; oks.append(z['ok'])
        mm.flush(); del mm
        ok = np.concatenate(oks); assert len(ok) == n
        np.save(str(ok_path) + '.tmp.npy', ok); os.replace(str(ok_path) + '.tmp.npy', ok_path)
    return np.load(ok_path), mm_path


def meta_com_cache(base):
    """Metadados das frontais + índice no cache, sem as imagens ilegíveis (como nos notebooks)."""
    m = carregar_meta(base)
    ok, mm_path = (cache_chexpert if base == 'chexpert' else cache_brax)(m)
    m['cache_idx'] = np.arange(len(m))
    if (~ok).any():
        log(f'{base}: removendo {(~ok).sum()} imagens ilegíveis')
    return m[ok].reset_index(drop=True), mm_path


# --- Cenário 2: conjuntos de treino com proporção controlada de sexo (porte da célula 12) -------------------------
def conjunto_treino_c2(m, prop, rep, n_treino=N_TREINO_C2):
    treino = m[(m['split'] == 'train') & m['Sex'].isin(['Female', 'Male'])]
    img_por_pac = treino.groupby('patient').size()
    sexo_pac = treino.groupby('patient')['Sex'].first()

    def pacientes_ate(fila, alvo):
        if alvo <= 0:
            return []
        acum = img_por_pac.loc[fila].to_numpy().cumsum()
        return list(fila[:int(np.searchsorted(acum, alvo)) + 1])

    rng = np.random.default_rng(1000 + rep)
    fem = rng.permutation(sexo_pac.index[sexo_pac == 'Female'].to_numpy())
    mas = rng.permutation(sexo_pac.index[sexo_pac == 'Male'].to_numpy())
    alvo_f = round(prop * n_treino)
    return set(pacientes_ate(fem, alvo_f)) | set(pacientes_ate(mas, n_treino - alvo_f))


# --- Cenário 2b: conjuntos de treino com proporção controlada de 80+ (porte da célula 12 do notebook 2b) ----------
def conjunto_treino_c2b(m, prop, rep, n_treino=N_TREINO_C2B):
    """Caminhos (`Path`) das imagens de treino. Só entram imagens das faixas 40-59 e 80+ (as outras imagens do mesmo
    paciente ficam de fora), pacientes presentes nas duas faixas são excluídos, e o sexo fica em 50% em cada faixa."""
    tr = m[(m['split'] == 'train') & m['Sex'].isin(['Female', 'Male']) & m['Age'].notna()].copy()
    # a faixa do notebook usa limites fechados à direita sobre a idade inteira: igual a faixa_de para idades >= 15
    eleg = tr[tr['faixa'].isin([FAIXA_JOVEM_C2B, FAIXA_IDOSA_C2B])]
    nas_duas = eleg.groupby('patient')['faixa'].nunique()
    eleg = eleg[~eleg['patient'].isin(set(nas_duas.index[nas_duas > 1]))]
    img_por_pac = eleg.groupby('patient').size()
    info = eleg.groupby('patient')[['faixa', 'Sex']].first()

    def pacientes_ate(fila, alvo):
        if alvo <= 0:
            return []
        acum = img_por_pac.loc[fila].to_numpy().cumsum()
        return list(fila[:int(np.searchsorted(acum, alvo)) + 1])

    rng = np.random.default_rng(2000 + rep); pacientes = set()
    for faixa, alvo in ((FAIXA_IDOSA_C2B, prop * n_treino), (FAIXA_JOVEM_C2B, (1 - prop) * n_treino)):
        for sexo in ('Female', 'Male'):
            fila = rng.permutation(info.index[(info['faixa'] == faixa) & (info['Sex'] == sexo)].to_numpy())
            pacientes |= set(pacientes_ate(fila, round(alvo / 2)))
    return set(eleg.loc[eleg['patient'].isin(pacientes), 'Path'])


# --- Reponderação demográfica (E4, seção 5.5) ----------------------------------------------------------------------
def pesos_demograficos(df, modo='sexo_faixa', peso_max=10.0):
    """Peso por imagem: w_g = (N/K)/N_g, cortado em [1/peso_max, peso_max] e renormalizado para média 1 no treino.
    Imagens com sexo (ou faixa, no modo sexo_faixa) desconhecido ficam com peso 1."""
    sexo = df['Sex'].to_numpy()
    faixa = df['faixa'].to_numpy() if 'faixa' in df else faixa_de(df['Age'])
    conhecido = np.isin(sexo, ['Female', 'Male'])
    if modo == 'sexo_faixa':
        conhecido &= pd.notna(faixa)
        grupo = np.where(conhecido, pd.Series(sexo).astype(str) + '|' + pd.Series(faixa).astype(str), None)
    elif modo == 'sexo':
        grupo = np.where(conhecido, sexo, None)
    else:
        raise ValueError(modo)
    w = np.ones(len(df), np.float64)
    if not conhecido.any():
        return w.astype(np.float32), {}
    cont = pd.Series(grupo[conhecido]).value_counts()
    N, K = conhecido.sum(), len(cont)
    wg = np.clip((N / K) / cont, 1 / peso_max, peso_max)
    w[conhecido] = wg.loc[grupo[conhecido]].to_numpy()
    w[conhecido] *= N / w[conhecido].sum()   # média 1 no treino (os desconhecidos já valem 1)
    tabela = {g: dict(n=int(cont[g]), peso=float(w[conhecido][grupo[conhecido] == g][0])) for g in cont.index}
    return w.astype(np.float32), tabela


def pesos_condicionais(df, y, mascara, modo='sexo_faixa', peso_max=10.0):
    """E5: reponderação condicional ao rótulo (Kamiran & Calders, 2012), por imagem e por rótulo:
    w(g, k, v) = P(g) P(y_k = v) / P(g, y_k = v), contado nas entradas válidas (máscara) do treino. Remove a associação
    entre o grupo g e cada rótulo k (P(y_k | g) passa a ser igual a P(y_k) em todos os grupos), que é o que o E4 (peso
    só por grupo) não faz. Mesmos grupos, corte [1/peso_max, peso_max] e imagens de grupo desconhecido (peso 1) do E4;
    renormalizado para média 1 por rótulo nas entradas válidas. Devolve uma matriz (N, rótulos)."""
    sexo = df['Sex'].to_numpy()
    faixa = df['faixa'].to_numpy() if 'faixa' in df else faixa_de(df['Age'])
    conhecido = np.isin(sexo, ['Female', 'Male'])
    if modo == 'sexo_faixa_rotulo':
        conhecido &= pd.notna(faixa)
        grupo = np.where(conhecido, pd.Series(sexo).astype(str) + '|' + pd.Series(faixa).astype(str), None)
    elif modo == 'sexo_rotulo':
        grupo = np.where(conhecido, sexo, None)
    elif modo == 'faixa_rotulo':
        conhecido = pd.notna(faixa)
        grupo = np.where(conhecido, pd.Series(faixa).astype(str), None)
    else:
        raise ValueError(modo)
    v = (np.asarray(y) > 0.5).astype(np.int8); valido = np.asarray(mascara) > 0
    W = np.ones(v.shape, np.float64); tabela = {}
    gs = pd.unique(grupo[conhecido])
    for k in range(v.shape[1]):
        ok = conhecido & valido[:, k]; n = ok.sum()
        for val in (0, 1):
            p_v = (v[ok, k] == val).mean()
            for g in gs:
                sel = ok & (grupo == g); p_g = sel.sum() / n
                sv = sel & (v[:, k] == val); p_gv = sv.sum() / n
                if p_gv > 0:
                    W[sv, k] = np.clip(p_g * p_v / p_gv, 1 / peso_max, peso_max)
        todos = valido[:, k]
        W[todos, k] *= todos.sum() / W[todos, k].sum()
        tabela[LABELS[k]] = {g: dict(pos=float(W[ok & (grupo == g) & (v[:, k] == 1), k].mean()) if (ok & (grupo == g) & (v[:, k] == 1)).any() else None,
                                     neg=float(W[ok & (grupo == g) & (v[:, k] == 0), k].mean()) if (ok & (grupo == g) & (v[:, k] == 0)).any() else None)
                             for g in sorted(gs)}
    return W.astype(np.float32), tabela


# --- Perda (seção 5.3) ---------------------------------------------------------------------------------------------
def perda(logits, y, mascara, pos_weight=None, peso_amostra=None, denominador=None):
    """BCE com máscara e peso de amostra. Com máscara toda 1 e sem peso = BCEWithLogitsLoss(pos_weight) (média).
    `peso_amostra`: (N,) por imagem (E4) ou (N, rótulos) por imagem e rótulo (E5).
    `denominador`: soma dos pesos válidos do lote efetivo inteiro (micro-lotes)."""
    import torch.nn.functional as F
    l = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction='none')
    w = mascara if peso_amostra is None else mascara * (peso_amostra[:, None] if peso_amostra.dim() == 1 else peso_amostra)
    if denominador is None:
        denominador = w.sum().clamp_min(1)
    return (l * w).sum() / denominador


def calc_pos_weight(y, mask, teto=50.0):
    # min(neg/pos, teto) por achado, contado só nas entradas válidas (no E2 é idêntico ao dos notebooks)
    pos = (y * mask).sum(0); neg = ((1 - y) * mask).sum(0)
    return np.minimum(neg / np.maximum(pos, 1), teto).astype(np.float32)


def per_class_auc(y, p):
    from sklearn.metrics import roc_auc_score
    return [roc_auc_score(y[:, j], p[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan for j in range(y.shape[1])]


def micro_lote(base, arch, gpu_mem):
    a = ARCHS[arch]
    if base == 'brax':
        return a['micro_brax']
    cap = int(0.8 * gpu_mem / a['mem_img']); m = 1   # maior potência de 2 em ~80% da memória (notebook CheXpert)
    while m * 2 <= min(cap, BATCH_SIZE):
        m *= 2
    return m


def construir_modelo(arch, device, mem_fmt, pretrained=True):
    import torch.nn as nn
    a = ARCHS[arch]
    if a['fonte'] == 'torchvision':
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABELS))
        head = model.classifier
    else:
        import timm
        model = timm.create_model(a['nome'], pretrained=pretrained, num_classes=len(LABELS))
        head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return model.to(device, memory_format=mem_fmt), backbone, list(head.parameters())


def preprocessador(device, mem_fmt, aumento=False):
    """uint8 (B,H,W) -> float normalizado ImageNet (B,3,H,W); aumento leve só no treino (igual aos notebooks)."""
    import torch
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def gpu_batch(x, train=False):
        x = x.to(device, non_blocking=True).float().div_(255).unsqueeze(1)
        if train and aumento:   # rotação ±10°, escala e translação ±5%, sem espelhamento
            B = x.shape[0]
            ang = torch.empty(B, device=device).uniform_(-10, 10).deg2rad()
            sc = torch.empty(B, device=device).uniform_(0.95, 1.05)
            tx, ty = (torch.empty(B, device=device).uniform_(-0.05, 0.05) for _ in range(2))
            cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
            theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
            grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
            x = torch.nn.functional.grid_sample(x, grid, padding_mode='zeros', align_corners=False)
        x = x.expand(-1, 3, -1, -1)
        return ((x - MEAN) / STD).contiguous(memory_format=mem_fmt)
    return gpu_batch


def inferir(base, arch, ckpt, split='test'):
    """Probabilidades de um best.pt no conjunto `split`, com o mesmo pré-processamento do treino (teste 6.3)."""
    import torch
    device = 'cuda'
    mem_fmt = torch.contiguous_format if torch.version.hip is not None else torch.channels_last
    meta, mm_path = meta_com_cache(base)
    df = meta[meta['split'] == split].reset_index(drop=True)
    model, _, _ = construir_modelo(arch, device, mem_fmt, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location=device)); model.eval()
    gpu_batch = preprocessador(device, mem_fmt)
    micro = micro_lote(base, arch, torch.cuda.get_device_properties(0).total_memory / 1e9)
    mm = np.load(str(mm_path), mmap_mode='r'); idx = df['cache_idx'].to_numpy(); ps = []
    with torch.no_grad():
        for a in range(0, len(idx), BATCH_SIZE):
            x = torch.from_numpy(np.array(mm[idx[a:a + BATCH_SIZE]]))
            with torch.autocast('cuda', dtype=torch.float16):
                logits = torch.cat([model(c) for c in gpu_batch(x).split(2 * micro)]).float()
            ps.append(torch.sigmoid(logits).cpu().numpy())
    return df, np.concatenate(ps)


# --- Funções de análise compartilhadas (Bloco A e notebooks/analise_escada.py) ------------------------------------
def youden(y, p):
    # limiar de Youden por roc_curve, como em analise_hipoteses_vies.py e analise_subdiagnostico_equipamento.py
    from sklearn.metrics import roc_curve
    fpr, tpr, th = roc_curve(y, p)
    return th[np.argmax(tpr - fpr)]


def auc_boot(W, y, s):
    """AUC ponderado para cada linha de W (B x n), empates valendo 1/2 (= roc_auc_score com W = 1)."""
    o = np.argsort(s, kind='mergesort'); so, yo = s[o], y[o].astype(np.float32)
    starts = np.flatnonzero(np.r_[True, so[1:] != so[:-1]])
    Wo = W[:, o]
    Wp = np.add.reduceat(Wo * yo, starts, axis=1); Wn = np.add.reduceat(Wo * (1 - yo), starts, axis=1)
    cum = np.cumsum(Wn, axis=1) - 0.5 * Wn
    with np.errstate(invalid='ignore', divide='ignore'):
        return (Wp * cum).sum(1) / (Wp.sum(1) * Wn.sum(1))


def pesos_bootstrap(pacientes, n, seed=2026):
    """Pesos multinomiais por paciente (n x imagens): bootstrap por paciente do teste."""
    pac = pd.factorize(pd.Series(pacientes))[0]; npac = pac.max() + 1
    rng = np.random.default_rng(seed)
    return rng.multinomial(npac, np.full(npac, 1 / npac), size=n)[:, pac].astype(np.float32)


def ic95(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def info_git():
    try:
        h = subprocess.run(['git', '-C', str(RAIZ), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        sujo = bool(subprocess.run(['git', '-C', str(RAIZ), 'status', '--porcelain', '--untracked-files=no'],
                                   capture_output=True, text=True).stdout.strip())
        return h, sujo
    except Exception:
        return None, None


# --- Treino -----------------------------------------------------------------------------------------------------
def treinar(base, arch, seed, degrau, incerteza, pos_weight, aumento, reponderar, saida, pos_weight_max=50.0,
            peso_max=10.0, cenario2_prop=None, cenario2_rep=None, limite_pacientes=None, max_epocas_teste=None,
            cenario2b_prop=None, cenario2b_rep=None):
    import torch
    from torch.utils.data import DataLoader, Dataset, Subset

    eh_c2, eh_c2b = cenario2_prop is not None, cenario2b_prop is not None
    assert not (eh_c2 and eh_c2b)
    cron = dict(CRONOGRAMA['cenario2' if eh_c2 else 'cenario2b' if eh_c2b else base])
    nome = nome_treino(arch, seed, degrau, incerteza, pos_weight, aumento, reponderar, cenario2_prop, cenario2_rep,
                       int(pos_weight_max), cenario2b_prop, cenario2b_rep)
    run_dir = Path(saida) / nome; run_dir.mkdir(parents=True, exist_ok=True)
    if all((run_dir / f).exists() for f in ('test_predictions.csv', 'val_predictions.csv', 'config.json')):
        log(f'[{nome}] já concluído — pulando'); return run_dir

    device = 'cuda'
    assert torch.cuda.is_available(), 'GPU não encontrada'
    rocm = torch.version.hip is not None
    mem_fmt = torch.contiguous_format if rocm else torch.channels_last
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9

    def seed_everything(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

    def save_atomic(obj, path):
        tmp = Path(str(path) + '.tmp'); torch.save(obj, tmp); os.replace(tmp, path)

    # --- dados ---
    meta, mm_path = meta_com_cache(base)
    if limite_pacientes:
        meta = limitar_pacientes(meta, limite_pacientes)
    seed_everything(seed)
    dfs = {s: meta[meta['split'] == s].reset_index(drop=True) for s in ('train', 'val', 'test')}
    if eh_c2:
        assert base == 'chexpert'
        dfs['train'] = dfs['train'][dfs['train']['patient'].isin(
            conjunto_treino_c2(meta, cenario2_prop, cenario2_rep))].reset_index(drop=True)
    if eh_c2b:
        assert base == 'chexpert'
        dfs['train'] = dfs['train'][dfs['train']['Path'].isin(
            conjunto_treino_c2b(meta, cenario2b_prop, cenario2b_rep))].reset_index(drop=True)

    Y, M, YU = {}, {}, {}
    for s, df in dfs.items():
        Y[s], M[s] = rotulos(df, incerteza)
        YU[s], _ = rotulos(df, 'ones')           # rótulos de avaliação: U-Ones em todos os degraus (5.4)
    if reponderar.endswith('_rotulo'):
        w_tr, tabela_pesos = pesos_condicionais(dfs['train'], Y['train'], M['train'], reponderar, peso_max)
    elif reponderar != 'nenhum':
        w_tr, tabela_pesos = pesos_demograficos(dfs['train'], reponderar, peso_max)
    else:
        w_tr, tabela_pesos = np.ones(len(dfs['train']), np.float32), {}

    class CXRCache(Dataset):
        def __init__(self, df):
            self.idx = df['cache_idx'].to_numpy(); self.mm = None
        def __len__(self):
            return len(self.idx)
        def __getitem__(self, i):
            if self.mm is None:
                self.mm = np.load(str(mm_path), mmap_mode='r')
            return torch.from_numpy(np.array(self.mm[self.idx[i]])), i

    T = {s: (torch.from_numpy(Y[s]).to(device), torch.from_numpy(M[s]).to(device)) for s in dfs}
    W_tr = torch.from_numpy(w_tr).to(device)
    gpu_batch = preprocessador(device, mem_fmt, aumento)
    a = ARCHS[arch]
    micro = micro_lote(base, arch, gpu_mem)

    # --- ordem dos dados: rodadas (CheXpert) ou DataLoader embaralhado com gerador (BRAX), como nos notebooks ---
    train_ds = CXRCache(dfs['train'])
    if cron['modo'] == 'epocas':
        g = torch.Generator(); g.manual_seed(seed)
        dl_train = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=True, generator=g, drop_last=True)
        eval_dls = {s: DataLoader(CXRCache(dfs[s]), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                                  pin_memory=True, generator=g) for s in ('val', 'test')}
        passos = len(dl_train)
        loader_unidade = lambda u: dl_train
    else:
        R = cron['por_epoca']
        eval_dls = {s: DataLoader(CXRCache(dfs[s]), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                                  pin_memory=True) for s in ('val', 'test')}

        def round_indices(n, rnd):
            ep, k = divmod(rnd, R)
            perm = np.random.default_rng(seed * 1000 + ep).permutation(n)
            size = n // R
            return perm[k * size:(k + 1) * size]
        passos = len(round_indices(len(train_ds), 0)) // BATCH_SIZE
        loader_unidade = lambda u: DataLoader(Subset(train_ds, round_indices(len(train_ds), u).tolist()),
                                              batch_size=BATCH_SIZE, shuffle=False, drop_last=True,
                                              num_workers=NUM_WORKERS, pin_memory=True)
    assert passos > 0, 'Poucas imagens de treino para uma unidade de treino'

    max_unid = cron['max_epocas'] * cron['por_epoca']
    min_unid = cron['min_unidades']
    if max_epocas_teste:
        max_unid = max_epocas_teste * cron['por_epoca']; min_unid = min(min_unid, max_unid)
    warmup_steps = cron['aquecimento'] * passos

    model, backbone_params, head_params = construir_modelo(arch, device, mem_fmt)
    pw_np = calc_pos_weight(Y['train'], M['train'], pos_weight_max) if pos_weight else None
    pw = torch.from_numpy(pw_np).to(device) if pos_weight else None
    optimizer = torch.optim.AdamW([{'params': backbone_params, 'lr': LR_BACKBONE},
                                   {'params': head_params, 'lr': LR}], weight_decay=WEIGHT_DECAY)
    base_lrs = [LR_BACKBONE, LR]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                           patience=cron['sched_paciencia'])
    scaler = torch.amp.GradScaler()
    monitor_idx = [j for j in range(len(LABELS)) if YU['val'][:, j].sum() >= MIN_POS_VAL]
    if not monitor_idx:   # só nos testes rápidos com poucos pacientes (6.4)
        assert limite_pacientes, 'nenhum achado com positivos suficientes na validação'
        monitor_idx = [j for j in range(len(LABELS)) if 0 < YU['val'][:, j].sum() < len(YU['val'])]
        log('AVISO: teste rápido sem achados com >= 20 positivos na validação; monitorando todos os achados com positivos')
    n_incertos = {s: dict(zip(LABELS, (dfs[s][[f'yraw_{l}' for l in LABELS]].to_numpy() == -1).sum(0).tolist()))
                  for s in dfs}
    mascarados = int((M['train'] == 0).sum())
    log(f'{nome} | {base} {arch} | micro-lote {micro} x {BATCH_SIZE // micro} | treino {len(dfs["train"])} '
        f'| {passos} passos por unidade, {cron["por_epoca"]} por época | máx. {max_unid} unidades')
    log(f'incerteza={incerteza} (entradas mascaradas no treino: {mascarados}) | pos_weight='
        f'{"desligado" if pw_np is None else dict(zip(LABELS, pw_np.round(2)))} | aumento={aumento} | '
        f'reponderar={reponderar}')
    log('monitorados:', [LABELS[j] for j in monitor_idx])

    @torch.no_grad()
    def predict(s):
        model.eval()
        ps, idxs = [], []
        for x, i in eval_dls[s]:
            with torch.autocast('cuda', dtype=torch.float16):
                logits = torch.cat([model(c) for c in gpu_batch(x).split(2 * micro)]).float()
            ps.append(logits); idxs.append(i)
        logits = torch.cat(ps); idx = torch.cat(idxs).to(device)
        yb, mb = T[s][0][idx], T[s][1][idx]
        loss = perda(logits, yb, mb, pw).item()
        order = torch.argsort(idx)
        return loss, torch.sigmoid(logits[order]).cpu().numpy()

    ckpt_last, ckpt_best = run_dir / 'last.pt', run_dir / 'best.pt'
    start, best_score, bad, history = 0, -np.inf, 0, []
    if ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
        start, best_score, bad, history = ck['round'] + 1, ck['best_score'], ck['bad_rounds'], ck['history']
        torch.set_rng_state(ck['rng_cpu'].cpu()); torch.cuda.set_rng_state(ck['rng_cuda'].cpu())
        log(f'Retomando da unidade {start} (melhor AUC val {best_score:.4f})')

    for u in range(start, max_unid):
        if bad >= cron['paciencia'] and u >= min_unid:
            break
        model.train(); t0 = time.time(); run_loss, n_seen = 0.0, 0
        for it, (x, i) in enumerate(loader_unidade(u)):
            step = u * passos + it
            if step < warmup_steps:
                for grp, b in zip(optimizer.param_groups, base_lrs):
                    grp['lr'] = b * (step + 1) / warmup_steps
            i = i.to(device)
            yb, mb, wb = T['train'][0][i], T['train'][1][i], W_tr[i]
            wsum = (mb * (wb[:, None] if wb.dim() == 1 else wb)).sum().clamp_min(1)   # normaliza pelo lote efetivo inteiro
            xg = gpu_batch(x, train=True)
            optimizer.zero_grad(set_to_none=True)
            for xc, yc, mc, wc in zip(xg.split(micro), yb.split(micro), mb.split(micro), wb.split(micro)):
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(xc)
                loss = perda(logits.float(), yc, mc, pw, wc if reponderar != 'nenhum' else None, wsum)
                scaler.scale(loss).backward()
                run_loss += loss.item() * len(yb)
            scaler.step(optimizer); scaler.update(); n_seen += len(yb)
        t_train = time.time() - t0

        val_loss, pv = predict('val')
        aucs = per_class_auc(YU['val'], pv)
        score = float(np.nanmean([aucs[j] for j in monitor_idx]))
        scheduler.step(score)
        improved = score > best_score
        if improved:
            best_score, bad = score, 0
            save_atomic(model.state_dict(), ckpt_best)
        else:
            bad += 1
        history.append(dict(rodada=u, epoca=(u + 1) / cron['por_epoca'], train_loss=run_loss / max(n_seen, 1),
                            val_loss=val_loss, val_auc_monitor=score, val_auc_macro=float(np.nanmean(aucs)),
                            lr=optimizer.param_groups[1]['lr'], lr_backbone=optimizer.param_groups[0]['lr'],
                            seg_treino=t_train, seg_total=time.time() - t0))
        save_atomic(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         scaler=scaler.state_dict(), round=u, best_score=best_score, bad_rounds=bad, history=history,
                         rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state()), ckpt_last)
        pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
        h = history[-1]
        log(f"unidade {u:2d} (época {h['epoca']:.2f}) | train {h['train_loss']:.4f} | val {val_loss:.4f} | "
            f"AUC val {score:.4f} | lr {h['lr']:.1e}/{h['lr_backbone']:.1e} | {h['seg_total'] / 60:.1f} min"
            f"{' *' if improved else ''}")
        if not np.isfinite(h['train_loss']):
            raise FloatingPointError('perda de treino não finita')

    model.load_state_dict(torch.load(ckpt_best, map_location=device))
    cols = [c for c in EXPORT_COLS[base] if c in dfs['test']]
    resultado = {}
    for s in ('val', 'test'):
        _, ps = predict(s)
        pred = dfs[s][cols].copy()
        for j, l in enumerate(LABELS):
            pred[f'y_{l}'] = YU[s][:, j]; pred[f'p_{l}'] = ps[:, j]
        for l in LABELS:
            pred[f'yraw_{l}'] = dfs[s][f'yraw_{l}'].to_numpy()
        pred.to_csv(run_dir / f'{s}_predictions.csv', index=False)
        if s == 'test':
            res = pd.DataFrame({'achado': LABELS, 'n_pos_teste': YU[s].sum(0).astype(int),
                                'AUC': per_class_auc(YU[s], ps)})
            res.to_csv(run_dir / 'test_auc.csv', index=False)
            mon = [LABELS[j] for j in monitor_idx]
            resultado = dict(auc_teste_monitorados=float(res[res.achado.isin(mon)].AUC.mean()),
                             auc_teste_14=float(res.AUC.mean()))
            log(f'[{nome}] AUC teste (monitorados) {resultado["auc_teste_monitorados"]:.4f} | '
                f'(14) {resultado["auc_teste_14"]:.4f}')

    import timm, torchvision
    git_hash, git_sujo = info_git()
    hist = pd.DataFrame(history)
    cfg = dict(BASE=base, ARCH=arch, ARCH_NOME=a['nome'], SEED=seed, DEGRAU=degrau, INCERTEZA=incerteza,
               POS_WEIGHT=pos_weight, POS_WEIGHT_MAX=pos_weight_max, AUMENTO=aumento, REPONDERAR=reponderar,
               PESO_MAX=peso_max, CENARIO2_PROP=cenario2_prop, CENARIO2_REP=cenario2_rep,
               CENARIO2B_PROP=cenario2b_prop, CENARIO2B_REP=cenario2b_rep,
               PCT_80MAIS_TREINO=float((dfs['train']['faixa'] == FAIXA_IDOSA_C2B).mean()),
               LIMITE_PACIENTES=limite_pacientes, MAX_EPOCAS_TESTE=max_epocas_teste,
               CRONOGRAMA=cron, MAX_UNIDADES=max_unid, MIN_UNIDADES=min_unid, SPLIT_SEED=SPLIT_SEED,
               BATCH_SIZE=BATCH_SIZE, MICRO_BATCH=micro, LR=LR, LR_BACKBONE=LR_BACKBONE, WEIGHT_DECAY=WEIGHT_DECAY,
               MIN_POS_VAL=MIN_POS_VAL, IMG_SIZE=a['img'], VIEWS='frontal', LABELS=LABELS,
               MONITOR=[LABELS[j] for j in monitor_idx],
               N_TREINO=len(dfs['train']), N_PACIENTES_TREINO=int(dfs['train']['patient'].nunique()),
               N_VAL=len(dfs['val']), N_TESTE=len(dfs['test']),
               PCT_FEMININO_TREINO=float((dfs['train']['Sex'] == 'Female').mean()),
               POS_WEIGHT_POR_ACHADO=None if pw_np is None else dict(zip(LABELS, pw_np.tolist())),
               PESOS_REPONDERACAO=tabela_pesos, INCERTOS_POR_ACHADO=n_incertos, ENTRADAS_MASCARADAS_TREINO=mascarados,
               MELHOR_EPOCA=float(hist.loc[hist.val_auc_monitor.idxmax(), 'epoca']), EPOCAS=float(hist.epoca.max()),
               AUC_VAL_MELHOR=float(best_score), **resultado,
               GIT_HASH=git_hash, GIT_SUJO=git_sujo, TORCH=torch.__version__, TORCHVISION=torchvision.__version__,
               TIMM=timm.__version__, CUDA=torch.version.cuda, ROCM=torch.version.hip,
               MIOPEN_FIND_MODE=os.environ.get('MIOPEN_FIND_MODE'), GPU=torch.cuda.get_device_name(0),
               AMP='float16')
    json.dump(cfg, open(run_dir / 'config.json', 'w'), indent=2, ensure_ascii=False, default=str)
    return run_dir
