"""Gera notebooks/sondas_gradcam.ipynb (python notebooks/geradores/gerar_sondas_gradcam.py).

Só inferência (GPU), com os modelos do Cenário 1 (semente 42) de cada base, testados na própria base:
  1. Sondas lineares (Glocker et al., 2023): o quanto as características do modelo codificam o sexo e a idade, nos
     modelos ajustados e no pré-treino sem ajuste; e se, entre as imagens com achado, as que "parecem mais femininas"
     para a sonda recebem escore de "sem achados" mais alto dentro de cada sexo.
  2. Grad-CAM do rótulo "sem achados" nas imagens com achado: em que regiões o modelo se apoia para chamar a imagem
     de normal (e de anormal), por sexo e por desfecho (falso negativo × verdadeiro positivo), resumido em 9 zonas.
Reaproveita o carregamento de imagens e de modelos do cenario3_entre_bases.ipynb (mesmo pré-processamento).
Saídas: só agregados em $TCC2_DRIVE/TCC2/sondas_gradcam/ (copiar para analises/sondas_gradcam/); por imagem só em
por_imagem/ no Drive (termo de uso do PhysioNet).
"""
import json
from pathlib import Path

import nbformat as nbf

AQUI = Path(__file__).resolve().parents[1]
c3 = json.load(open(AQUI / 'cenario3_entre_bases.ipynb'))
src3 = lambda i: ''.join(c3['cells'][i]['source'])

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))


def troca(s, velho, novo):
    assert s.count(velho) == 1, f'trecho não encontrado (ou repetido): {velho[:80]!r}'
    return s.replace(velho, novo)


md(r"""
# Sondas lineares e Grad-CAM — o que o modelo "sabe" sobre sexo e idade e onde ele olha

**Perguntas** (seguem as hipóteses da seção 13 do resumo):

1. **As características do modelo codificam o sexo e a idade?** Uma sonda linear (regressão logística para o sexo,
   regressão linear para a idade) é treinada sobre as características da penúltima camada, nas imagens de
   **validação**, e avaliada no **teste** (Glocker et al., 2023). Comparamos o modelo ajustado com o mesmo modelo só
   com o pré-treino (ImageNet / DINOv3), para ver se o ajuste aumenta ou reduz essa codificação.
2. **A "aparência feminina" puxa o escore para "sem achados"?** Entre as imagens com achado, dentro de cada sexo,
   correlação de Spearman entre o escore da sonda de sexo (probabilidade de ser do sexo feminino) e o escore de "sem
   achados" do modelo. Correlação positiva nos dois sexos indica que as características associadas ao sexo feminino
   empurram a imagem para "normal", independentemente do sexo registrado.
3. **Onde o modelo se apoia para chamar uma imagem com achado de normal?** Grad-CAM do rótulo "sem achados" (regiões
   que sustentam "sem achados") e do seu oposto (regiões que sustentam "há achado"), nas imagens de teste com achado,
   resumido em 9 zonas (3 faixas de altura × lateral esquerda/centro/lateral direita da imagem). Compara mulheres e
   homens, separando falsos negativos (ditos normais) e verdadeiros positivos. A hipótese do tecido mamário prevê
   mais peso nas **zonas inferiores laterais** para o sexo feminino.

**Modelos:** EfficientNet-B0 e DINOv3 ViT-B/16 do Cenário 1 (semente 42), cada um na própria base. O B4 usa 380 px
e ficou de fora. Um modelo sem `best.pt` é pulado com aviso. **Conferência embutida:** as predições de teste têm de
reproduzir as salvas no treino (`test_predictions.csv`), como no Cenário 3; isso pega um checkpoint errado.

**Como rodar:** Colab com GPU (T4 serve), *Executar tudo*. ~40–60 min (a maior parte copiando o zip do CheXpert e
lendo ~57 mil imagens de validação e teste). Antes, confira que o `best.pt` da execução oficial do ViT no CheXpert
está em `$TCC2_DRIVE/TCC2/chexpert/dinov3_vitb16_seed42_uones_frontal_pw50_esauc_reg/`; sem ele, o ViT do
CheXpert é pulado.

**Saídas** em `$TCC2_DRIVE/TCC2/sondas_gradcam/`: `sondas.csv`, `sondas_nf.csv`, `gradcam_zonas.csv`,
`gradcam_mapas_medios.npz` e `gradcam_mapas_medios.png` (só agregados; copiar para `analises/sondas_gradcam/`).
Por imagem, só em `por_imagem/` no Drive.
""")

cfg = r"""
import os, sys, json, time, zipfile, threading, shutil, subprocess
from pathlib import Path
try:
    import google.colab  # noqa: F401
    EM_COLAB = True
except ImportError:
    EM_COLAB = False

ARCHS_AVAL = ['effb0', 'dinov3_vitb16']
RUN_SUFFIX = '_seed42_uones_frontal_pw50_esauc_reg'
N_BOOT, BOOT_SEED = 1000, 2026
MAX_CAM = {'chexpert': 6000, 'brax': None}    # imagens de teste com achado usadas no Grad-CAM (None = todas)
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
    SAIDA = KALI / 'TCC2' / 'sondas_gradcam'
    LIMITE_TESTE = None
else:
    # Teste local (sem BRAX): CheXpert numa amostra, para conferir carregamento, sondas e Grad-CAM
    CFG = {'chexpert': dict(runs=Path(os.environ.get('RUNS_CHEXPERT', str(Path.home() / 'tcc2_trabalho' / 'chexpert'))),
                            dados=Path('/mnt/d/archive (1)'),
                            split=Path.home() / 'tcc2_trabalho' / 'chexpert' / 'split_pacientes_seed42.csv')}
    SAIDA = Path(os.environ.get('SAIDA_TESTE', '/tmp/sondas_teste'))
    LIMITE_TESTE = int(os.environ.get('LIMITE_TESTE', 1500))
    ARCHS_AVAL = os.environ.get('ARCHS_TESTE', 'effb0').split(',')
    N_BOOT, MAX_CAM = 50, {'chexpert': 200}
(SAIDA / 'por_imagem').mkdir(parents=True, exist_ok=True)
BASES = list(CFG)
REUSAR = False
print('Bases:', BASES, '| modelos:', ARCHS_AVAL, '| saída:', SAIDA)
"""
code(cfg)

# Célula de modelos do Cenário 3, com a opção de pré-treino
s2 = src3(2)
s2 = troca(s2, "def build_model(arch):\n    # mesma arquitetura dos treinos; os pesos vêm do best.pt (pré-treino não é baixado)\n    a = ARCHS[arch]\n    if a['fonte'] == 'torchvision':\n        model = {'efficientnet_b0': efficientnet_b0, 'efficientnet_b4': efficientnet_b4}[a['nome']](weights=None)",
           "def build_model(arch, pretrained=False):\n    # mesma arquitetura dos treinos; pretrained=True baixa só o pré-treino (ImageNet / DINOv3), sem o ajuste\n    a = ARCHS[arch]\n    if a['fonte'] == 'torchvision':\n        model = {'efficientnet_b0': efficientnet_b0, 'efficientnet_b4': efficientnet_b4}[a['nome']](weights='IMAGENET1K_V1' if pretrained else None)")
s2 = troca(s2, "model = timm.create_model(a['nome'], pretrained=False, num_classes=len(LABELS))",
           "model = timm.create_model(a['nome'], pretrained=pretrained, num_classes=len(LABELS))")
code(s2)

md(r"""
## 1. Imagens de validação e de teste

Mesmo pré-processamento do treino de cada base (o mesmo código do Cenário 3), agora com a validação, onde as sondas
são treinadas.
""")
s4 = src3(4)
s4 = troca(s4, "    return m[m['split'] == 'test'].reset_index(drop=True)", "    return m[m['split'].isin(['val', 'test'])].reset_index(drop=True)")
s4 = troca(s4, "        te = te.sample(LIMITE_TESTE, random_state=0).reset_index(drop=True)",
           "        te = pd.concat([te[te.split == 'val'].sample(min(LIMITE_TESTE, (te.split == 'val').sum()), random_state=0),\n                        te[te.split == 'test'].sample(min(LIMITE_TESTE, (te.split == 'test').sum()), random_state=0)]).reset_index(drop=True)")
s4 = troca(s4, "desc='CheXpert: imagens de teste'", "desc='CheXpert: imagens de validação e teste'")
s4 = troca(s4, "    print(f'CheXpert: {len(te)} imagens de teste, {te.patient.nunique()} pacientes",
           "    print(f'CheXpert: {len(te)} imagens de validação e teste, {te.patient.nunique()} pacientes")
s4 = troca(s4, "    sel = np.flatnonzero(fr['split'].to_numpy() == 'test')", "    sel = np.flatnonzero(fr['split'].isin(['val', 'test']).to_numpy())")
s4 = troca(s4, "    print(f'BRAX: {len(te)} imagens de teste, {te.patient.nunique()} pacientes",
           "    print(f'BRAX: {len(te)} imagens de validação e teste, {te.patient.nunique()} pacientes")
s4 = s4.replace("    if 'copia' in CFG:\n        TESTE['copia'] = (te, imgs)\n", "")
code(s4)

md(r"""
## 2. Características, predições e conferência com o Cenário 1

Para cada modelo: características da penúltima camada (1.280 no B0, 768 no ViT) e probabilidades dos 14 rótulos, em
validação e teste; e as características do mesmo modelo só com o pré-treino. As predições de teste do modelo ajustado
têm de reproduzir as do treino.
""")
code(r"""
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
import warnings; warnings.filterwarnings('ignore', message='Mean of empty slice')
import torch.nn.functional as Fnn

AMP = device == 'cuda' and not os.environ.get('SEM_FP16')   # meia precisão na inferência (como no Cenário 3)

def prep(xu8):
    x = torch.from_numpy(np.ascontiguousarray(xu8)).float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
    return ((x - MEAN) / STD).to(device)

def cabeca(model, arch):
    return model.classifier if ARCHS[arch]['fonte'] == 'torchvision' else model.get_classifier()

def feats_logits(model, arch, x):
    # penúltima camada (entrada da camada de classificação) e logits
    if ARCHS[arch]['fonte'] == 'torchvision':
        f = model.avgpool(model.features(x)).flatten(1)
    else:
        f = model.forward_head(model.forward_features(x), pre_logits=True)
    return f, cabeca(model, arch)(f)

@torch.no_grad()
def extrair(model, arch, imgs, bs=128):
    F, P = [], []
    for i in tqdm(range(0, len(imgs), bs), desc='características', leave=False, mininterval=10):
        x = prep(imgs[i:i + bs])
        if AMP:
            with torch.autocast('cuda', dtype=torch.float16):
                f, lg = feats_logits(model, arch, x)
        else:
            f, lg = feats_logits(model, arch, x)
        F.append(f.float().cpu().numpy()); P.append(torch.sigmoid(lg.float()).cpu().numpy())
    return np.concatenate(F), np.concatenate(P)

def carregar(arch, base, pretrained):
    if pretrained:
        return build_model(arch, pretrained=True).to(device).eval(), None
    d = CFG[base]['runs'] / f'{arch}{RUN_SUFFIX}'
    if not (d / 'best.pt').exists():
        return None, d
    m, d = load_model(arch, base)
    return m, d

FEAT, PRED, PULADOS = {}, {}, []
for base in BASES:
    meta, imgs = TESTE[base]
    for arch in ARCHS_AVAL:
        for pre in (False, True):
            model, run_dir = carregar(arch, base, pre)
            if model is None:
                PULADOS.append(f'{arch} em {base}: sem best.pt em {run_dir}'); print('PULADO:', PULADOS[-1]); continue
            t0 = time.time(); F, P = extrair(model, arch, imgs)
            FEAT[base, arch, pre] = F
            print(f'{base} {arch} {"pré-treino" if pre else "ajustado"}: {F.shape} ({time.time() - t0:.0f} s)')
            if not pre:
                PRED[base, arch] = P
                # conferência com o modelo inteiro (mesma saída por forward completo) e com o Cenário 1
                with torch.no_grad():
                    x = prep(imgs[:8]); lg = model(x).float()
                assert np.allclose(torch.sigmoid(lg).cpu().numpy(), P[:8], atol=2e-2), 'características/logits não batem com o modelo'
                f_ref = run_dir / 'test_predictions.csv'
                if f_ref.exists():
                    ref = pd.read_csv(f_ref); ref['id'] = ref['Path'] if 'Path' in ref else ref['PngPath']
                    te = meta[meta.split == 'test']
                    df = pd.DataFrame({'id': te['id'].to_numpy(), **{f'p_{l}': P[(meta.split == 'test').to_numpy(), j] for j, l in enumerate(LABELS)}})
                    j = df.merge(ref, on='id', suffixes=('', '_ref'))
                    assert len(j) == len(df), 'imagens de teste sem predição salva'
                    # correlação só nos rótulos com variação (um rótulo constante daria NaN) e maior diferença absoluta
                    cors = [np.corrcoef(j[f'p_{l}'], j[f'p_{l}_ref'])[0, 1] for l in LABELS if j[f'p_{l}_ref'].std() > 1e-6]
                    cor = min(cors) if cors else 1.0
                    dif = max(np.abs(j[f'p_{l}'] - j[f'p_{l}_ref']).max() for l in LABELS)
                    print(f'   conferência com o Cenário 1: correlação mínima {cor:.5f}; maior diferença {dif:.4f}')
                    assert cor > 0.999 or dif < 2e-2, 'Predições diferentes do Cenário 1: checkpoint ou pré-processamento não conferem'
                elif EM_COLAB:
                    raise FileNotFoundError(f'{f_ref} não existe: não dá para conferir o checkpoint')
                else:
                    print('   (teste local: sem test_predictions.csv para conferir)')
            del model
            if device == 'cuda':
                torch.cuda.empty_cache()
""")

md(r"""
## 3. Sondas lineares de sexo e idade

Treinadas na validação, avaliadas no teste. Sexo: AUC da regressão logística (0,5 = o modelo não codifica o sexo).
Idade: correlação de Pearson e erro absoluto médio (anos) da regressão linear; no BRAX a idade vem em faixas de 5
anos (usamos o início da faixa). Intervalos de 95% por *bootstrap* de pacientes do teste. A regularização é escolhida
por validação cruzada dentro da validação.

Além disso, nos modelos ajustados: entre as imagens de teste com achado, dentro de cada sexo, Spearman entre o escore
da sonda de sexo (probabilidade de feminino) e o escore de "sem achados".
""")
code(r"""
def idade_num(df):
    return pd.to_numeric(df['Age'].astype(str).str.extract(r'(\d+)')[0], errors='coerce').to_numpy(float)

def boot_idx(pac, n_boot=N_BOOT, seed=BOOT_SEED):
    # reamostragem de pacientes: devolve, a cada vez, os índices das imagens dos pacientes sorteados
    cod, uniq = pd.factorize(pac); grupos = pd.Series(np.arange(len(cod))).groupby(cod).indices
    lista = [grupos[k] for k in range(len(uniq))]; rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([lista[k] for k in rng.integers(0, len(lista), len(lista))])

def ic(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)

LIN_S, LIN_NF, SCORE_SEXO = [], [], {}
for (base, arch, pre), F in FEAT.items():
    meta = TESTE[base][0]
    va, te = (meta.split == 'val').to_numpy(), (meta.split == 'test').to_numpy()
    sexo = meta['Sex'].to_numpy(); idade = idade_num(meta)
    mv, mt = va & np.isin(sexo, ['Female', 'Male']), te & np.isin(sexo, ['Female', 'Male'])
    sonda = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1], cv=3, scoring='roc_auc', max_iter=3000))
    sonda.fit(F[mv], sexo[mv] == 'Female')
    ps = sonda.predict_proba(F)[:, 1]
    yt, pt, pac = (sexo[mt] == 'Female'), ps[mt], meta['patient'].to_numpy()[mt]
    auc = roc_auc_score(yt, pt); bs = [roc_auc_score(yt[i], pt[i]) for i in boot_idx(pac)]
    LIN_S.append(dict(base=base, modelo=arch, pesos='pré-treino' if pre else 'ajustado', medida='AUC_sexo',
                      valor=auc, ic_inf=ic(bs)[0], ic_sup=ic(bs)[1], n_teste=int(mt.sum())))
    av, at = va & np.isfinite(idade), te & np.isfinite(idade)
    reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11))); reg.fit(F[av], idade[av])
    pa = reg.predict(F); ya, pa_t, paca = idade[at], pa[at], meta['patient'].to_numpy()[at]
    r = np.corrcoef(ya, pa_t)[0, 1]; mae = np.abs(ya - pa_t).mean()
    br, bm = [], []
    for i in boot_idx(paca):
        br.append(np.corrcoef(ya[i], pa_t[i])[0, 1]); bm.append(np.abs(ya[i] - pa_t[i]).mean())
    for med, v, b in (('r_idade', r, br), ('MAE_idade_anos', mae, bm)):
        LIN_S.append(dict(base=base, modelo=arch, pesos='pré-treino' if pre else 'ajustado', medida=med,
                          valor=v, ic_inf=ic(b)[0], ic_sup=ic(b)[1], n_teste=int(at.sum())))
    print(f'{base} {arch} {"pré-treino" if pre else "ajustado"}: AUC sexo {auc:.3f} | r idade {r:.3f} | MAE {mae:.1f} anos')
    if not pre:
        SCORE_SEXO[base, arch] = ps
        P = PRED[base, arch]; doente = meta['No Finding'].to_numpy() == 0
        for s in ('Female', 'Male'):
            m = te & doente & (sexo == s)
            x, y, pc = ps[m], P[m, 0], meta['patient'].to_numpy()[m]
            rho = spearmanr(x, y).correlation; b = [spearmanr(x[i], y[i]).correlation for i in boot_idx(pc)]
            LIN_NF.append(dict(base=base, modelo=arch, sexo=s, medida='spearman_escore_sexo_vs_NF_com_achado',
                               valor=rho, ic_inf=ic(b)[0], ic_sup=ic(b)[1], n=int(m.sum())))
        pd.DataFrame({'id': meta['id'], 'split': meta['split'], 'p_feminino_sonda': ps, 'idade_sonda': pa}).to_csv(
            SAIDA / 'por_imagem' / f'sondas_{arch}_{base}.csv', index=False)

SONDAS, SONDAS_NF = pd.DataFrame(LIN_S), pd.DataFrame(LIN_NF)
SONDAS.to_csv(SAIDA / 'sondas.csv', index=False); SONDAS_NF.to_csv(SAIDA / 'sondas_nf.csv', index=False)
fmt = lambda r: f'{r.valor:.3f} ({r.ic_inf:.3f} a {r.ic_sup:.3f})'
print(SONDAS.assign(txt=SONDAS.apply(fmt, axis=1)).pivot_table(index=['base', 'medida'], columns=['modelo', 'pesos'], values='txt', aggfunc='first').to_string())
print(SONDAS_NF.assign(txt=SONDAS_NF.apply(fmt, axis=1)).pivot_table(index=['base', 'sexo'], columns='modelo', values='txt', aggfunc='first').to_string())
""")

md(r"""
## 4. Grad-CAM do rótulo "sem achados" nas imagens com achado

Para cada imagem de teste com achado: Grad-CAM na última camada convolucional (B0) ou no último bloco do ViT (tokens
de *patch*), para o logit de "sem achados". A parte positiva mostra as regiões que **sustentam "sem achados"**; a parte
negativa, as que **sustentam "há achado"**. Cada mapa é normalizado para somar 1 e resumido em 9 zonas da imagem
(3 × 3). Desfecho com o limiar de Youden da validação: falso negativo = imagem com achado dita "sem achados".
Diferenças feminino − masculino com intervalo de 95% por *bootstrap* de pacientes.
""")
code(r"""
ZONAS = [(f'{a}_{l}', slice(*ra), slice(*rl)) for a, ra in (('superior', (0, 75)), ('media', (75, 150)), ('inferior', (150, 224)))
         for l, rl in (('esq', (0, 75)), ('centro', (75, 150)), ('dir', (150, 224)))]

def camada_alvo(model, arch):
    return model.features[-1] if ARCHS[arch]['fonte'] == 'torchvision' else model.blocks[-1]

def gradcam(model, arch, xu8):
    acts = {}
    h = camada_alvo(model, arch).register_forward_hook(lambda m, i, o: acts.__setitem__('a', o))
    try:
        with torch.enable_grad():
            x = prep(xu8); lg = model(x).float()
            a = acts['a']; g = torch.autograd.grad(lg[:, 0].sum(), a)[0]
    finally:
        h.remove()
    if ARCHS[arch]['fonte'] == 'torchvision':
        s = ((g.mean((2, 3), keepdim=True) * a).sum(1))                       # (B, 7, 7)
    else:
        n0 = model.num_prefix_tokens; a, g = a[:, n0:], g[:, n0:]
        s = (g.mean(1, keepdim=True) * a).sum(2); lado = int(round(s.shape[1] ** 0.5)); s = s.view(-1, lado, lado)
    up = lambda t: Fnn.interpolate(t[:, None], size=xu8.shape[-1], mode='bilinear', align_corners=False)[:, 0]
    return up(s.clamp(min=0)).detach().cpu().numpy(), up((-s).clamp(min=0)).detach().cpu().numpy(), torch.sigmoid(lg[:, 0]).detach().cpu().numpy()

def youden(y, p):
    fpr, tpr, th = roc_curve(y, p); return th[np.argmax(tpr - fpr)]

LIN_Z, MAPAS, N_MAPAS = [], {}, {}
for (base, arch), P in PRED.items():
    meta, imgs = TESTE[base]
    va, te = (meta.split == 'val').to_numpy(), (meta.split == 'test').to_numpy()
    t = youden(meta['No Finding'].to_numpy()[va], P[va, 0])
    alvo = np.flatnonzero(te & (meta['No Finding'].to_numpy() == 0) & meta['Sex'].isin(['Female', 'Male']).to_numpy())
    if MAX_CAM.get(base) and len(alvo) > MAX_CAM[base]:
        alvo = np.sort(np.random.default_rng(0).choice(alvo, MAX_CAM[base], replace=False))
    model, _ = load_model(arch, base); model.float()
    bs = 32 if ARCHS[arch]['fonte'] == 'timm' else 64
    Z = {'sustenta_sem_achados': [], 'sustenta_achado': []}; soma = {}; pnf = []
    for i in tqdm(range(0, len(alvo), bs), desc=f'Grad-CAM {base} {arch}', mininterval=10):
        ii = alvo[i:i + bs]; cp, cn, p0 = gradcam(model, arch, imgs[ii]); pnf.append(p0)
        sx = meta['Sex'].to_numpy()[ii]; fn = P[ii, 0] >= t
        for nome, c in (('sustenta_sem_achados', cp), ('sustenta_achado', cn)):
            tot = c.sum((1, 2)); cn_ = c / np.where(tot > 0, tot, np.nan)[:, None, None]
            Z[nome].append(np.stack([cn_[:, za, zl].sum((1, 2)) for _, za, zl in ZONAS], 1))
            for k in range(len(ii)):
                if np.isfinite(cn_[k]).all():
                    chave = (nome, sx[k], 'falso_negativo' if fn[k] else 'verdadeiro_positivo')
                    soma[chave] = soma.get(chave, 0) + cn_[k]; soma[chave + ('n',)] = soma.get(chave + ('n',), 0) + 1
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()
    pnf = np.concatenate(pnf)
    # mesmo escore da inferência: o Grad-CAM roda em fp32 e a inferência em fp16, então algumas imagens perto de 0,5
    # (onde a sigmoide é mais inclinada) passam um pouco de 0,02. Exige-se concordância em bloco, não imagem a imagem.
    dif = np.abs(pnf - P[alvo, 0])
    print(f'   conferência do escore: dif. máx {dif.max():.4f}; > 0,02 em {(dif > 0.02).sum()} de {len(dif)}; '
          f'r = {np.corrcoef(pnf, P[alvo, 0])[0, 1]:.5f}')
    assert np.corrcoef(pnf, P[alvo, 0])[0, 1] > 0.999 and (dif > 0.02).mean() < 0.001 and dif.max() < 0.05, 'Grad-CAM não reproduz a inferência'
    sub = meta.iloc[alvo][['id', 'patient', 'Sex']].reset_index(drop=True)
    # desfecho pelo escore da inferência (o mesmo das métricas do Cenário 1), não pelo do Grad-CAM
    sub['desfecho'] = np.where(P[alvo, 0] >= t, 'falso_negativo', 'verdadeiro_positivo')
    for nome in Z:
        zz = np.concatenate(Z[nome])
        for k, (zn, _, _) in enumerate(ZONAS):
            sub[f'{nome}__{zn}'] = zz[:, k]
        sub[f'{nome}__inferior_laterais'] = sub[f'{nome}__inferior_esq'] + sub[f'{nome}__inferior_dir']
    sub.to_csv(SAIDA / 'por_imagem' / f'gradcam_zonas_{arch}_{base}.csv', index=False)
    MAPAS.update({(base, arch) + k[:3]: soma[k] / soma[k + ('n',)] for k in soma if k[-1] != 'n'})
    N_MAPAS.update({(base, arch) + k[:3]: soma[k + ('n',)] for k in soma if k[-1] != 'n'})
    zonas_all = [z for z in sub.columns if '__' in z]
    for nome in Z:
        vazios = sub[f'{nome}__superior_esq'].isna().groupby(sub['Sex']).sum().to_dict()
        print(f'   {base} {arch} {nome}: mapas todos zerados (fora das médias) por sexo: {vazios}')
    sx, pac = sub['Sex'].to_numpy(), sub['patient'].to_numpy()
    for recorte, m in (('todas', np.ones(len(sub), bool)), ('falso_negativo', sub.desfecho.eq('falso_negativo').to_numpy()),
                       ('verdadeiro_positivo', sub.desfecho.eq('verdadeiro_positivo').to_numpy())):
        if not m.any():
            print(f'   {base} {arch}: recorte {recorte} vazio, pulado'); continue
        X = sub.loc[m, zonas_all].to_numpy(); s_, p_ = sx[m], pac[m]
        for i, b in enumerate([None] + list(boot_idx(p_))):
            idx = np.arange(len(X)) if b is None else b
            # nanmean: um mapa todo zerado (o modelo não tem nenhuma região a favor daquele lado) não tem distribuição
            # por zona e fica de fora da média, em vez de anular a média do grupo inteiro
            mf = np.nanmean(X[idx][s_[idx] == 'Female'], 0) if (s_[idx] == 'Female').any() else np.full(len(zonas_all), np.nan)
            mm = np.nanmean(X[idx][s_[idx] == 'Male'], 0) if (s_[idx] == 'Male').any() else np.full(len(zonas_all), np.nan)
            if b is None:
                ponto = (mf, mm, mf - mm); boots = []
            else:
                boots.append(mf - mm)
        boots = np.array(boots)
        for k, z in enumerate(zonas_all):
            mapa, zona = z.split('__')
            lo, hi = ic(boots[:, k])
            LIN_Z.append(dict(base=base, modelo=arch, mapa=mapa, zona=zona, recorte=recorte, feminino=ponto[0][k],
                              masculino=ponto[1][k], dif_fem_masc=ponto[2][k], ic_inf=lo, ic_sup=hi,
                              n_fem=int((s_ == 'Female').sum()), n_masc=int((s_ == 'Male').sum())))
    print(f'{base} {arch}: {len(sub)} imagens com achado; limiar {t:.3f}; falsos negativos F/M: '
          f"{((sx == 'Female') & sub.desfecho.eq('falso_negativo')).sum()}/{((sx == 'Male') & sub.desfecho.eq('falso_negativo')).sum()}")

ZON = pd.DataFrame(LIN_Z); ZON.to_csv(SAIDA / 'gradcam_zonas.csv', index=False)
np.savez_compressed(SAIDA / 'gradcam_mapas_medios.npz', **{'|'.join(k): v.astype(np.float32) for k, v in MAPAS.items()},
                    **{'n|' + '|'.join(k): np.array(n) for k, n in N_MAPAS.items()})
q = ZON[ZON.zona == 'inferior_laterais']
print(q.assign(txt=q.apply(lambda r: f'{r.dif_fem_masc:+.4f} ({r.ic_inf:+.4f} a {r.ic_sup:+.4f})', axis=1))
       .pivot_table(index=['base', 'modelo', 'mapa'], columns='recorte', values='txt', aggfunc='first').to_string())
""")

code(r"""
# Mapas médios (média de mapas normalizados de muitas imagens; nenhuma imagem individual é salva)
import matplotlib.pyplot as plt
chaves = sorted({k[:2] for k in MAPAS})
grupos = [(s, d) for d in ('falso_negativo', 'verdadeiro_positivo') for s in ('Female', 'Male')]
fig, axs = plt.subplots(2 * len(chaves), 4, figsize=(10, 5 * len(chaves)), squeeze=False)
for r, (base, arch) in enumerate(chaves):
    for rr, mapa in enumerate(('sustenta_sem_achados', 'sustenta_achado')):
        for c, (s, d) in enumerate(grupos):
            ax = axs[2 * r + rr, c]; m = MAPAS.get((base, arch, mapa, s, d))
            if m is not None:
                ax.imshow(m, cmap='magma')
            for v in (75, 150):
                ax.axhline(v, color='w', lw=0.5); ax.axvline(v, color='w', lw=0.5)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'{base} {arch}\n{mapa}\n{s} {d}', fontsize=7)
plt.tight_layout(); plt.savefig(SAIDA / 'gradcam_mapas_medios.png', dpi=120); plt.show()
print('Pulados:', PULADOS or 'nenhum')
print('Copie para o repositório (analises/sondas_gradcam/): sondas.csv, sondas_nf.csv, gradcam_zonas.csv, '
      'gradcam_mapas_medios.npz e gradcam_mapas_medios.png. A pasta por_imagem/ fica só no Drive.')
""")

nbf.write(nb, str(AQUI / 'sondas_gradcam.ipynb'))
print('ok')
