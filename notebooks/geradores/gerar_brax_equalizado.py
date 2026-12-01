"""Gera notebooks/brax_equalizado.ipynb (python notebooks/geradores/gerar_brax_equalizado.py).

Pergunta: o modelo do BRAX falha no CheXpert (AUC 0,555 no Cenário 3) por causa da intensidade das imagens? As
imagens do CheXpert já vêm equalizadas e as do BRAX não. Este notebook treina o EfficientNet-B0 no BRAX com
equalização global de histograma (a mesma do treino misto, Cenário 4), em treino, validação e teste, e o testa no
CheXpert (também equalizado). Compara com o B0 do Cenário 1, nas mesmas imagens.

Cópia do treino_brax_arquiteturas.ipynb (mesmos dados, split, cache e receita) com estas mudanças:
  1. a fila tem um único treino novo, effb0 semente 42, com nome terminado em _harmequalizacao (não colide com o
     treino do Cenário 1) e limite de 30 épocas, como os treinos de sementes;
  2. gpu_batch equaliza cada imagem antes da normalização (mesma conta do cenario4_treino_misto.ipynb);
  3. um treino com predições gravadas nunca é reaberto, e uma célula de trava confere a fila antes de treinar;
  4. no fim, inferência no teste do CheXpert (carregado como no Cenário 3) e comparação pareada com o Cenário 1/3.
"""
import json
from pathlib import Path

import nbformat as nbf

AQUI = Path(__file__).resolve().parents[1]
nb = nbf.read(str(AQUI / 'treino_brax_arquiteturas.ipynb'), as_version=4)
c3 = json.load(open(AQUI / 'cenario3_entre_bases.ipynb'))


def troca(cel, velho, novo):
    s = nb.cells[cel].source
    assert s.count(velho) == 1, f'célula {cel}: trecho não encontrado (ou repetido): {velho[:80]!r}'
    nb.cells[cel].source = s.replace(velho, novo)


for c in nb.cells:
    if c.cell_type == 'code':
        c.outputs, c.execution_count = [], None

troca(3, """RUNS = ([dict(arch=a, views='frontal', seed=s) for a in ('effb0', 'dinov3_vitb16') for s in (42, 43, 44)]
        + [dict(arch='effb4', views='frontal', seed=s) for s in (42, 43, 44)])""",
      """RUNS = [dict(arch='effb0', views='frontal', seed=42)]   # um treino novo: B0 com equalização de histograma""")
troca(3, "RUN_BENCHMARK = True ", "RUN_BENCHMARK = False")
troca(3, "MAX_EPOCHS  = 50 ", "MAX_EPOCHS  = 30 ")
troca(3, "RUN_TAG = 'reg' + ('_aug' if AUGMENT else '')",
      "RUN_TAG = 'reg' + ('_aug' if AUGMENT else '') + '_harmequalizacao'   # nome próprio: não colide com o Cenário 1")

troca(11, """    # uint8 (B,H,W) -> float normalizado com estatísticas do ImageNet (B,3,H,W)
    x = x.to(device, non_blocking=True).float().div_(255).unsqueeze(1)""",
      """    # uint8 (B,H,W) -> equalização global de histograma de cada imagem (mesma conta do treino misto, Cenário 4)
    # -> float normalizado com estatísticas do ImageNet (B,3,H,W)
    xb = x.to(device, non_blocking=True); n_img = xb.shape[0]; flat = xb.reshape(n_img, -1).long()
    cnt = torch.zeros(n_img, 256, device=device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
    cdf = cnt.cumsum(1); c0 = cdf.gather(1, flat.min(1, keepdim=True).values)
    lut = (cdf - c0) / (cdf[:, -1:] - c0).clamp_min(1)
    x = lut.gather(1, flat).view(n_img, 1, *xb.shape[1:])""")
troca(11, """    if (run_dir / 'test_predictions.csv').exists() and (run_dir / 'val_predictions.csv').exists():
        if not stopped_by_cap(run_dir):
            print(f'[{run_dir.name}] já concluído — pulando'); return
        print(f'[{run_dir.name}] parou no limite antigo de épocas sem early stopping — reabrindo para continuar')""",
      """    if (run_dir / 'test_predictions.csv').exists() or (run_dir / 'val_predictions.csv').exists():
        print(f'[{run_dir.name}] já tem resultados — pulando (este notebook nunca reabre um treino concluído)'); return""")
troca(11, "json.dump(dict(ARCH=arch,", "json.dump(dict(HARMONIZACAO='equalizacao', ARCH=arch,")

i_treino = next(i for i, c in enumerate(nb.cells) if c.cell_type == 'code' and 'for r in RUNS:\n    train_run(**r)' in c.source)
nb.cells.insert(i_treino, nbf.v4.new_code_cell(r"""
# Trava: nenhum resultado existente é tocado
for r in RUNS:
    d = OUT_DIR / run_name(**r)
    assert d.name.endswith('_harmequalizacao'), 'a fila só pode ter o treino com equalização'
    feitos = [f for f in ('test_predictions.csv', 'val_predictions.csv', 'best.pt') if (d / f).exists()]
    estado = 'livre' if not d.exists() or not any(d.iterdir()) else ('em andamento (continua do last.pt)' if not feitos else 'concluído — será pulado')
    print(f'fila: {d.name}: {estado}')
# a equalização tem de estar ativa: uma imagem de dois níveis vira 0 e 1 depois da equalização
_t = torch.tensor([[[10, 200], [10, 200]]], dtype=torch.uint8)
_x = gpu_batch(_t)[0, 0] * STD[0, 0] + MEAN[0, 0]
assert torch.allclose(_x.flatten().float().cpu(), torch.tensor([0., 1., 0., 1.]), atol=1e-3), 'equalização inativa'
print('equalização ativa ✓')
""".strip()))

# --- inferência no CheXpert e comparação -------------------------------------------------------------------------
s4 = ''.join(c3['cells'][4]['source'])
funcs = s4[:s4.index('TESTE = {}')]
funcs = funcs.replace("CFG['chexpert']['split']", 'CX_SPLIT')
nb.cells.append(nbf.v4.new_markdown_cell(r"""
## 6. Teste no CheXpert e comparação com o modelo do Cenário 1

O teste do CheXpert é o mesmo do Cenário 3, lido do zip com o mesmo pré-processamento, e passa pela mesma
equalização do treino. A comparação usa as **mesmas imagens** e os **mesmos achados** (≥ 30 positivos na base de
teste) para o B0 do Cenário 1 (sem equalização; predições do Cenário 3 e do treino) e o B0 equalizado. Intervalos de
95% por *bootstrap* pareado de pacientes (1.000 reamostragens).
""".strip()))
nb.cells.append(nbf.v4.new_code_cell(r"""
import zipfile, threading
from sklearn.metrics import roc_curve
KALI = Path(os.environ.get('TCC2_DRIVE', '/content/drive/MyDrive/tcc2'))
CX_ZIP, CX_SPLIT = KALI / 'chexpert.zip', KALI / 'TCC2' / 'chexpert' / 'split_pacientes_seed42.csv'
PRED_DIR = KALI / 'TCC2' / 'entre_bases' / 'predicoes'

""" + funcs + r"""
local_zip = Path('/content/chexpert.zip')
if not local_zip.exists():
    print('Copiando o zip do CheXpert para o disco do Colab (~5–10 min)...'); shutil.copy(CX_ZIP, local_zip)
z = zipfile.ZipFile(local_zip)
csv_name = min((n for n in z.namelist() if n.endswith('train.csv')), key=len); prefixo = csv_name[:-len('train.csv')]
with z.open(csv_name) as f:
    te_cx = meta_chexpert(f)
tl = threading.local()
def ler(key):
    if not hasattr(tl, 'z'):
        tl.z = zipfile.ZipFile(local_zip)
    with tl.z.open(prefixo + key) as f:
        return load_img_chexpert(f)
with ThreadPoolExecutor(16) as ex:
    imgs_cx = np.stack(list(tqdm(ex.map(ler, te_cx['key']), total=len(te_cx), desc='CheXpert: teste', mininterval=10)))
te_cx['id'] = te_cx['Path']
print(f'CheXpert: {len(te_cx)} imagens de teste')

run_eq = OUT_DIR / run_name(**RUNS[0])
model, _, _ = build_model('effb0'); model.load_state_dict(torch.load(run_eq / 'best.pt', map_location=device)); model.eval()
ps = []
with torch.no_grad():
    for i in tqdm(range(0, len(imgs_cx), 256), desc='inferência', mininterval=10):
        with torch.autocast('cuda', dtype=torch.float16):
            ps.append(torch.sigmoid(model(gpu_batch(torch.from_numpy(imgs_cx[i:i + 256]))).float()).cpu().numpy())
ps = np.concatenate(ps)
pred_cx = te_cx[['id', 'patient', 'Sex', 'Age']].copy()
for j, l in enumerate(LABELS):
    pred_cx[f'y_{l}'] = te_cx[l].to_numpy(); pred_cx[f'p_{l}'] = ps[:, j]
pred_cx.to_csv(PRED_DIR / 'effb0_harmequalizacao_treino_brax_teste_chexpert.csv', index=False)
del model; torch.cuda.empty_cache()
""".strip()))
nb.cells.append(nbf.v4.new_code_cell(r"""
def macro(Y, P, ks):
    return float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in ks]))

def compara(base_teste, ref, novo, chave):
    j = ref.merge(novo, on=chave, suffixes=('_ref', '_eq'))
    assert len(j) == len(ref) == len(novo), 'conjuntos de teste diferentes'
    Y = j[[f'y_{l}_ref' for l in LABELS]].to_numpy() > 0.5
    assert (Y == (j[[f'y_{l}_eq' for l in LABELS]].to_numpy() > 0.5)).all(), 'rótulos diferentes'
    Pr, Pe = j[[f'p_{l}_ref' for l in LABELS]].to_numpy(), j[[f'p_{l}_eq' for l in LABELS]].to_numpy()
    ks = [k for k in range(len(LABELS)) if Y[:, k].sum() >= 30 and (~Y[:, k]).sum() >= 30]
    a_r, a_e = macro(Y, Pr, ks), macro(Y, Pe, ks)
    cod = pd.factorize(j['patient_ref'].astype(str))[0]; grupos = pd.Series(np.arange(len(cod))).groupby(cod).indices
    lista = [grupos[k] for k in range(cod.max() + 1)]; rng = np.random.default_rng(2026); bs = []
    for _ in range(1000):
        ii = np.concatenate([lista[k] for k in rng.integers(0, len(lista), len(lista))])
        ok = [k for k in ks if 0 < Y[ii, k].sum() < len(ii)]
        bs.append((macro(Y[ii], Pr[ii], ok), macro(Y[ii], Pe[ii], ok)))
    bs = np.array(bs); lo = np.percentile(bs, 2.5, axis=0); hi = np.percentile(bs, 97.5, axis=0)
    dl, dh = np.percentile(bs[:, 1] - bs[:, 0], [2.5, 97.5])
    por_achado = pd.DataFrame({'base_teste': base_teste, 'achado': [LABELS[k] for k in ks], 'n_pos': Y[:, ks].sum(0),
                               'AUC_cenario1': [roc_auc_score(Y[:, k], Pr[:, k]) for k in ks],
                               'AUC_equalizado': [roc_auc_score(Y[:, k], Pe[:, k]) for k in ks]})
    return dict(base_teste=base_teste, n_imagens=len(j), n_achados=len(ks), AUC_cenario1=a_r, ic1_inf=lo[0], ic1_sup=hi[0],
                AUC_equalizado=a_e, iceq_inf=lo[1], iceq_sup=hi[1], dif=a_e - a_r, dif_inf=dl, dif_sup=dh), por_achado

ref_cx = pd.read_csv(PRED_DIR / 'effb0_treino_brax_teste_chexpert.csv', dtype={'id': str, 'patient': str})
r_cx, a_cx = compara('chexpert', ref_cx, pred_cx.astype({'patient': str}), ['id'])
ref_bx = pd.read_csv(OUT_DIR / 'effb0_seed42_uones_frontal_pw50_esauc_reg' / 'test_predictions.csv', dtype={'patient': str})
eq_bx = pd.read_csv(run_eq / 'test_predictions.csv', dtype={'patient': str})
r_bx, a_bx = compara('brax', ref_bx[['PngPath', 'patient'] + [c for c in ref_bx if c[:2] in ('y_', 'p_')]],
                     eq_bx[['PngPath', 'patient'] + [c for c in eq_bx if c[:2] in ('y_', 'p_')]], ['PngPath'])
RES = pd.DataFrame([r_bx, r_cx]); ACH = pd.concat([a_bx, a_cx])
RES.to_csv(KALI / 'TCC2' / 'entre_bases' / 'brax_equalizado_resumo.csv', index=False)
ACH.to_csv(KALI / 'TCC2' / 'entre_bases' / 'brax_equalizado_por_achado.csv', index=False)
print(RES.round(4).to_string(index=False)); print(ACH.round(3).to_string(index=False))
print('Copie entre_bases/brax_equalizado_resumo.csv e brax_equalizado_por_achado.csv para o repositório local; as predições ficam no Drive.')
""".strip()))

nb.cells.insert(0, nbf.v4.new_markdown_cell(r"""
# BRAX com equalização de histograma — o modelo do BRAX passa a funcionar no CheXpert?

No Cenário 3, o EfficientNet-B0 treinado no BRAX caiu para AUC 0,555 no CheXpert (quase um chute). Uma explicação
possível é a intensidade das imagens: as do CheXpert já vêm equalizadas e as do BRAX não (um classificador separa as
bases pelo histograma com AUC 0,97). Este notebook **treina o mesmo B0 no BRAX com equalização de histograma** (mesmo
split, cache e receita do Cenário 1; a equalização é a do treino misto) e o testa no BRAX e no CheXpert, comparando com
o B0 do Cenário 1 nas mesmas imagens. Se a queda vier da intensidade, o AUC no CheXpert deve subir bastante.

**Nada existente é alterado:** o treino tem nome próprio (`..._reg_harmequalizacao`), um treino com resultados nunca
é reaberto e a célula de trava confere a fila e que a equalização está ativa.

**Como rodar:** Colab com GPU T4, *Executar tudo*. ~15–20 min de treino (o B0 do Cenário 1 levou ~15 min), mais a
cópia do cache do BRAX e do zip do CheXpert (~10–15 min) e a leitura do teste do CheXpert. Saídas: o treino em
`physionet_org/TCC2/brax_effb0/effb0_seed42_..._harmequalizacao/` (por imagem, só no Drive) e os agregados
`TCC2/entre_bases/brax_equalizado_resumo.csv` e `brax_equalizado_por_achado.csv`.
""".strip()))
nbf.write(nb, str(AQUI / 'brax_equalizado.ipynb'))
print('ok')
