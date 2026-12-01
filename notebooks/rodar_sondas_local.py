"""Roda notebooks/sondas_gradcam.ipynb no PC com a RX 9070 XT (ROCm) e junta as saídas.

Executa as células de código do notebook como script (sem nbconvert), com SONDAS_LOCAL=<arquitetura>: um processo
por arquitetura, porque no ROCm criar a CNN depois do ViT no mesmo processo trava a GPU ("Memory Fault"). Se o
processo cair (sinal da GPU), até 3 tentativas; uma exceção do Python para tudo na hora. Uma arquitetura já concluída (gradcam_zonas.csv gravado) não roda de novo.

Entradas (ver o ramo SONDAS_LOCAL na primeira célula): TRABALHO/sondas_gradcam/entradas/, com os best.pt e
test_predictions.csv oficiais e os splits copiados do Drive; CheXpert em CHEXPERT_DADOS; BRAX em TRABALHO/dados/brax.
Saídas: TRABALHO/sondas_gradcam/saida/<arquitetura>/ e, juntas, TRABALHO/sondas_gradcam/saida/final/ (mesmos nomes de
arquivo do Colab). Só os agregados vão para analises/sondas_gradcam/; por_imagem/ fica fora do repositório.

    python -u notebooks/rodar_sondas_local.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
TRAB = Path(os.environ.get('TCC2_TRABALHO', str(Path(__file__).resolve().parents[1] / 'trabalho')))
SAIDAS = TRAB / 'sondas_gradcam' / 'saida'
FINAL = SAIDAS / 'final'
ARCHS = ['effb0', 'dinov3_vitb16']
BASES = ['chexpert', 'brax']
AGREGADOS = ['sondas.csv', 'sondas_nf.csv', 'gradcam_zonas.csv']

celulas = [''.join(c['source']) for c in json.load(open(AQUI / 'sondas_gradcam.ipynb'))['cells'] if c['cell_type'] == 'code']
script = '\n\n'.join(celulas).replace('from tqdm.auto import tqdm', 'from tqdm import tqdm')

for arch in ARCHS:
    if (SAIDAS / arch / 'gradcam_zonas.csv').exists():
        print(f'{arch}: já concluído em {SAIDAS / arch}, pulado', flush=True)
        continue
    # SEM_FP16: inferência em fp32. Em fp16 no ROCm, o B0 do BRAX fica abaixo do critério de conferência (correlação
    # mínima 0,99825, nos rótulos quase constantes); em fp32 todos os rótulos passam de 0,999
    env = {**os.environ, 'SONDAS_LOCAL': arch, 'SEM_FP16': '1', 'MIOPEN_FIND_MODE': 'NORMAL', 'MPLBACKEND': 'Agg'}
    for tentativa in range(1, 4):
        print(f'===== {arch}: tentativa {tentativa}', flush=True)
        rc = subprocess.run([sys.executable, '-u', '-c', script], env=env, cwd=AQUI).returncode
        if rc == 0:
            break
        if rc == 1:   # exceção do Python (erro no código ou conferência que falhou): repetir não adianta
            sys.exit(f'{arch}: erro (código 1); veja o log acima')
        print(f'{arch}: processo terminou com código {rc} (falha da GPU?); tentando de novo', flush=True)
    else:
        sys.exit(f'{arch}: falhou nas 3 tentativas')

# Junta as duas arquiteturas nos mesmos arquivos que o Colab gravaria
(FINAL / 'por_imagem').mkdir(parents=True, exist_ok=True)
for nome in AGREGADOS:
    pd.concat([pd.read_csv(SAIDAS / a / nome) for a in ARCHS]).to_csv(FINAL / nome, index=False)
for a in ARCHS:
    for f in (SAIDAS / a / 'por_imagem').glob('*.csv'):
        shutil.copy2(f, FINAL / 'por_imagem' / f.name)
npz = {}
for a in ARCHS:
    with np.load(SAIDAS / a / 'gradcam_mapas_medios.npz') as z:
        npz.update({k: z[k] for k in z.files})
np.savez_compressed(FINAL / 'gradcam_mapas_medios.npz', **npz)

# Figura dos mapas médios: a última célula do notebook, com os mapas das duas arquiteturas
MAPAS = {tuple(k.split('|')): v for k, v in npz.items() if not k.startswith('n|')}
feitos = set(pd.read_csv(FINAL / 'sondas.csv').pipe(lambda d: zip(d.base, d.modelo)))
PULADOS = [f'{a} em {b}' for a in ARCHS for b in BASES if (b, a) not in feitos]
exec(celulas[-1], {'MAPAS': MAPAS, 'SAIDA': FINAL, 'PULADOS': PULADOS})
print('Juntado em', FINAL)
