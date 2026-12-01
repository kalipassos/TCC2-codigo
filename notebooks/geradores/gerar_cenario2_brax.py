"""Gera notebooks/cenario2_brax.ipynb (python notebooks/geradores/gerar_cenario2_brax.py).

Cenário 2 no BRAX: proporção controlada de sexo no treino (0, 25, 50, 75 e 100% de imagens do sexo feminino), como o
Cenário 2 do CheXpert (cenario2_larrazabal_chexpert.ipynb), com 5 repetições = 25 treinos da EfficientNet-B0.

Parte do treino_brax_arquiteturas.ipynb (mesmos dados, cache, partição por paciente, receita e avaliação do Cenário 1
do BRAX) e muda só:
  1. saídas numa pasta NOVA (TCC2/brax_cenario2), e a partição é LIDA da pasta do Cenário 1 (nunca recriada);
  2. train_run aceita o conjunto de pacientes de treino e um nome; um treino com predições nunca é reaberto;
  3. conjuntos montados como no CheXpert: filas de pacientes de cada sexo embaralhadas com default_rng(1000 + rep),
     cada braço pega pacientes do início de cada fila (com todas as suas imagens) até N_TREINO imagens; semente de
     treino 42 + rep. N_TREINO = 6.000 (o BRAX tem 6.694 imagens frontais masculinas no treino; o braço de 0% precisa
     de N_TREINO imagens de homens, e a folga deixa as repetições diferentes entre si);
  4. trava antes dos treinos, tabela dos conjuntos e, no fim, a análise (notebooks/analise_cenario2_brax.py embutido).
"""
from pathlib import Path

import nbformat as nbf

AQUI = Path(__file__).resolve().parents[1]
nb = nbf.read(str(AQUI / 'treino_brax_arquiteturas.ipynb'), as_version=4)
for c in nb.cells:
    if c.cell_type == 'code':
        c.outputs, c.execution_count = [], None


def idx(trecho):
    achados = [i for i, c in enumerate(nb.cells) if c.cell_type == 'code' and trecho in c.source]
    assert len(achados) == 1, f'{trecho!r}: {achados}'
    return achados[0]


def troca(trecho_celula, velho, novo):
    i = idx(trecho_celula); s = nb.cells[i].source
    assert s.count(velho) == 1, f'trecho não encontrado (ou repetido): {velho[:90]!r}'
    nb.cells[i].source = s.replace(velho, novo)


# ---------------------------------------------------------------- 1. configuração
CFG = 'OUT_DIR    = DRIVE'
troca(CFG, "OUT_DIR    = DRIVE / 'TCC2' / 'brax_effb0'      # mesma pasta dos treinos do B0 (mesmo split, comparação direta)",
      "OUT_DIR    = DRIVE / 'TCC2' / 'brax_cenario2'   # pasta NOVA: nada do Cenário 1 é tocado\n"
      "SPLIT_DIR  = DRIVE / 'TCC2' / 'brax_effb0'      # partição por paciente do Cenário 1 (só leitura)")
troca(CFG, """RUNS = ([dict(arch=a, views='frontal', seed=s) for a in ('effb0', 'dinov3_vitb16') for s in (42, 43, 44)]
        + [dict(arch='effb4', views='frontal', seed=s) for s in (42, 43, 44)])""",
      "RUNS = []   # a fila do Cenário 2 é montada na seção 5")
troca(CFG, "RUN_BENCHMARK = True ", "RUN_BENCHMARK = False")
troca(CFG, "NUM_WORKERS = 2", "NUM_WORKERS = min(8, os.cpu_count() or 2)   # A100 do Colab tem 12 vCPUs")
troca(CFG, "from pathlib import Path\n", "import os\nfrom pathlib import Path\n")
i = idx(CFG)
nb.cells[i].source += '''

# --- Cenário 2 no BRAX: proporção controlada de sexo (como no CheXpert) ----------
ARCH = 'effb0'
PROPORCOES_FEMININO = [0.0, 0.25, 0.5, 0.75, 1.0]
N_TREINO = 6_000            # imagens por conjunto (o BRAX tem 6.694 imagens frontais masculinas no treino)
REPETICOES = [0, 1, 2, 3, 4]   # filas com default_rng(1000 + rep); semente de treino 42 + rep (igual ao CheXpert)
'''

# ---------------------------------------------------------------- 2. partição lida do Cenário 1
troca("split_file = ", "split_file = OUT_DIR / f'split_pacientes_seed{SPLIT_SEED}.csv'",
      "split_file = SPLIT_DIR / f'split_pacientes_seed{SPLIT_SEED}.csv'\n"
      "assert split_file.exists(), f'Partição do Cenário 1 não encontrada: {split_file}'   # nunca recria a partição")

# ---------------------------------------------------------------- 3. train_run com conjunto de pacientes
T = 'def train_run('
troca(T, "def train_run(arch, views, seed):", "def train_run(arch, views, seed, nome=None, pacientes_treino=None, extra_cfg=None):")
troca(T, "    run_dir = OUT_DIR / run_name(arch, views, seed); run_dir.mkdir(parents=True, exist_ok=True)",
      "    run_dir = OUT_DIR / (nome or run_name(arch, views, seed)); run_dir.mkdir(parents=True, exist_ok=True)")
troca(T, """    if (run_dir / 'test_predictions.csv').exists() and (run_dir / 'val_predictions.csv').exists():
        if not stopped_by_cap(run_dir):
            print(f'[{run_dir.name}] já concluído — pulando'); return
        print(f'[{run_dir.name}] parou no limite antigo de épocas sem early stopping — reabrindo para continuar')""",
      """    if (run_dir / 'test_predictions.csv').exists() and (run_dir / 'val_predictions.csv').exists():
        print(f'[{run_dir.name}] já concluído — pulando'); return""")
troca(T, "    dfs = {s: meta[meta['split'] == s].reset_index(drop=True) for s in ('train', 'val', 'test')}\n",
      """    dfs = {s: meta[meta['split'] == s].reset_index(drop=True) for s in ('train', 'val', 'test')}
    if pacientes_treino is not None:   # Cenário 2: só os pacientes do conjunto (validação e teste não mudam)
        dfs['train'] = dfs['train'][dfs['train']['patient'].isin(pacientes_treino)].reset_index(drop=True)
        extra_cfg = dict(extra_cfg or {}, IMAGENS_TREINO=len(dfs['train']), PACIENTES_TREINO=int(dfs['train']['patient'].nunique()),
                         PCT_FEMININO_TREINO=round(100 * float((dfs['train']['Sex'] == 'Female').mean()), 2))
        print(f"treino: {extra_cfg['IMAGENS_TREINO']} imagens, {extra_cfg['PACIENTES_TREINO']} pacientes, "
              f"{extra_cfg['PCT_FEMININO_TREINO']}% feminino")
""")
troca(T, "                   MIN_POS_VAL=MIN_POS_VAL, SCHED_PATIENCE=SCHED_PATIENCE, LABELS=LABELS),",
      "                   MIN_POS_VAL=MIN_POS_VAL, SCHED_PATIENCE=SCHED_PATIENCE, LABELS=LABELS, **(extra_cfg or {})),")

# ---------------------------------------------------------------- 4. conjuntos, trava, fila e análise
i_treino = idx('for r in RUNS:\n    train_run(**r)')
nb.cells[i_treino] = nbf.v4.new_code_cell(r"""# Repetição por fora: cada repetição completa os 5 braços antes da próxima (dá para analisar resultados parciais)
t_ini = time.time()
for rep in REPETICOES:
    for prop in PROPORCOES_FEMININO:
        train_run(ARCH, 'frontal', seed=SPLIT_SEED + rep, nome=nome_treino(prop, rep), pacientes_treino=conjunto_treino(prop, rep),
                  extra_cfg=dict(CENARIO='cenario2_brax', PROP_FEMININO=prop, REPETICAO=rep, N_TREINO_ALVO=N_TREINO))
        print(f'tempo acumulado: {(time.time() - t_ini) / 60:.0f} min')
""")
conjuntos = nbf.v4.new_code_cell(r"""# Conjuntos de treino com proporção controlada de sexo (mesma regra do Cenário 2 do CheXpert)
treino_all = meta_all[(meta_all['split'] == 'train') & (meta_all['view_group'] == 'frontal') & meta_all['Sex'].isin(['Female', 'Male'])]
img_por_pac = treino_all.groupby('patient').size()
sexo_pac = treino_all.groupby('patient')['Sex'].first()
for sexo in ('Female', 'Male'):
    disp = int(img_por_pac[sexo_pac == sexo].sum())
    print(f'{sexo}: {int((sexo_pac == sexo).sum())} pacientes, {disp} imagens frontais no treino')
    assert disp >= N_TREINO, f'Imagens de {sexo} insuficientes para N_TREINO={N_TREINO}'

def pacientes_ate(fila, alvo):
    # pacientes do início da fila até somar `alvo` imagens (todas as imagens de cada paciente entram juntas)
    if alvo <= 0:
        return []
    acum = img_por_pac.loc[fila].to_numpy().cumsum()
    return list(fila[:int(np.searchsorted(acum, alvo)) + 1])

def conjunto_treino(prop, rep):
    rng = np.random.default_rng(1000 + rep)
    fem = rng.permutation(sexo_pac.index[sexo_pac == 'Female'].to_numpy())
    mas = rng.permutation(sexo_pac.index[sexo_pac == 'Male'].to_numpy())
    alvo_f = round(prop * N_TREINO)
    return set(pacientes_ate(fem, alvo_f)) | set(pacientes_ate(mas, N_TREINO - alvo_f))

def nome_treino(prop, rep):
    return f'{ARCH}_fem{int(round(prop * 100)):03d}_rep{rep}'

# Tabela agregada (sem dados por imagem): tamanho, % feminino, idade e prevalência de cada achado por braço
linhas = []
for rep in REPETICOES:
    for prop in PROPORCOES_FEMININO:
        d = treino_all[treino_all['patient'].isin(conjunto_treino(prop, rep))]
        idade = pd.to_numeric(d['Age'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
        linhas.append({'rep': rep, 'prop_feminino_alvo': prop, 'imagens': len(d), 'pacientes': d['patient'].nunique(),
                       'pct_feminino_real': round(100 * (d['Sex'] == 'Female').mean(), 1), 'idade_media': round(idade.mean(), 1),
                       **{l: round(d[l].mean(), 3) for l in LABELS}})
conjuntos = pd.DataFrame(linhas)
conjuntos.to_csv(OUT_DIR / 'conjuntos_treino.csv', index=False)
print(conjuntos[conjuntos.rep == 0].set_index('prop_feminino_alvo').drop(columns='rep').T.to_string())
assert conjuntos['imagens'].between(N_TREINO, N_TREINO + 50).all(), 'tamanho de conjunto fora do esperado'
""")
trava = nbf.v4.new_code_cell(r"""# Trava: confere que a fila só escreve na pasta nova e mostra o estado de cada treino
assert OUT_DIR.name == 'brax_cenario2' and OUT_DIR != SPLIT_DIR
for rep in REPETICOES:
    for prop in PROPORCOES_FEMININO:
        d = OUT_DIR / nome_treino(prop, rep)
        estado = ('concluído — será pulado' if (d / 'test_predictions.csv').exists()
                  else 'em andamento (continua do last.pt)' if (d / 'last.pt').exists() else 'livre')
        print(f'{d.name}: {estado}')
""")
analise_src = (AQUI / 'analise_cenario2_brax.py').read_text(encoding='utf-8')
analise = nbf.v4.new_code_cell("# Análise (cópia de notebooks/analise_cenario2_brax.py). Pode rodar com resultados parciais.\n"
                               "import sys\nsys.argv = ['analise', str(OUT_DIR), '1000']\n" + analise_src)
md_conj = nbf.v4.new_markdown_cell("## 6. Conjuntos de treino, trava e fila do Cenário 2")
md_an = nbf.v4.new_markdown_cell("## 7. Análise\n\nGrava só tabelas agregadas em `brax_cenario2/estatistica/` "
                                 "(essas podem ir para o git; as predições por imagem ficam só no Drive).")
i_treino = idx('for rep in REPETICOES:\n    for prop in PROPORCOES_FEMININO:\n        train_run(')
nb.cells[i_treino:i_treino] = [md_conj, conjuntos, trava]

# o resumo antigo (usa run_name/RUNS) vira a análise
i_resumo = idx('# Resumo rápido')
nb.cells[i_resumo:i_resumo + 1] = [md_an, analise]

nb.cells.insert(0, nbf.v4.new_markdown_cell(r"""
# Cenário 2 no BRAX — proporção controlada de sexo no treino

Mesmo desenho do Cenário 2 do CheXpert (replicação adaptada de Larrazabal et al., 2020): conjuntos de treino de
**6.000 imagens** com **0, 25, 50, 75 e 100%** de imagens do sexo feminino, montados por paciente, **5 repetições**
(25 treinos da EfficientNet-B0), todos avaliados no **mesmo conjunto de teste** do Cenário 1 do BRAX (3.892 imagens).
Mesmos dados, cache, partição e receita do Cenário 1 do BRAX (U-Ones, `pos_weight` com teto 50, AdamW, escolha pelo
AUC de validação, early stopping).

**Como rodar (A100):** Ambiente de execução → Alterar o tipo → A100. Depois, Executar tudo. O cache das imagens já
está no Drive (`TCC2/cache_brax_224`) e só é copiado. Tempo estimado: ~5 a 8 min por treino, ~2 a 3 h no total.
Se a sessão cair, rode tudo de novo: os treinos concluídos são pulados e o que estava em andamento continua do
`last.pt`.

**Nada existente é alterado:** saídas em `physionet_org/TCC2/brax_cenario2/`; a partição é só lida de `brax_effb0/`.
As predições por imagem ficam só no Drive (acordo de uso do PhysioNet). Para o repositório, traga apenas
`brax_cenario2/conjuntos_treino.csv` e a pasta `brax_cenario2/estatistica/`.
""".strip()))
nbf.write(nb, str(AQUI / 'cenario2_brax.ipynb'))
print('ok:', AQUI / 'cenario2_brax.ipynb', len(nb.cells), 'células')
