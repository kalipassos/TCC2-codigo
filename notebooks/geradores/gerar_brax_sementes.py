"""Gera notebooks/treino_brax_sementes.ipynb (python notebooks/geradores/gerar_brax_sementes.py).

Cópia do treino_brax_arquiteturas.ipynb (mesmos dados, split, cache e receita dos treinos de semente 42 do Cenário 1)
com três mudanças, todas para não tocar em nenhum resultado existente:
  1. a fila tem só treinos NOVOS: EfficientNet-B0 e DINOv3 ViT-B/16 com as sementes 43 e 44;
  2. um treino que já tem predições gravadas nunca é reaberto (no original, um treino parado no limite de épocas era
     reaberto e regravado; isso alcançaria o B4 semente 42);
  3. antes de treinar, uma célula confere que as pastas da fila não têm resultados e lista o que existe na pasta.
O limite de épocas é o mesmo dos treinos de semente 42 (30); todos pararam antes por early stopping.
"""
import json
from pathlib import Path

import nbformat as nbf

AQUI = Path(__file__).resolve().parents[1]
nb = nbf.read(str(AQUI / 'treino_brax_arquiteturas.ipynb'), as_version=4)


def troca(cel, velho, novo):
    s = nb.cells[cel].source
    assert s.count(velho) == 1, f'célula {cel}: trecho não encontrado (ou repetido): {velho[:80]!r}'
    nb.cells[cel].source = s.replace(velho, novo)


for c in nb.cells:                                   # sem saídas antigas
    if c.cell_type == 'code':
        c.outputs, c.execution_count = [], None

troca(3, """RUNS = ([dict(arch=a, views='frontal', seed=s) for a in ('effb0', 'dinov3_vitb16') for s in (42, 43, 44)]
        + [dict(arch='effb4', views='frontal', seed=s) for s in (42, 43, 44)])""",
      """RUNS = [dict(arch=a, views='frontal', seed=s) for a in ('effb0', 'dinov3_vitb16') for s in (43, 44)]   # só treinos novos""")
troca(3, "RUN_BENCHMARK = True ", "RUN_BENCHMARK = False")
troca(3, "MAX_EPOCHS  = 50 ", "MAX_EPOCHS  = 30 ")
s = nb.cells[11].source
velho = """    if (run_dir / 'test_predictions.csv').exists() and (run_dir / 'val_predictions.csv').exists():
        if not stopped_by_cap(run_dir):
            print(f'[{run_dir.name}] já concluído — pulando'); return
        print(f'[{run_dir.name}] parou no limite antigo de épocas sem early stopping — reabrindo para continuar')"""
novo = """    if (run_dir / 'test_predictions.csv').exists() or (run_dir / 'val_predictions.csv').exists():
        print(f'[{run_dir.name}] já tem resultados — pulando (este notebook nunca reabre um treino concluído)'); return"""
assert s.count(velho) == 1
nb.cells[11].source = s.replace(velho, novo)

i_treino = next(i for i, c in enumerate(nb.cells) if c.cell_type == 'code' and 'for r in RUNS:\n    train_run(**r)' in c.source)
guarda = nbf.v4.new_code_cell(r"""# Trava: nenhum resultado existente é tocado. Mostra o que já existe e confirma que as pastas da fila estão livres
existentes = sorted(p.name for p in OUT_DIR.iterdir() if p.is_dir())
print('Pastas já existentes em', OUT_DIR, '(nenhuma é alterada):'); print('  ' + '\n  '.join(existentes))
for r in RUNS:
    d = OUT_DIR / run_name(**r)
    feitos = [f for f in ('test_predictions.csv', 'val_predictions.csv', 'best.pt') if (d / f).exists()]
    estado = 'livre' if not d.exists() or not any(d.iterdir()) else ('em andamento (continua do last.pt)' if not feitos else 'concluído — será pulado')
    print(f'fila: {d.name}: {estado}')
    assert d.name not in {'effb0_seed42_uones_frontal_pw50_esauc_reg', 'dinov3_vitb16_seed42_uones_frontal_pw50_esauc_reg',
                          'effb4_seed42_uones_frontal_pw50_esauc_reg'}, 'a fila não pode incluir os treinos do Cenário 1'
""")
nb.cells.insert(i_treino, guarda)
nb.cells.insert(0, nbf.v4.new_markdown_cell(r"""
# BRAX — sementes adicionais (43 e 44) para conferir o subdiagnóstico do sexo feminino

O subdiagnóstico do sexo feminino no BRAX apareceu nos três modelos de semente 42, mas só foi estatisticamente
sustentado no DINOv3 ViT-B/16. Este notebook treina **EfficientNet-B0 e DINOv3 ViT-B/16 com as sementes 43 e 44**, com
o mesmo split, o mesmo cache e a mesma receita, para ver se o resultado se repete ou é variação de treino.

**Nada existente é alterado:** a fila só tem treinos novos, um treino com predições gravadas nunca é reaberto e a
célula de trava (antes dos treinos) confere isso. Saídas em `physionet_org/TCC2/brax_effb0/<arquitetura>_seed43_...`
e `..._seed44_...`. Tempo estimado (pelos treinos de semente 42): B0 ~15 min e ViT ~25 min por treino, mais a cópia do
cache; ~1h30 no total. As predições por imagem ficam só no Drive.
""".strip()))
nbf.write(nb, str(AQUI / 'treino_brax_sementes.ipynb'))
print('ok')
