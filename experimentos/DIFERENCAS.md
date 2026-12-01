# Diferenças entre os laços de treino do CheXpert e do BRAX

Comparação de `notebooks/treino_chexpert_arquiteturas.ipynb` (células 2–10) com `notebooks/treino_brax_arquiteturas.ipynb`
(células 3–11), feita antes de unificar o código em `experimentos/comum.py`. **As diferenças foram preservadas:** cada
base continua com o seu cronograma e a sua ordem de dados, para que o E2 reproduza o Cenário 1.

| Aspecto | CheXpert | BRAX | Em `comum.py` |
|---|---|---|---|
| Unidade de treino | rodada = 1/4 de época (`ROUNDS_PER_EPOCH = 4`; Cenário 2: 2) | época | `CRONOGRAMA[base]`; a unidade é "rodada" ou "época" |
| Ordem dos dados | por rodada: `default_rng(seed * 1000 + época).permutation(n)`, fatia `k` de `n // 4`; um `DataLoader` novo por rodada, `drop_last` | um `DataLoader(shuffle=True, generator=torch.Generator(seed))` criado uma vez; o mesmo gerador é passado aos `DataLoader`s de validação e teste (eles também consomem números dele) | igual em cada base |
| Aquecimento da lr | 1 rodada (~1/4 de época) | 1 época | 1 unidade |
| `ReduceLROnPlateau` | paciência 2 rodadas | paciência 2 épocas | 2 unidades |
| Early stopping | 6 rodadas sem melhora (1,5 época), mínimo 8 rodadas (2 épocas) | 6 épocas sem melhora, mínimo 8 épocas | 6 e 8 unidades |
| Limite | 25 épocas (100 rodadas) | 50 épocas | igual |
| Micro-lote | automático pela memória da GPU (`auto_micro`) | fixo por arquitetura (B0 128, ViT 64) | igual; numa GPU de 16 GB dá o mesmo valor |
| Formato de memória | `contiguous_format` no ROCm, `channels_last` na NVIDIA | sempre `channels_last` | regra do CheXpert nas duas bases (só muda o layout, não a conta) |
| `MIN_POS_VAL` | 20 | 20 | 20 |
| Perda de treino registrada | média por imagem vista | soma dividida pelo tamanho do conjunto | média por imagem vista (só registro, não entra em decisão) |
| Retomada | restaura modelo, otimizador, scheduler, scaler e RNG de CPU/GPU | idem; o `torch.Generator` do `DataLoader` não é restaurado | idem (a ordem após uma retomada no BRAX difere da de um treino sem interrupção, como no notebook) |
| Cache das imagens | JPEG com `draft`, cinza, bilinear 224 | PNG com normalização mínimo–máximo para uint8, bilinear 224 (shards do Drive) | igual; o memmap do BRAX é montado dos shards uma vez em `cache/brax_frontal_224/` |

## O que mudou em relação aos notebooks (necessário para a ablação)

- Rótulos com três estados (`yraw_*`: −1, 0, 1, vazio) e política de incerteza por treino (`ones`, `zeros`, `ignorar`).
- Perda única com máscara e peso de amostra (`comum.perda`), normalizada pelo total de entradas válidas do lote
  efetivo. Com máscara toda 1 e sem peso, é idêntica a `BCEWithLogitsLoss(pos_weight)` com a ponderação por
  micro-lote dos notebooks (`testes.py unidade`).
- `pos_weight` opcional, contado só nas entradas válidas (no E2 é igual ao dos notebooks).
- Aumento de dados opcional (o mesmo `gpu_batch` dos notebooks).
- Peso de amostra demográfico (E4) e condicionado ao rótulo (E5).
- Validação e seleção do `best.pt` sempre com rótulos U-Ones; predições exportadas com `y_*` (U-Ones) e `yraw_*`.
- `MIOPEN_FIND_MODE=NORMAL` (os notebooks usam `FAST`): nesta RX 9070 XT o B0 treina a 633 img/s contra 433. Só muda a
  escolha de kernels do MIOpen.
- Um treino por processo (`rodar_fila.py`): nesta GPU, criar uma CNN no mesmo processo depois do ViT derruba a GPU.

## Reprodução da inferência (6.3)

Com os `best.pt` de referência do B0 semente 42 (treinados na T4 do Colab), o código novo nesta máquina reproduz o
teste com correlação ≥ 0,9997 nos achados elegíveis e |ΔAUC macro| ≤ 0,0001 nas duas bases. Nos 4 achados quase sem
positivos do BRAX (Edema, Enlarged Cardiomediastinum, Pneumothorax, Pleural Other; escores médios de 1–3%), a
correlação fica entre 0,998 e 0,999 (ruído do fp16 entre GPUs). Esses achados já ficam fora do AUC macro (< 30
positivos no teste). Por isso o critério de 6.3 é aplicado aos achados elegíveis (`reproducao_inferencia.csv` traz os 14).

## Bloco D

- **Cenário 2b (idade):** `conjunto_treino_c2b` porta a célula 12 de `cenario2b_idade_chexpert.ipynb`: 20 mil imagens,
  só imagens das faixas 40-59 e 80+, pacientes nas duas faixas excluídos, 50% de cada sexo por faixa, filas com
  semente `2000 + rep`. Cronograma `cenario2b` = o do notebook: 2 rodadas por época, máx. 34 épocas, mín. 11 rodadas,
  paciência 8, paciência do scheduler 3, aquecimento 1. Conferido em `testes.py unidade`: os 15 conjuntos (imagens e
  % feminino) e a tabela `conjuntos_treino_rep0.csv` são reproduzidos exatamente.
- **U-Zeros (D3):** E2 com `--incerteza zeros`; sai em `ablacao/bloco_d/chexpert/` para não se misturar ao E2.
- **ViT no BRAX (D2) e E4 só por sexo (D4):** em `ablacao/bloco_d/brax/` (e `.../chexpert/` no D4).
- **Prazo na fila (`rodar_fila.py --ate`):** um treino cuja estimativa (`horas_est`) passa do prazo não começa; o que
  estiver rodando no prazo recebe SIGTERM e retoma do `last.pt` na próxima execução. No teste, a 1ª retomada logo
  depois do SIGTERM caiu com "Memory Fault" da GPU (código −6) e a 2ª tentativa terminou normalmente: as tentativas
  automáticas da fila cobrem isso.
