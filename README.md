# Viés demográfico em classificadores de radiografias de tórax: código

Código do Trabalho de Conclusão de Curso (Engenharia, UnB/FGA) que avalia diferenças de desempenho por sexo e por
faixa etária em classificadores de achados em radiografias de tórax treinados no CheXpert e no BRAX.

Este repositório contém os notebooks e scripts usados nos resultados do texto e as **tabelas agregadas** que eles
produziram (métricas por grupo e por achado, contrastes, intervalos de confiança e contagens). Ele não inclui
imagens, metadados por imagem, predições nem pesos de modelos.

## Dados

| base | origem | observação |
|---|---|---|
| CheXpert (v1.0-small) | cópia no Kaggle: <https://www.kaggle.com/datasets/ashery/chexpert> | uso sujeito ao acordo de pesquisa de Stanford |
| BRAX (v1.1.0) | PhysioNet, acesso credenciado: <https://physionet.org/content/brax/> | o acordo de uso proíbe redistribuir; nenhum dado por imagem é versionado |

## Caminhos

Os caminhos são definidos por variáveis de ambiente:

| variável | uso | padrão |
|---|---|---|
| `TCC2_DRIVE` | pasta no Google Drive usada pelos notebooks do Colab (bases, treinos e predições) | `/content/drive/MyDrive/tcc2` |
| `TCC2_TRABALHO` | pasta de trabalho dos treinos por linha de comando (`experimentos/`), inclusive a coluna `saida` das filas | `trabalho/` na raiz do repositório |
| `TCC2_CHEXPERT` | pasta local do CheXpert-v1.0-small | `dados/chexpert/` na raiz do repositório |

## Tabelas agregadas

| pasta | conteúdo |
|---|---|
| `analises/` | composição das bases, *fairness*, calibração, subdiagnóstico, hipóteses, ablação, mecanismos, matrizes de confusão (contagens), sondas e Grad-CAM (médias por grupo) |
| `notebooks/avaliacao/`, `notebooks/X_frontal_pw50_esauc_reg/` | Cenário 1: métricas com bootstrap, limiares e matrizes por subgrupo |
| `chexpert_larrazabal/`, `larrazabal_idade/` | Cenário 2 no CheXpert (sexo e idade): AUC por braço e por achado, diferenças e estatística |
| `entre_bases/` | Cenário 3: métricas por base de teste, grupo e achado |
| `auditoria/` | conferência independente dos conjuntos e dos números |

Com essas tabelas, `notebooks/geradores/gerar_figuras_tcc.py` refaz as figuras do texto sem acesso às bases.

## Organização e correspondência com o texto

| etapa do texto | arquivos |
|---|---|
| Composição das bases e auditoria dos conjuntos | `notebooks/analise_composicao.py`, `notebooks/analise_sexo_por_idade.py`, `auditoria/` |
| Cenário 1: treino com a distribuição natural (EfficientNet-B0, B4 e DINOv3 ViT-B/16) | `notebooks/treino_chexpert_arquiteturas.ipynb`, `notebooks/treino_brax_arquiteturas.ipynb`, `notebooks/treino_brax_sementes.ipynb` |
| Avaliação de desempenho e *fairness* (bootstrap, limiar de Youden, TPR/FPR, subdiagnóstico) | `notebooks/avaliacao_equidade.ipynb`, `notebooks/analise_fairness.py`, `notebooks/analise_youden_harmonizado.py`, `notebooks/analise_calibracao.py`, `notebooks/analise_matrizes_confusao.py`, `notebooks/analise_subdiagnostico_equipamento.py` |
| Cenário 2: proporção de sexo (CheXpert e BRAX) e de idade (CheXpert) no treino | `notebooks/cenario2_larrazabal_chexpert.ipynb`, `notebooks/cenario2b_idade_chexpert.ipynb`, `notebooks/cenario2_brax.ipynb`, `notebooks/analise_larrazabal.py`, `notebooks/analise_cenario2_brax.py` |
| Cenário 3: avaliação entre bases | `notebooks/cenario3_entre_bases.ipynb` |
| Cenário 4: treino misto e equalização de histograma | `notebooks/cenario4_treino_misto.ipynb`, `notebooks/analise_treino_misto.py`, `notebooks/brax_equalizado.ipynb` |
| Ablação da receita de treino (degraus E0 a E5) | `experimentos/` (treino por linha de comando e filas), `notebooks/analise_avaliacao_ampliada.py`, `notebooks/analise_escada.py`, `notebooks/analise_bloco_d.py`, `notebooks/analise_consolidacao_escada.py`, `notebooks/resumo_treinos.py` |
| Hipóteses sobre a origem das disparidades e mecanismo de prevalência | `notebooks/analise_hipoteses_vies.py`, `notebooks/analise_mecanismos.py` |
| Sondas lineares e Grad-CAM | `notebooks/sondas_gradcam.ipynb`, `notebooks/rodar_sondas_local.py` |
| Figuras do texto | `notebooks/geradores/gerar_figuras_tcc.py` (saída em `figuras/`) |

Os notebooks `brax_equalizado`, `cenario2_brax`, `cenario3_entre_bases`, `cenario4_treino_misto`, `sondas_gradcam` e
`treino_brax_sementes` são gerados pelos scripts de `notebooks/geradores/`. Para alterá-los, edite o gerador e gere
o notebook de novo. As saídas dos notebooks foram removidas.

## Reprodutibilidade

Cada notebook ou script fixa as sementes (42, 43 e 44 nos treinos; 2026 no bootstrap), salva as partições por
paciente e registra a configuração completa de cada treino. As análises estatísticas usam bootstrap por paciente com
2.000 reamostragens. `experimentos/DIFERENCAS.md` descreve o que muda entre os treinos por linha de comando e os
notebooks.

Dependências: `requirements.txt` (Python 3.10 ou mais recente). Os treinos usaram GPU (Colab T4 e uma GPU local com
ROCm), e as análises rodam em CPU.
