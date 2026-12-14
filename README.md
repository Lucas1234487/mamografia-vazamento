# Mamografia: quanto o desempenho cai quando a avaliação separa por paciente

**Pergunta.** Quanto o desempenho de um classificador benigno x maligno no CBIS-DDSM cai quando a avaliação
separa corretamente por paciente, em vez de usar a divisão oficial (que tem 31 pacientes em treino e teste)?

> Projeto de estudo. **Não é para uso clínico.** Nenhum resultado daqui serve para diagnóstico.

## O que já mostra a auditoria (CSVs oficiais da TCIA, 14/12/2026)

- 1566 pacientes no total. Treino oficial: 1248; teste oficial: 349; **31 nos dois**.
- 29 mamografias (mesmo paciente, mama e incidência) aparecem no treino e no teste.
- 60 das 704 lesões do teste oficial são de pacientes que também estão no treino.
- O vazamento é **só entre tipos**: separando massas e calcificações, a sobreposição é zero. Um modelo treinado
  só com massas não teria esse problema. Ver `EXERCICIOS.md`, exercício 0.

Arquivos: `resultados/auditoria.json` e `resultados/divisao_por_paciente.csv` (70/10/20 por paciente,
estratificada por ter lesão maligna, semente 42).

## Estrutura

```
mamografia/auditoria.py   leitura dos CSVs, id do paciente, contagem de sobreposição
mamografia/divisao.py     divisão por paciente estratificada, salva em CSV
mamografia/metricas.py    AUC, sensibilidade, especificidade, limiar, IC por bootstrap (por paciente)
mamografia/nucleo.py      Dataset, rede e treino: escrito pelo Lucas (EXERCICIOS.md)
scripts/                  auditar.py e dividir.py
tests/                    pytest, com dados sintéticos pequenos
```

## Rodar local (só CSVs, sem imagens)

```
pip install -r requirements.txt
pytest -q
python scripts/auditar.py --pasta dados/csv
python scripts/dividir.py --pasta dados/csv
```

Os 4 CSVs de descrição (`mass_case_description_train_set.csv`, `..._test_set.csv` e os dois `calc_...`) vêm
da página do CBIS-DDSM na TCIA ou da pasta `csv/` do Kaggle. Ficam em `dados/csv/`, fora do git.

## Rodar no Kaggle (com imagens)

1. Novo notebook no Kaggle, aceleração GPU ligada.
2. "Add Input": dataset **CBIS-DDSM Breast Cancer Image Dataset** (`awsaf49/cbis-ddsm-breast-cancer-image-dataset`,
   cerca de 6 GB em JPEG). Ele aparece em `/kaggle/input/cbis-ddsm-breast-cancer-image-dataset/`, com as pastas
   `csv/` (os 4 CSVs, `dicom_info.csv`, `meta.csv`) e `jpeg/`.
3. Numa célula:
   ```
   !git clone <url do repo, quando existir> mamografia   # ou suba a pasta como dataset privado
   %cd mamografia
   !pip install -q -r requirements.txt
   !pytest -q
   !python scripts/auditar.py --pasta /kaggle/input/cbis-ddsm-breast-cancer-image-dataset/csv
   ```
4. Siga `EXERCICIOS.md` a partir do exercício 1. No Colab é igual; baixe o dataset com a API do Kaggle.

## Dados e licença

CBIS-DDSM (Lee et al., 2017, *Scientific Data*), distribuído pela The Cancer Imaging Archive sob CC BY 3.0.
Cite o artigo e a TCIA ao publicar resultados.
