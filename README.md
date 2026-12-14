# Mamografia: quanto o desempenho cai quando a avaliação separa por paciente

**Pergunta.** Quanto o desempenho de um classificador benigno x maligno no CBIS-DDSM cai quando a avaliação
separa corretamente por paciente, em vez de usar a divisão oficial (que tem 31 pacientes em treino e teste)?

> Projeto de estudo. **Não é para uso clínico.** Nenhum resultado daqui serve para diagnóstico.

> **Uso de IA.** O código deste repositório, incluindo o núcleo do modelo (leitura das imagens, rede e laço de
> treino), foi escrito com apoio de IA (Claude, da Anthropic). As decisões de pergunta, método e escopo são do
> autor. Cada escolha do código está explicada em `GUIA-DEFESA.md`.

## O que já mostra a auditoria (CSVs oficiais da TCIA, 14/12/2026)

- 1566 pacientes no total. Treino oficial: 1248; teste oficial: 349; **31 nos dois**.
- 29 mamografias (mesmo paciente, mama e incidência) aparecem no treino e no teste.
- 60 das 704 lesões do teste oficial são de pacientes que também estão no treino.
- O vazamento é **só entre tipos**: separando massas e calcificações, a sobreposição é zero. Um modelo treinado
  só com massas não teria esse problema. Por isso o experimento treina com massas e calcificações juntas.
  Ver `GUIA-DEFESA.md`, seção 2.

Arquivos: `resultados/auditoria.json` e `resultados/divisao_por_paciente.csv` (70/10/20 por paciente,
estratificada por ter lesão maligna, semente 42).

## Estrutura

```
mamografia/auditoria.py   leitura dos CSVs, id do paciente, contagem de sobreposição
mamografia/divisao.py     divisão por paciente estratificada, salva em CSV
mamografia/metricas.py    AUC, sensibilidade, especificidade, limiar, IC por bootstrap (por paciente)
mamografia/nucleo.py      CSV para JPEG, Dataset, ResNet18 e treino com parada antecipada
mamografia/experimento.py condições A (oficial), A' (oficial sem pacientes repetidos) e B (por paciente)
notebooks/                kaggle_mamografia.ipynb
scripts/                  auditar.py, dividir.py e experimento_kaggle.py
tests/                    pytest, com dados sintéticos pequenos (inclui um treino de fumaça em CPU)
GUIA-DEFESA.md            cada escolha explicada, com as perguntas que a banca faria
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

1. Importe `notebooks/kaggle_mamografia.ipynb` num notebook novo do Kaggle.
2. No painel da direita: Accelerator **GPU T4 x1**, Internet **ligada**, Add Input
   **CBIS-DDSM Breast Cancer Image Dataset** (`awsaf49/cbis-ddsm-breast-cancer-image-dataset`, cerca de 6 GB em JPEG,
   com as pastas `csv/` e `jpeg/`).
3. Em Add-ons > Secrets, crie `GITHUB_TOKEN` com um token *fine-grained* do GitHub, só leitura, só deste repositório
   (o repositório é privado). O notebook clona em `/tmp` e apaga o remoto, então o token não vai para a saída.
4. Rode tudo. Primeiro com `RAPIDO = True` (alguns minutos) para ver se roda; depois com `RAPIDO = False`
   (cerca de 1 a 2 horas: 3 sementes, até 15 épocas, treinos A e B).
5. Saída em `/kaggle/working/resultados_kaggle/`: `resultados.csv` (AUC, sensibilidade e especificidade com IC 95%
   por condição e semente), `resumo.json`, `predicoes.csv` e `grafico_auc.png`.

Sem notebook: `python scripts/experimento_kaggle.py --kaggle <pasta do dataset> --saida resultados_kaggle`.
No Colab é igual; baixe o dataset com a API do Kaggle.

## Dados e licença

CBIS-DDSM (Lee et al., 2017, *Scientific Data*), distribuído pela The Cancer Imaging Archive sob CC BY 3.0.
Cite o artigo e a TCIA ao publicar resultados.
