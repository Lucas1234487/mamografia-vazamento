# Exercícios do núcleo do modelo (quem escreve é você, Lucas)

A infraestrutura já está pronta e testada: auditoria de vazamento, divisão por paciente e métricas com
intervalo de confiança. O que falta é o coração do projeto: carregar as imagens, montar a rede e treinar.
Isso fica com você, porque é o que você vai ter que explicar para o professor e para o júri da bolsa.

Regras do jogo:
- Escreva em `mamografia/nucleo.py`. As assinaturas já estão lá, vazias.
- Cada exercício tem um critério de pronto. Vários viram teste automático em `tests/test_nucleo.py`:
  enquanto a função não existe o teste fica "pulado"; quando você implementa, ele passa a valer.
- Rode `pytest -q -rs` depois de cada exercício.
- Travou mais de 40 minutos num ponto? Anote a dúvida e peça uma explicação do conceito, não o código.

---

## Exercício 0. Entender o vazamento (sem código, 20 min)

Rode:

```
python scripts/auditar.py --pasta dados/csv
python scripts/dividir.py --pasta dados/csv
```

Resultado com os CSVs oficiais (rodado em 14/12/2026):

| recorte | pacientes treino | pacientes teste | em comum | imagens em comum | lesões do teste afetadas |
|---|---|---|---|---|---|
| mass + calc | 1248 | 349 | 31 | 29 | 60 de 704 |
| só mass | 691 | 201 | 0 | 0 | 0 de 378 |
| só calc | 602 | 151 | 0 | 0 | 0 de 326 |

Por quê: o vazamento só existe quando você junta massas e calcificações. Dentro de cada tipo a divisão
oficial já separa por paciente. Os 31 pacientes têm, por exemplo, uma massa no treino e uma calcificação
no teste, às vezes na mesma mamografia (29 casos).

Pronto quando: você conseguir explicar em 3 frases, com suas palavras, por que isso muda a pergunta do
projeto. Dica: se o modelo for treinado só com massas, quanto você espera que o desempenho caia?

Decisão sua antes de seguir: (a) treinar com mass + calc juntos, onde o vazamento existe mas é pequeno
(60 de 704 lesões do teste), ou (b) reformular a pergunta (por exemplo: "a divisão oficial do CBIS-DDSM
tem vazamento relevante? quanto o número muda?"). As duas são honestas. A (a) é o caminho padrão deste roteiro.

## Exercício 1. Baixar os dados no Kaggle (30 min)

Veja o README. No notebook do Kaggle os arquivos ficam em
`/kaggle/input/cbis-ddsm-breast-cancer-image-dataset/` com as pastas `csv/` e `jpeg/`.

Por quê: o CBIS-DDSM original tem 163 GB em DICOM. A versão do Kaggle tem as mesmas imagens em JPEG (cerca de 6 GB).

Pronto quando: `python scripts/auditar.py --pasta /kaggle/input/cbis-ddsm-breast-cancer-image-dataset/csv`
mostrar os mesmos números da tabela acima. Se não bater, pare e investigue antes de continuar.

## Exercício 2. `mapear_jpeg` (1 a 2 h)

Os CSVs apontam para arquivos `.dcm` do original. As imagens do Kaggle estão em `jpeg/<pasta>/<arquivo>.jpg`.
Você precisa ligar uma coisa à outra.

Dicas:
- Quebre o caminho do CSV por `/` e olhe cada pedaço. Um deles é um identificador (UID) longo.
- Abra `csv/dicom_info.csv`. Procure colunas com UID, com o caminho da imagem e com a descrição da série
  (imagem inteira, recorte ou máscara).
- Em algumas pastas há mais de um JPEG (recorte e máscara juntos). Use a descrição da série para escolher.
- Comece pelo recorte da lesão (`cropped image file path`). Recorte é menor e o modelo aprende mais rápido
  que com a mamografia inteira.

Por quê: um erro aqui (máscara no lugar do recorte, imagem de outro paciente) estraga tudo sem dar erro nenhum.

Pronto quando:
- toda linha tem `caminho_jpeg` e o arquivo existe (`os.path.exists`);
- você abriu 10 imagens sorteadas e viu que são recortes de lesão, não máscaras pretas e brancas;
- você conta quantas linhas não acharam imagem e o número é zero, ou tem explicação.

## Exercício 3. `RecorteMamografia` (1 h)

Um `torch.utils.data.Dataset` que recebe o DataFrame (já com `caminho_jpeg`, `rotulo`, `paciente`) e uma
transformação. `__getitem__(i)` devolve `(imagem, rotulo, paciente)`.

Dicas:
- `PIL.Image.open(caminho).convert(...)`: as mamografias são em tons de cinza, mas a rede pré-treinada
  espera 3 canais. Pense em como resolver isso.
- O rótulo pode sair como `torch.tensor(..., dtype=torch.float32)`, porque a perda que você vai usar é binária.
- Devolver o paciente parece inútil agora, mas é ele que permite o intervalo de confiança por paciente no final.

Por quê: o Dataset é a ponte entre arquivo e tensor. Se ele estiver certo, o resto do código nem sabe
que existe um CSV.

Pronto quando: `test_dataset_entrega_tensor_rotulo_e_paciente` passa.

## Exercício 4. `transformacoes` (30 min)

Com `torchvision.transforms`: redimensionar para 224 x 224, virar tensor e normalizar. Só no treino, um pouco
de aumento de dados (espelhar na horizontal, girar poucos graus).

Por quê: o aumento de dados ajuda o modelo a não decorar as imagens. Na validação e no teste ele precisa
ficar desligado, senão a mesma imagem dá resultados diferentes a cada vez e a métrica fica instável.

Pronto quando: `test_aumento_de_dados_so_no_treino` passa.

## Exercício 5. `criar_modelo` (30 min)

Uma ResNet18 do `torchvision` pré-treinada no ImageNet, trocando a última camada para ter 1 saída (logit).

Dicas: procure o nome do atributo da última camada da ResNet e quantas entradas ela tem. Não ponha sigmoid
no modelo; a perda `BCEWithLogitsLoss` já faz isso de um jeito numericamente mais estável.

Por quê: começar de uma rede pré-treinada é o modelo de referência que qualquer avaliador espera. O projeto
não é sobre inventar arquitetura, é sobre medir direito.

Pronto quando: `test_modelo_devolve_um_logit_por_imagem` passa.

## Exercício 6. `treinar_uma_epoca` e `avaliar` (1 a 2 h)

`treinar_uma_epoca`: para cada lote, zera gradiente, calcula a saída, a perda, faz `backward` e `step`.
Devolve a perda média.

`avaliar`: modo de avaliação, sem gradiente, aplica sigmoid na saída e junta tudo em arrays numpy
`(y, p, pacientes)`.

Dicas:
- Lembre de `modelo.train()` e `modelo.eval()`. Esquecer o `eval()` muda o resultado por causa do BatchNorm.
- A saída tem forma `(N, 1)` e o rótulo `(N,)`. Ajuste uma das duas antes da perda.

Pronto quando: `test_avaliar_devolve_probabilidades` passa e, num subconjunto de 64 imagens, a perda de treino
cai quase até zero em umas 20 épocas. Isso é de propósito: se o modelo não consegue decorar 64 imagens,
tem erro no código.

## Exercício 7. `treinar` (1 h)

Laço de épocas: treina, avalia na validação, calcula a AUC com `mamografia.metricas.auc`, guarda o melhor
modelo em disco e para se a AUC de validação não melhorar por 5 épocas.

Por quê: escolher o modelo pela validação, nunca pelo teste. Olhar o teste para decidir qualquer coisa é
outro tipo de vazamento.

Pronto quando: o histórico (perda de treino e AUC de validação por época) vira um gráfico que faz sentido.

## Exercício 8. O experimento (semana 2 e 3)

Mesma receita (mesmos hiperparâmetros) em três condições:

| condição | treino | validação | teste |
|---|---|---|---|
| A. oficial | treino oficial menos 10% dos pacientes | esses 10% | teste oficial inteiro |
| A'. oficial limpo | igual à A | igual à A | teste oficial sem os 31 pacientes (`filtrar_teste_sem_vazamento`) |
| B. por paciente | `particao == "treino"` | `particao == "val"` | `particao == "teste"` |

Dicas:
- Para separar a validação dentro do treino oficial, use `dividir_por_paciente` só nas linhas de treino oficial.
- A divisão B está em `resultados/divisao_por_paciente.csv` (semente 42). Use sempre a mesma.
- Rode cada condição com 3 sementes de treino diferentes. Se a diferença entre A e B for menor que a variação
  entre sementes, essa é a resposta, e ela é honesta.
- Escolha o limiar com `limiar_para_sensibilidade` na validação e só depois aplique no teste.
- No teste, use `metricas.resumo(y, p, limiar, grupos=pacientes)`. O `grupos` faz o bootstrap sortear
  pacientes inteiros.

Pronto quando: uma tabela com AUC, sensibilidade e especificidade (com IC 95%) para A, A' e B, e um parágrafo
seu dizendo o que ela mostra e o que ela não mostra.
