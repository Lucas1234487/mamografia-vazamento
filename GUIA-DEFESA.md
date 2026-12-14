# Guia de defesa do projeto

Para estudar antes de falar com o professor, com a banca da bolsa ou com alguém de radiologia.
Cada seção tem a escolha feita no código, o porquê e as perguntas que provavelmente vão aparecer, com uma
resposta curta. O código foi escrito com apoio de IA (está declarado no README). O que se espera de você é
entender e defender cada escolha, e saber o que mudaria se ela fosse outra.

Onde está cada coisa:

| parte | arquivo |
|---|---|
| auditoria de vazamento | `mamografia/auditoria.py` |
| divisão por paciente | `mamografia/divisao.py` |
| métricas e intervalo de confiança | `mamografia/metricas.py` |
| imagens, rede e treino | `mamografia/nucleo.py` |
| experimento A, A' e B | `mamografia/experimento.py` |
| roda no Kaggle | `notebooks/kaggle_mamografia.ipynb` ou `scripts/experimento_kaggle.py` |

---

## 1. A pergunta

Quanto o desempenho de um classificador benigno x maligno no CBIS-DDSM cai quando a avaliação separa por
paciente, em vez de usar a divisão oficial?

Por que essa pergunta: muito trabalho com CBIS-DDSM usa a divisão oficial sem conferir se o mesmo paciente aparece
dos dois lados. Se aparece, o modelo pode ser avaliado em gente que ele já viu, e o número fica otimista.
É uma pergunta pequena, que dá para responder em 4 semanas e que vale mesmo se a resposta for "quase nada".

**"Qual a sua contribuição? Isso já não é conhecido?"**
Vazamento por paciente é um problema conhecido em imagem médica. A contribuição aqui é medir, com controle,
o tamanho dele neste dataset específico, e mostrar de onde vem (só entre massa e calcificação).

**"E se a queda for zero?"**
Aí a resposta é que a divisão oficial do CBIS-DDSM é segura para esse uso, com intervalo de confiança.
Resultado negativo bem medido também é resultado.

## 2. O que a auditoria achou

Com os CSVs oficiais da TCIA:

| recorte | pacientes treino | pacientes teste | em comum | mamografias em comum | lesões do teste afetadas |
|---|---|---|---|---|---|
| massa + calcificação | 1248 | 349 | 31 | 29 | 60 de 704 |
| só massa | 691 | 201 | 0 | 0 | 0 de 378 |
| só calcificação | 602 | 151 | 0 | 0 | 0 de 326 |

Os 31 pacientes têm uma massa de um lado e uma calcificação do outro (13 com massa no treino e calcificação no
teste, 18 ao contrário). Em 29 casos é literalmente a mesma mamografia.

**"Como você identificou o paciente?"**
Pela coluna `patient_id` (formato P_00016), que também aparece no nome da pasta da imagem. O CBIS-DDSM tem
1566 pacientes reais, mas o DICOM mostra milhares de "pacientes" porque cada combinação de mama e incidência
virou um id. Por isso não dá para confiar no id do DICOM.

**"Por que treinar com massa e calcificação juntas, se separado não tem vazamento?"**
Porque juntar os dois é comum (mais dados) e é exatamente onde o vazamento aparece. Treinar só com massa
responderia uma pergunta cuja resposta já sabemos: queda zero.

**"60 de 704 é pouco. Faz diferença?"**
Pode fazer pouca. Por isso a condição A' existe (seção 6): ela isola esse efeito.

## 3. Da tabela para a imagem (`mapear_jpeg`)

O dataset do Kaggle (`awsaf49/cbis-ddsm-breast-cancer-image-dataset`) tem as mesmas imagens do original em JPEG,
cerca de 6 GB contra 163 GB em DICOM. Os CSVs apontam para arquivos `.dcm` com caminho
`<pasta>/<StudyUID>/<SeriesUID>/000000.dcm`; no Kaggle a pasta do JPEG é o `SeriesUID`.

Em algumas pastas há dois JPEGs: o recorte da lesão e a máscara (preto e branco). O código usa o
`dicom_info.csv` quando ele tem a descrição da série; se não tiver, separa pela imagem: máscara é quase toda
preto puro ou branco puro.

**"Como você garante que não treinou com a máscara?"**
Tem teste automático para isso, e na primeira versão ele pegou um erro real: contar valores únicos de pixel não
funciona, porque a compressão JPEG cria tons intermediários na borda da máscara. A regra atual olha a fração de
pixels perto de 0 ou 255. Antes de confiar no resultado, abra algumas imagens sorteadas no notebook.

**"Por que o recorte e não a mamografia inteira?"**
O recorte já mostra a lesão; a pergunta é sobre avaliação, não sobre achar a lesão. Com recorte o treino é mais
rápido e cabe no Kaggle. A mamografia inteira é um trabalho maior, que fica como extensão.

## 4. Imagem para tensor (`RecorteMamografia`, `transformacoes`)

- Tons de cinza viram 3 canais iguais, porque a rede foi pré-treinada em fotos coloridas (ImageNet).
- Tudo vai para 224 x 224 e é normalizado com média e desvio do ImageNet, que é o que a rede espera.
- Só no treino: espelhar na horizontal e na vertical e girar até 15 graus. Na validação e no teste, nada disso.

**"Por que aumento de dados?"**
São cerca de 2500 lesões de treino. Sem aumento a rede decora rápido. Espelhar e girar não muda se uma lesão é
benigna ou maligna.

**"Por que não aumentar na validação também?"**
Porque a mesma imagem daria resultados diferentes a cada vez e a métrica ficaria instável.

**"Redimensionar para quadrado não distorce?"**
Distorce um pouco, porque os recortes têm tamanhos variados. É uma simplificação conhecida. Manter a proporção
com borda seria uma melhoria possível.

## 5. A rede e o treino (`criar_modelo`, `treinar`)

- ResNet18 pré-treinada no ImageNet, última camada trocada por 1 saída (logit de "maligno").
- Perda `BCEWithLogitsLoss`, otimizador AdamW, taxa de aprendizado 1e-4, lote 32.
- Até 15 épocas, para se a AUC de validação não melhorar em 5, e fica com os pesos da melhor época.
- Sementes fixas (Python, NumPy, PyTorch e o embaralhamento do DataLoader).

**"Por que ResNet18 e não algo mais moderno?"**
O projeto mede a avaliação, não a arquitetura. Um modelo de referência simples e conhecido deixa a comparação
mais limpa. Se a queda existe, ela deve aparecer com qualquer rede.

**"Por que uma saída e não duas com softmax?"**
É um problema binário. Uma saída com sigmoide é equivalente e mais simples. A sigmoide fica dentro da perda
porque assim a conta é numericamente mais estável.

**"Como você sabe que o laço de treino está certo?"**
Há um teste que obriga a rede a decorar 20 imagens sintéticas (a perda tem que cair pela metade). Se nem isso
acontece, tem erro no código. Há também testes de formato, de probabilidade entre 0 e 1 e da parada antecipada.

**"Por que escolher o modelo pela validação e não pelo teste?"**
Usar o teste para escolher qualquer coisa (época, limiar, hiperparâmetro) é outro tipo de vazamento. O teste é
olhado uma vez, no final.

**"Por que não ajustou hiperparâmetros?"**
De propósito: a mesma receita fixa nas três condições. Se ajustasse em cada uma, a diferença entre elas
misturaria vazamento com ajuste.

## 6. O experimento: A, A' e B

| condição | treino | validação | teste |
|---|---|---|---|
| A. oficial | treino oficial menos 10% dos pacientes | esses 10% | teste oficial inteiro |
| A'. oficial limpo | o mesmo modelo de A | igual | teste oficial sem os 31 pacientes |
| B. por paciente | 70% dos pacientes | 10% | 20% (`resultados/divisao_por_paciente.csv`, semente 42) |

Cada condição roda com 3 sementes de treino.

**"Por que três condições e não duas?"**
A contra B mistura duas coisas: o vazamento e o fato de serem conjuntos de teste diferentes. A' usa o mesmo
modelo de A e só tira os pacientes repetidos do teste. Então A menos A' mede o efeito do vazamento sem mexer no
treino. A contra B responde a pergunta prática: "que número eu reportaria se dividisse do jeito certo?".

**"Por que a validação de A também é separada por paciente?"**
Para não criar um vazamento novo dentro do treino oficial.

**"Por que estratificar a divisão B?"**
Para que treino, validação e teste tenham proporção parecida de pacientes com lesão maligna. A estratificação é
no nível do paciente (tem ou não alguma lesão maligna), porque é o paciente que vai inteiro para um lado.

**"Por que três sementes?"**
Para separar o efeito real do acaso do treino. Se a diferença entre A e B for menor que a variação entre
sementes, a conclusão honesta é "não dá para distinguir".

## 7. Métricas (`metricas.py`)

- AUC: a chance de o modelo dar nota maior a uma lesão maligna sorteada do que a uma benigna sorteada. Não
  depende de limiar.
- Sensibilidade: entre as malignas, quantas o modelo pegou. Especificidade: entre as benignas, quantas ele
  liberou corretamente.
- Limiar: o maior limiar que ainda dá sensibilidade de 90% na validação, depois aplicado sem mudança no teste.
- Intervalo de confiança de 95% por bootstrap, sorteando pacientes inteiros (2000 reamostras).

**"Por que sensibilidade de 90%?"**
Em rastreamento, deixar passar câncer custa mais do que um falso alarme. 90% é um ponto de operação comum
para comparação. O número em si é uma escolha, e está no `Config`.

**"Por que bootstrap por paciente?"**
Um paciente pode ter várias lesões, e elas não são independentes. Sortear lesões soltas finge que há mais
informação do que há e deixa o intervalo estreito demais. Há um teste que mostra isso: com dados repetidos,
o intervalo por paciente fica bem mais largo que o por lesão.

**"A sensibilidade no teste não deu 90%. Por quê?"**
Porque o limiar foi escolhido na validação. No teste ela varia. Isso é esperado, e é o jeito honesto.

## 8. Limitações (diga antes que perguntem)

- Recortes, não mamografias inteiras. Não é um sistema de rastreamento.
- Filme digitalizado dos anos 90 (DDSM), não mamografia digital atual.
- Rótulo por lesão vem da patologia; "benigno sem retorno" foi tratado como benigno.
- Uma arquitetura, uma receita, 3 sementes. Não há busca de hiperparâmetros.
- Conjuntos de teste de A e B são diferentes; por isso existe o A'.
- Não é para uso clínico.

## 9. Como rodar

Ver `README.md`. Resumo: notebook no Kaggle com GPU T4, internet ligada, dataset
`awsaf49/cbis-ddsm-breast-cancer-image-dataset` e o segredo `GITHUB_TOKEN` (só leitura). A saída vai para
`/kaggle/working/resultados_kaggle/`: `resultados.csv`, `resumo.json`, `predicoes.csv` e `grafico_auc.png`.

## 10. Perguntas para treinar em voz alta

1. Explique o vazamento em uma frase, sem jargão.
2. Por que A' é o controle mais limpo?
3. O que muda se o modelo for treinado só com massas?
4. O que um intervalo de confiança de [0,70; 0,78] quer dizer?
5. Se a AUC de B for maior que a de A, o que você conclui?
6. O que você faria com mais 4 semanas?
