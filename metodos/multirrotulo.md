# Multirrótulo

Pro caso em que uma lei pode ter vários ODS ao mesmo tempo. Todos aqui são, no fundo, jeitos de combinar classificadores binários, então a pergunta da dissertação continua valendo.

Os números de benchmark desta página vêm de três conjuntos: um sintético com 17 rótulos e 6.000 amostras, uma versão mais difícil dele com 3.000, e o yeast (real, 14 rótulos). "Acurácia exata" é acertar o conjunto inteiro de rótulos da amostra.

## Binary relevance

Um classificador binário por rótulo, treinado em todas as amostras: +1 se a amostra tem o ODS j, −1 se não tem. O conjunto previsto é {j : f_j(x) > t_j}. Parece o one-vs-rest, mas aqui é a redução certa, porque os rótulos não são mutuamente exclusivos e ninguém tira argmax. O limiar faz muita diferença: t_j = 0 costuma ser ruim pra rótulo raro. Fan & Lin estudam como escolher limiar por rótulo, e Lin & Lin (2023) explicam por que ajustar o limiar pra maximizar F1 sobreajusta em rótulo pouco frequente e propõem suavizar. Na teoria, binary relevance é ótimo pra perda de Hamming e pra F1 por rótulo, que se decompõem rótulo a rótulo, mas não pra acurácia exata, que depende da dependência entre rótulos (Dembczyński et al. 2012).

São 17 modelos binários em vez de centenas de classes de combinação, e uma combinação rara tipo {ODS 3, ODS 16} sai certa sempre que os dois rótulos saem certos. Cada modelo pode ser um classificador de um qubit, ou 17 qubits de leitura de um circuito só. Rótulo raro pede limiar ajustado dentro do fold e peso de classe.

Benchmark: com limiar 0 e com limiar ajustado (acurácia exata / macro-F1), sintético com logística 28,1/43,2 contra 14,1/48,9; yeast 14,9/37,4 contra 3,5/47,8. O ajuste dá o melhor macro-F1 entre todos os métodos e derruba a acurácia exata. Nas combinações de frequência média (5 a 19 exemplos) ganhou do label powerset: 15,6 contra 5,7 no sintético com logística.

- Tsoumakas & Katakis 2007, *Multi-Label Classification: An Overview*: https://doi.org/10.4018/jdwm.2007070101
- Zhang & Zhou 2014, *A Review on Multi-Label Learning Algorithms*, IEEE TKDE: https://ieeexplore.ieee.org/document/6471714
- Dembczyński, Waegeman, Cheng & Hüllermeier 2012, Machine Learning: https://doi.org/10.1007/s10994-012-5285-8
- Fan & Lin, *A Study on Threshold Selection for Multi-label Classification*: https://www.csie.ntu.edu.tw/~cjlin/papers/threshold.pdf
- Lin & Lin 2023, limiar para rótulos raros, CIKM: https://dl.acm.org/doi/10.1145/3583780.3614996
- Lipton, Elkan & Naryanaswamy 2014, limiar ótimo para F1: https://pmc.ncbi.nlm.nih.gov/articles/PMC4442797

## Classifier chains (CC e ECC)

Binary relevance numa ordem fixa de rótulos, em que o modelo j recebe como entrada extra as predições dos rótulos 1 a j−1. No treino entram os rótulos verdadeiros, no teste as predições da própria cadeia. Como depende da ordem, o ECC faz média de várias cadeias com ordens aleatórias e só depois aplica o limiar. Dembczyński et al. mostram que cadeias probabilísticas miram a moda conjunta, que é o que a acurácia exata premia; a cadeia gulosa só aproxima isso.

Cada elo é um classificador de um qubit com L entradas binárias a mais (no SQQNN elas viram colunas extras no mapa de features). Meu chute é que ODS em legislação são bem correlacionados (o 16 deve aparecer com quase tudo, e 6, 14 e 15 devem andar juntos), então pode ajudar na acurácia exata. Isso dá pra conferir direto no seu banco. A inferência é sequencial e o erro propaga pela cadeia.

Benchmark: ganho pequeno sobre binary relevance só no dataset real (yeast, acurácia exata de 14,9 pra 18,8–19,4); no sintético nada, mas lá os rótulos são quase independentes. ECC ≈ CC.

- Read, Pfahringer, Holmes & Frank 2009, ECML PKDD: https://cs.waikato.ac.nz/ml/publications/2009/chains.pdf
- Read et al. 2011, Machine Learning: http://link.springer.com/content/pdf/10.1007/s10994-011-5256-5.pdf
- Read et al. 2019, *Classifier Chains: A Review and Perspectives*: https://arxiv.org/abs/1912.13405

## Label powerset

Cada combinação de rótulos vista no treino vira uma classe e você resolve um problema multiclasse só. Nunca prevê uma combinação que não apareceu no treino. O número de classes é limitado por min(N, 2^L); com 17 ODS e milhares de leis, dá pra esperar centenas de combinações, com uma cauda longa de 1 a 5 exemplos.

É o enquadramento da sua visão geral. O benchmark foi mais gentil com ele do que eu esperava: LP (ou a versão podada) teve a melhor acurácia exata em todos os conjuntos (sintético com logística 32,7 contra 28,1 do binary relevance; yeast 24,4 contra 14,9), puxada pelas combinações frequentes (com 20 ou mais exemplos: 73,6 contra 57,1). Por outro lado, 0% nas combinações raras ou inéditas, por construção. E o custo cresce rápido: com umas 1.200 combinações, 66 s por fold contra 1,2 s do binary relevance, e OvO sobre isso daria uns 700 mil modelos. O código de 5 qubits para em 32 classes.

O que eu faria: contar as combinações distintas nas ementas antes de decidir. Poucas dezenas, LP com redução quântica funciona. Centenas, binary relevance ou chains como método principal e LP de baseline clássico.

- Tsoumakas & Katakis 2007: https://doi.org/10.4018/jdwm.2007070101
- Tsoumakas, Katakis & Vlahavas, *Mining Multi-label Data*: http://lpis.csd.auth.gr/publications/tsoumakas09-dmkdh.pdf

## Pruned sets

Label powerset só com as combinações que aparecem pelo menos p vezes. Uma amostra com combinação rara é quebrada em subconjuntos frequentes do conjunto de rótulos dela e entra de novo com esses (ou é descartada). O ensemble (EPS) treina vários em subamostras e vota por rótulo com limiar, e aí consegue prever combinação que não estava no treino.

Seria o mínimo a fazer se a dissertação tiver que manter "uma classe por combinação". No benchmark usei uma versão simplificada (combinação com menos de 5 exemplos vai pra combinação frequente mais próxima em Hamming) e não deu ganho nenhum sobre o LP; no conjunto difícil piorou, porque reetiquetou 64% do treino. Cortou o tempo do LP com logística de 66 s pra 8 s por fold.

- Read, Pfahringer & Holmes 2008, *Multi-label Classification Using Ensembles of Pruned Sets*, ICDM: https://researchcommons.waikato.ac.nz/bitstreams/0636a91c-ca47-42a3-9337-2340d468634e/download

## RAkEL

Sorteia m subconjuntos de k rótulos e treina um label powerset em cada um, cada qual com no máximo 2^k classes. A predição de cada rótulo é a fração de modelos que o contêm e votam nele, com limiar 0,5. O usual é k = 3 e m = 2L. Pega dependência local entre rótulos como o LP, e mantém cada problema multiclasse pequeno como o binary relevance.

Com k = 3 cada LP tem até 8 classes, que é exatamente 3 qubits de leitura por estado da base, ou uma árvore pequena de nós de um qubit. No benchmark ficou praticamente igual ao binary relevance (sintético com logística: acurácia exata 29,6 contra 28,1, macro-F1 40,4 contra 43,2).

- Tsoumakas & Vlahavas 2007, ECML: https://link.springer.com/article/10.1007/978-3-540-74958-5_38
- Tsoumakas, Katakis & Vlahavas 2011, IEEE TKDE: http://lpis.csd.auth.gr/publications/tsoumakas-tkde10.pdf

## HOMER

Clusteriza os rótulos, não as amostras. Cada rótulo é representado pelo vetor das amostras em que aparece, e um K-means balanceado agrupa os rótulos em k grupos, recursivamente. Cada grupo vira um meta-rótulo. Em cada nó, um classificador multirrótulo pequeno (normalmente binary relevance) diz quais filhos são relevantes, e a amostra desce por todos os filhos relevantes. Foi feito pra domínios com muitos rótulos, onde treina e prevê mais rápido que o binary relevance plano.

É o método publicado mais parecido com o seu fluxograma: árvore construída pelos dados, com K-means e nós binários, só que formulada direito pra multirrótulo. As decisões de cada nó podem ser classificadores de um qubit. Com só 17 ODS o argumento de eficiência é fraco; o valor aqui é ter uma forma citável e correta da ideia de "árvore + K-means". Não rodei no benchmark.

- Tsoumakas, Katakis & Vlahavas 2008, *Effective and Efficient Multilabel Classification in Domains with Large Number of Labels*: http://lpis.csd.auth.gr/publications/tsoumakas-mmd08.pdf
