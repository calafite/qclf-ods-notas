# One-vs-one e variações

Todos aqui treinam um classificador binário para cada par de classes, só com os exemplos daquelas duas classes. O que muda é como as saídas são juntadas.

## One-vs-one

Pra cada par (i, j), treina um modelo com as amostras da classe i como +1 e as da classe j como −1. O resto dos dados fica de fora daquele modelo. Na predição roda os K(K−1)/2 modelos, cada um vota em i ou em j, e ganha a classe com mais votos. Uma variante soma as saídas contínuas em vez de contar votos, o que também desempata. Cada modelo vê só umas 2N/K amostras, então o custo total de treino costuma ser menor que o do one-vs-rest pra aprendizes que escalam pior que linear em N (Fürnkranz mostrou isso).

Pro SQQNN, é o que mais faz sentido. Cada par vira um problema de mínimos quadrados diferente, num subconjunto diferente, então os modelos não colapsam numa combinação linear do one-vs-rest como acontece com ECOC denso. E separar uma classe de outra é bem mais fácil pra um modelo linear com features polinomiais aditivas do que separar uma classe de todas as outras juntas. O próprio paper do SQQNN avaliou o MNIST par a par (0/1, 0/2, ...), então OvO é a configuração que os autores já validaram.

O custo: 45 modelos pra 10 classes. Treinar é barato porque é forma fechada, mas em hardware seriam 45 circuitos por predição. O ponto fraco conhecido é o classificador "não competente": o modelo (3,5) continua votando quando chega um 8.

Benchmark: digits com grau 1, 98,2% (voto) contra 93,4 do one-vs-rest; iris 98,0 contra 80,7; blobs colineares 100 contra 69,6. Somar tanh também funciona (98,3). Somar o score bruto quebra (32% no digits com grau 2), porque o score extrapolado não é limitado. No segundo benchmark, com PCA16, OvO foi o melhor com os três aprendizes: SQQNN 94,4, logística 95,0, circuito 98,4 (one-vs-rest: 91,9 / 93,8 / 96,3). Com grau alto e sem regularização o OvO piora no digits (95,7 no grau 3); l2 = 1e-3 recupera parte (96,2).

- Fürnkranz 2002, *Round Robin Classification*, JMLR: https://jmlr.org/papers/volume2/fuernkranz02a/fuernkranz02a.pdf
- Hsu & Lin 2002, *A comparison of methods for multiclass SVMs*, IEEE TNN: https://www.csie.ntu.edu.tw/~cjlin/papers/multisvm.pdf
- Galar et al. 2011, visão geral de OvO/OvA, Pattern Recognition: https://doi.org/10.1016/j.patcog.2011.01.017 (PDF aberto: http://sci2s.ugr.es/keel/pdf/algorithm/articulo/2011-pr-galar-ovo-ova.pdf)
- Park & Fürnkranz 2007, *Efficient Pairwise Classification* (QWeighted): https://ke-tud.github.io/~juffi/publications/ecml-07-EfficientPairwise.pdf

## Acoplamento por pares (pairwise coupling)

Mesmos modelos do OvO, só que cada um é calibrado pra dar r_ij ≈ P(classe i | i ou j, x). Depois resolve um sistema pequeno pra recuperar o vetor de probabilidades p(x) inteiro. Hastie & Tibshirani minimizam uma divergência tipo KL entre r_ij e p_i/(p_i+p_j), no estilo Bradley–Terry. Wu, Lin & Weng propõem duas formulações lineares mais estáveis, e uma delas é a que o LIBSVM e o `SVC(probability=True)` do scikit-learn usam.

No qubit a probabilidade vem quase de graça, já que P(|0⟩) = (1 + tanh z)/2 = σ(2z) é uma logística. O problema é a escala: com o truque do arctanh os alvos vão pra ±18,7 e a saída fica confiante demais. Um Platt scaling de um parâmetro, ajustado em dados separados, resolve antes do acoplamento. O ganho em relação ao voto é ter probabilidade de verdade, útil pra calibração, rejeição e pra parte fuzzy. Em acurácia costuma ficar perto do voto com soma.

- Hastie & Tibshirani 1998, *Classification by Pairwise Coupling*: https://proceedings.neurips.cc/paper/1997/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html
- Wu, Lin & Weng 2004, JMLR: https://jmlr.csail.mit.edu/papers/v5/wu04a.html
- Moreira & Mayoraz 1998, *Improved pairwise coupling with correcting classifiers*: https://link.springer.com/content/pdf/10.1007/BFb0026686.pdf

## DDAG

Treina os mesmos modelos do OvO e muda só a predição. Mantém uma lista de classes candidatas; em cada nó avalia o par "primeira contra última" e tira da lista quem perdeu. Depois de K−1 avaliações sobra uma classe. Platt et al. dão um limite de generalização por margem que não depende da dimensão da entrada.

Acurácia parecida com o OvO e K−1 circuitos por predição em vez de K(K−1)/2, o que pesa se cada saída for estimada por shots. O defeito é depender da ordem da lista: eliminou errado cedo, não tem volta. Hsu & Lin recomendam OvO e DAG como os métodos multiclasse mais práticos pra SVM.

Benchmark: digits grau 1, 97,6; grau 3, 93,8; iris 98,0; blobs 100. Um pouco abaixo do voto do OvO.

- Platt, Cristianini & Shawe-Taylor 2000, *Large Margin DAGs for Multiclass Classification*: https://proceedings.neurips.cc/paper_files/paper/1999/hash/4abe17a1c80cbdd2aa241b70840879de-Abstract.html
- Hsu & Lin 2002: https://pubmed.ncbi.nlm.nih.gov/18244442/

## OvO com peso por competência (DynOVO, DRCW-OVO)

Ataca o problema do classificador não competente. No DynOVO, acha os k vizinhos mais próximos da amostra e só deixa votar os pares em que as duas classes aparecem nessa vizinhança. No DRCW-OVO, o voto de cada par é ponderado pela distância relativa da amostra aos vizinhos mais próximos de i e de j. Os dois só trocam a agregação, não precisam retreinar nada.

Pode ajudar porque um modelo polinomial fraco solta qualquer coisa em classe que nunca viu. Mas exige busca kNN no treino na hora de prever, o que tira o método do "só o circuito", e os ganhos reportados são de poucos pontos nos datasets do KEEL. Eu deixaria pra depois de ter o OvO simples rodando.

- Galar et al. 2013, DynOVO, Pattern Recognition: https://sci2s.ugr.es/sites/default/files/ficherosPublicaciones/1643_2013-PR-Galar-DynOVO-46.pdf
- Galar et al. 2015, DRCW-OVO, Pattern Recognition: https://sci2s.ugr.es/sites/default/files/ficherosPublicaciones/1811_2015-PR-Galar-DRCW-OVO.pdf
- Galar et al. 2014, agregação por similaridade para classes difíceis: https://sci2s.ugr.es/sites/default/files/ficherosPublicaciones/1709_2014-INS-Galar-Empowering_difficult_classes.pdf

## Híbrido OvR + OvO (All-and-One)

Roda o one-vs-rest, pega as duas classes com maior score e deixa o modelo do par (i, j) decidir entre elas. A análise de García-Pedrajas & Ortiz-Boyer é que o one-vs-rest erra quase sempre confundindo a classe certa com uma concorrente próxima, e é exatamente o caso que um modelo de par resolve bem. Moreira & Mayoraz propõem uma variante com um segundo modelo por par que diz se a amostra é de i ou de j, pra calar os votos não competentes.

Se o one-vs-rest já existe no código, só falta treinar os pares e o desempate, e na predição são K + 1 avaliações. No digits a tabela do paper do SQQNN mostra 3/5, 4/9 e 7/9 como os pares mais difíceis, que são justamente as confusões típicas entre os dois primeiros colocados. Não rodei esse no benchmark.

- García-Pedrajas & Ortiz-Boyer 2006, IEEE TPAMI: https://doi.org/10.1109/tpami.2006.123
- Moreira & Mayoraz 1998: https://link.springer.com/content/pdf/10.1007/BFb0026686.pdf
