# Árvores, cascatas e torneios

Organizam as classes numa árvore binária. Cada nó interno é um classificador binário entre dois grupos de classes, treinado só com amostras desses grupos.

## Dicotomias aninhadas

Uma árvore binária com as K classes nas folhas. Cada nó interno separa o grupo da esquerda do grupo da direita. A probabilidade de uma classe é o produto das probabilidades dos ramos no caminho da raiz até ela, então cada nó precisa dar probabilidade calibrada. Como a estrutura da árvore pesa muito no resultado, os bons resultados da literatura vêm de ensembles. Frank & Kramer usam árvores aleatórias e fazem média. Dong et al. propõem árvores balanceadas por classe ou por quantidade de dados, por velocidade. Leathart et al. escolhem as divisões sorteando um par de classes fáceis de separar e pondo uma de cada lado. Melnikov & Hüllermeier compararam heurísticas e a que funcionou melhor foi a mais boba: sortear K árvores e ficar com a melhor na validação.

Com qubit o encaixe é direto, porque P(|0⟩) = σ(2z) já é a probabilidade do nó depois de calibrada. Uma dicotomia aninhada é literalmente um produto de probabilidades de medição de um qubit. Cada nó do SQQNN é uma solução fechada num subconjunto, e um ensemble de 10 a 20 árvores no digits leva menos de um segundo. Descendo de forma gulosa são ⌈log₂K⌉ circuitos por predição.

Benchmark: no primeiro, ensemble de 10 árvores aleatórias, digits grau 1, 96,1 (one-vs-rest 93,4), iris 92,0, blobs 99,6, uns 0,8 s por fold. No segundo, uma árvore aleatória balanceada sozinha ficou abaixo do one-vs-rest em todos os aprendizes (digits PCA16: SQQNN 84,5, logística 83,7, circuito 93,9) e variou bastante entre folds. Uma árvore só é arriscado; ensemble resolve.

- Frank & Kramer 2004, ICML: https://icml.cc/Conferences/2004/proceedings/abstracts/128.htm
- Dong, Frank & Kramer 2005, PKDD: https://ml.cms.waikato.ac.nz/publications/2005/dong_et_al_cr.pdf
- Leathart, Pfahringer & Frank 2016: https://arxiv.org/abs/1604.01854
- Melnikov & Hüllermeier 2018, Machine Learning: https://doi.org/10.1007/s10994-018-5733-1

## Cascata sequencial (stick-breaking)

Tira uma classe por vez. O modelo 1 separa a classe K do resto; remove a classe K; o modelo 2 separa a K−1 do que sobrou; e assim por diante. É uma dicotomia aninhada degenerada, com formato de lagarta. A probabilidade fica P(c_k | x) = σ_k(x) ∏_{j<k} (1 − σ_j(x)), que é a construção stick-breaking logística de uma multinomial (Linderman, Johnson & Adams 2015).

É o que os autores do SQQNN propõem pra multiclasse. A seção 8 do paper descreve o circuito de 2 qubits para 4 classes: treina o parâmetro da classe alvo e depois exclui os dados dela dos passos seguintes. O artigo do qudit, dos mesmos autores, faz igual com p_j = ∏ sin²θ_k cos²θ_{d−j}, pesos treinados por SVM e escalados por ~100 pra saturar cada passo.

Tem a vantagem de treinar em subconjuntos cada vez menores e mapear direto em circuito de codificação por amplitude. Em compensação depende da ordem das classes, o erro se acumula na cadeia, e os últimos modelos veem pouquíssimo dado. Uma árvore balanceada costuma ir melhor. Eu implementaria mais como baseline, pra ter uma comparação honesta com o que as extensões de vários qubits e de qudit dos autores calculam de fato.

- Linderman, Johnson & Adams 2015, NeurIPS: https://proceedings.neurips.cc/paper/2015/hash/07a4e20a7bbeeb7a736682b26b16ebe8-Abstract.html
- Souza, Guingo, Giraldi & Portugal, *Single-Qudit Quantum Neural Networks for Multiclass Classification*: https://arxiv.org/abs/2503.09269
- Souza et al., paper do SQQNN (seção 8): https://arxiv.org/abs/2412.09486v2

## Hierarquia de classes construída pelos dados

A própria árvore é aprendida. O Binary Hierarchical Classifier (Kumar, Ghosh & Crawford) divide as classes recursivamente em duas metaclasses junto com um extrator de features de Fisher pra cada divisão. As label embedding trees (Bengio, Weston & Grangier) rodam o one-vs-rest primeiro e clusterizam a matriz de confusão (espectral) pra que classes que se confundem desçam pelo mesmo ramo, e o custo de predição fica logarítmico em K. Do lado quântico, o Tree AdaBoost por distância de traço (2026) escolhe cada divisão maximizando a distância de traço entre os estados médios codificados, e o "Divide et impera" (2026) compara árvore de decisão binária com OvO e OvR num modelo binário quântico.

É a sua árvore bottom-up. Cada divisão é um problema binário, e a escolha das divisões pode ser feita com critério clássico barato (razão de Fisher nas features, ou clusterizar a matriz de confusão de um one-vs-rest). O "Divide et impera" achou que a estratégia quase não muda a acurácia média e que a árvore tem o menor custo. O "≈100%" do artigo do Tree AdaBoost é em benchmark pequeno e simulado, então eu não levaria muito a sério.

Benchmark: uma árvore gulosa guiada pela confusão, com nós SQQNN, deu 94,6 no digits completo contra 93,4 do one-vs-rest, mas ficou uns 10 pontos abaixo dele no digits com 300 amostras (79,5 contra 89,3) e num conjunto sintético de 20 classes (75,0 contra 84,6). Construir a árvore com todos os dados antes da validação cruzada inflou o resultado em 0 no digits e +1,3 no sintético.

- Kumar, Ghosh & Crawford 2000, *A Hierarchical Multiclassifier System for Hyperspectral Data Analysis*: http://www.ideal.ece.utexas.edu/pubs/pdf/2000/kughcr00.pdf
- Bengio, Weston & Grangier 2010, *Label Embedding Trees for Large Multi-Class Tasks*, NeurIPS: https://proceedings.neurips.cc/paper_files/paper/2010/hash/06138bc5af6023646ede0e1f7c1eac75-Abstract.html
- *Divide et impera: hybrid multinomial classifiers from quantum binary models*: https://arxiv.org/abs/2604.08094
- Tree AdaBoost por distância de traço: https://arxiv.org/abs/2602.02120

## Filter tree e torneios com correção de erro

Põe as classes como folhas de uma chave de torneio balanceada. Cada nó interno é uma "partida" binária entre os vencedores das duas subárvores. O treino vai de baixo pra cima: um nó só treina com exemplos cuja classe verdadeira está na sua subárvore e que os nós de baixo encaminharam certo, então cada nó aprende com a distribuição que vai ver no teste. Beygelzimer, Langford & Ravikumar provam que a filter tree é consistente (a árvore ingênua não é) e que o arrependimento multiclasse fica no máximo log₂K vezes o binário. Os torneios com correção de erro toleram uma fração constante de erros binários com custo O(log₂K).

É a versão com garantia teórica da "árvore de decisão binária". Predição barata, log₂K circuitos. O ponto fraco com solver de forma fechada em dataset pequeno é que o filtro pode deixar os nós de cima quase sem dado. Valeria tentar se a abordagem de árvore se mostrar boa e você quiser uma garantia pra escrever.

- Beygelzimer, Langford & Ravikumar 2009, *Error-Correcting Tournaments*: https://arxiv.org/abs/0902.3176
- *Multiclass Classification with Filter Trees*: https://hunch.net/~jl/projects/reductions/mc_to_b/invertedTree.pdf
