# Códigos de saída (ECOC)

A ideia comum é dar a cada classe uma palavra-código e treinar um classificador binário por coluna do código. Cada coluna divide as classes em dois grupos. Na predição, compara o vetor de saídas com as palavras e fica com a mais próxima.

## ECOC denso

Monta uma matriz K × L com entradas ±1, com as linhas (palavras) bem afastadas em distância de Hamming. A coluna ℓ define um problema binário: classes com +1 contra classes com −1, usando todas as amostras. Na predição, a palavra mais próxima vence. Com distância mínima d entre linhas, corrige até ⌊(d−1)/2⌋ erros dos classificadores binários.

Com o classificador do SQQNN isso não traz nada. O aprendiz é mínimos quadrados numa matriz de features fixa, então os pesos da coluna ℓ são W_ℓ = X⁺ Y M_ℓ e as predições ficam F_ECOC = F_OvR · M, uma mistura linear das saídas do one-vs-rest. Rifkin & Klautau mostram isso pro RLSC e dizem que nem precisa treinar os classificadores do código, basta combinar os do one-vs-all. Decodificando por perda quadrática, a escolha vira argmax de (F_OvR M Mᵀ); quando M Mᵀ é múltiplo da identidade mais uma constante, que é o caso de códigos equidistantes como Hadamard ou o exaustivo, dá exatamente o one-vs-rest. Código aleatório é uma mistura distorcida e fica pior.

Benchmark: Hadamard e exaustivo deram predição idêntica ao one-vs-rest com o SQQNN (concordância 1,000). Código aleatório de 15 bits no digits com PCA16: 85,4 contra 91,9. Com logística e com o circuito de um qubit o código equidistante deixa de ser idêntico mas fica perto (concordância 0,96–0,97, até uns 2 pontos de diferença), e nunca passou do OvO. Decodificar por Hamming ficou 3 a 6 pontos pior que por perda.

- Dietterich & Bakiri 1995, JAIR: https://arxiv.org/abs/cs/9501101
- Rifkin & Klautau 2004, *In Defense of One-Vs-All Classification*, JMLR: https://jmlr.org/papers/v5/rifkin04a.html

## ECOC ternário e decodificação por perda

Allwein, Schapire & Singer deixam a matriz ter 0, além de ±1. O zero quer dizer que aquela classe fica de fora do treino daquela coluna. Com isso o one-vs-rest vira o código identidade, o OvO vira o código ternário dos pares e o ECOC é um código denso, tudo no mesmo arcabouço. Na predição, em vez de comparar sinais por Hamming, escolhe a classe que minimiza a soma da perda do próprio aprendiz sobre as margens, Σ L(M_rℓ · f_ℓ(x)). Escalera, Pujol & Radeva mostram que o zero precisa de tratamento explícito na decodificação.

Aqui pode haver ganho sobre o one-vs-rest porque os zeros mudam os subconjuntos de treino, e aí deixa de ser combinação linear. A perda certa pro SQQNN é a quadrática, L(m) = (1 − m)². Eu usaria isso mais como estrutura de código: uma interface só (matriz de código → treina colunas → decodifica por perda) que cobre OvR, OvO e códigos. Como método em si, código ternário aleatório dificilmente bate o OvO por muito.

- Allwein, Schapire & Singer 2000, JMLR: https://www.jmlr.org/papers/v1/allwein00a.html
- Escalera, Pujol & Radeva 2010, decodificação em ECOC ternário, IEEE TPAMI: https://www.maia.ub.es/~sergio/files/PAMI09_decoding.pdf
- Escalera et al. 2010, biblioteca de ECOC, JMLR MLOSS: https://www.jmlr.org/papers/v11/escalera10a.html

## ECOC dependente do problema (DECOC, subclass ECOC, ECOC-ONE)

Aqui o código sai dos dados. O DECOC (Pujol et al. 2006) divide as classes recursivamente em dois grupos que maximizam um critério de discriminabilidade e usa cada divisão como coluna, o que dá uma matriz compacta de K−1 colunas. O subclass ECOC (Escalera et al. 2008) pega uma classe que o aprendiz não consegue separar, clusteriza em subclasses e trata cada subclasse como classe nova no código; foi feito pensando em aprendiz linear. O ECOC-ONE parte de um código inicial e vai adicionando coluna para o par de classes mais confundido na validação.

O subclass ECOC é o nome na literatura pra rodar K-means nas classes difíceis e tratar os clusters como classes. Pro SQQNN ele é o mais interessante dos três, porque o polinômio aditivo sem termos cruzados vai mal em classe multimodal e quebrar a classe em subclasses é a correção clássica. Os outros dois constroem árvores a partir dos dados e se sobrepõem bastante com o que está em [arvores.md](arvores.md).

- Pujol, Radeva & Vitrià 2006, *Discriminant ECOC*, IEEE TPAMI: https://pubmed.ncbi.nlm.nih.gov/16724594
- Escalera, Tax, Pujol, Radeva & Duin 2008, subclass ECOC, IEEE TPAMI: https://pubmed.ncbi.nlm.nih.gov/18421109
- Escalera, Pujol & Radeva, ECOC-ONE, ICPR 2006: https://store.computer.org/csdl/proceedings-article/icpr/2006/252130578/12OmNqG0SZ8

## ECOC mínimo

O código mais curto possível: ⌈log₂K⌉ colunas, cada classe com uma sequência de bits diferente. Não corrige erro nenhum, mas usa o mínimo de modelos. Bautista et al. procuram (com algoritmo genético) quais atribuições de bits são mais fáceis pro aprendiz.

É o caso de um circuito de n qubits lido pelos 2^n estados da base. Com o SQQNN herda o problema do ECOC denso e ainda com menos colunas, ou seja, uma mistura de posto baixo do one-vs-rest. Faria sentido só se cada avaliação de circuito fosse muito cara, e mesmo assim uma árvore balanceada também dá log₂K avaliações e treina em subconjuntos.

Benchmark (digits PCA16, 4 bits): SQQNN 66,2, logística 67,4, circuito 86,3, contra one-vs-rest 91,9 / 93,8 / 96,3. Perdeu 26 pontos com os lineares e 10 com o circuito. Atribuir as palavras pela matriz de confusão (classes mais confundidas com palavras mais distantes) não ajudou: 62,9 / 61,5 / 86,3. Cada bit continua sendo um problema difícil, um grupo grande de classes contra outro, pra um modelo linear ou de um qubit, e reordenar as palavras não muda isso.

- Bautista, Escalera et al. 2012, *Minimal design of error-correcting output codes*, Pattern Recognition Letters: https://doi.org/10.1016/j.patrec.2011.09.023

## ECOC N-ário

Generaliza o código de {±1} pra N símbolos: cada coluna agrupa as K classes em N metaclasses e o aprendiz de cada coluna é um classificador de N classes. Zhou et al. acham o melhor N entre 3 e 10.

Como cada coluna já é multiclasse, com o SQQNN binário você volta pro problema original um nível abaixo. Com circuito de vários qubits dá pra ter coluna N-ária. Coloquei só pra completar.

- Zhou, Tsang, Ho & Müller 2019, *N-ary decomposition for multi-class classification*, Machine Learning: https://doi.org/10.1007/s10994-019-05786-2
- Versão preprint: https://arxiv.org/abs/1603.05850v1

## Codificação simplex

Cada classe vira um vértice de um simplex regular centrado na origem em ℝ^(K−1), com ⟨a_c, a_c'⟩ = −1/(K−1). Ajusta f: ℝ^p → ℝ^(K−1) por mínimos quadrados (regularizado) e decodifica com argmax de ⟨f(x), a_c⟩. Mroueh et al. mostram que é a generalização certa do relaxamento binário ±1 pra várias classes: é consistente e o custo de ajuste não depende de K.

Com o SQQNN atual é de novo uma transformação linear da regressão de indicadoras. Tira uma dimensão redundante, mas sozinho não resolve o mascaramento (pra isso o FDA, em [outros.md](outros.md), é melhor). A Eq. 6 do paper aceita alvo real em [−1, 1], então cada coordenada do simplex pode ser uma saída SQQNN. O motivo de estar aqui é outro: o simplex regular de 4 classes em ℝ³ é um tetraedro, que é exatamente o conjunto de estados-rótulo "maximamente ortogonais" na esfera de Bloch que o Pérez-Salinas usa pra 4 classes com um qubit. É a descrição clássica de [estados-rótulo na esfera de Bloch](quanticos.md#estados-rótulo-na-esfera-de-bloch).

- Mroueh, Poggio, Rosasco & Slotine 2012, *Multiclass Learning with Simplex Coding*, NeurIPS: https://arxiv.org/abs/1209.1360

## Códigos aprendidos (Crammer–Singer)

Trata a matriz de código como parâmetro. Crammer & Singer provam que achar o código discreto ótimo é NP-completo e relaxam pra um código contínuo, que se resolve como um SVM multiclasse. Na prática vira um método multiclasse conjunto (ver [perdas multiclasse conjuntas](outros.md#perdas-multiclasse-conjuntas)). Interesse mais teórico, não reaproveita o aprendiz binário.

- Crammer & Singer 2002, Machine Learning: https://doi.org/10.1023/a:1013637720281 (PDF: http://webee.technion.ac.il/people/koby/publications/ecoc-mlj02.pdf)

## ECOC quântico

Windridge, Mengoni & Nagarajan descrevem ECOC com SVMs quânticos (estilo HHL) como classificadores de base e argumentam que a correção de erro e os classificadores dão ganho cada um. Não se aplica: pressupõe QSVM em hardware tolerante a falhas, e com aprendiz de mínimos quadrados o ECOC denso cai no one-vs-rest de qualquer jeito.

- Windridge, Mengoni & Nagarajan 2018, *Quantum error-correcting output codes*, IJQI: https://doi.org/10.1142/S0219749918400038
