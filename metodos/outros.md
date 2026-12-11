# FDA, Kesler, perdas conjuntas, boosting

## FDA / optimal scoring

Regredir uma matriz indicadora (one-hot ou ±1) e tirar o argmax tem um defeito conhecido com K ≥ 3, o mascaramento (ESL §4.2): uma classe cujo centroide fica entre as outras pode nunca ter o maior valor ajustado, mesmo quando fronteiras lineares separariam tudo. No pior caso, pra resolver precisaria de termos polinomiais e cruzados até grau K−1. Hastie, Tibshirani & Buja mostram que LDA é equivalente a *optimal scoring*: regride as indicadoras em X e depois faz LDA (ou uma decomposição em autovalores) nos valores ajustados Ŷ = XŴ. Trocando a regressão linear por qualquer regressão com expansão de base você tem a Flexible Discriminant Analysis. Ye (2007) deixa precisa a equivalência entre mínimos quadrados multiclasse e LDA pra uma codificação específica das indicadoras.

O multiclasse do SQQNN como está no repositório sqqnn é exatamente regressão de matriz indicadora numa base polinomial aditiva, que é o cenário do mascaramento, pior em grau 1 e com muitas classes. O FDA muda só a decodificação: `LinearDiscriminantAnalysis().fit(X @ W, y)`. Continua forma fechada, determinístico, e os circuitos não mudam, você avalia as mesmas K saídas e só para de tirar o argmax ingênuo delas. Um detalhe: ajusta o LDA nos scores antes do tanh, z = XW, porque a saturação do tanh joga informação fora. Com circuito variacional funciona igual em cima de qualquer vetor de K scores, mas o argumento do mascaramento é específico de regressão de indicadoras, então o ganho pode ser menor.

Benchmark: digits grau 1, 95,3 (one-vs-rest 93,4); grau 3, 96,2; iris 97,3 (contra 80,7); blobs 100, sem mascaramento. Custo de 0,016 s por fold, praticamente o mesmo do one-vs-rest. O OvO foi melhor no digits, mas precisa de 45 modelos e o FDA não precisa de nenhum a mais.

- Hastie, Tibshirani & Buja 1994, *Flexible Discriminant Analysis by Optimal Scoring*, JASA: https://doi.org/10.1080/01621459.1994.10476866
- Hastie, Buja & Tibshirani 1995, *Penalized Discriminant Analysis*, Ann. Stat.: https://projecteuclid.org/journals/annals-of-statistics/volume-23/issue-1/Penalized-Discriminant-Analysis/10.1214/aos/1176324456.full
- Notas do ESL §4.2 (mascaramento): https://esl-notes.readthedocs.io/en/latest/chapter4-2.html
- Ye 2007, *Least Squares Linear Discriminant Analysis*, ICML: https://doi.org/10.1145/1273496.1273633
- Implementação de referência, `mda::fda` em R: https://search.r-project.org/CRAN/refmans/mda/html/fda.html

## Construção de Kesler

Transforma uma máquina linear de K classes num único problema binário. A máquina prevê argmax_c w_cᵀx, e as restrições w_yᵀx > w_c'ᵀx viram Wᵀ(φ(x, y) − φ(x, c')) > 0 num espaço empilhado, em que φ(x, c) coloca x no bloco c. É um problema binário só, com N(K−1) pontos expandidos, que qualquer aprendiz binário linear resolve. Har-Peled, Roth & Zimak generalizam isso como *constraint classification*, cobrindo multiclasse, multirrótulo e ranking.

A graça é usar um modelo binário só, sem etapa de agregação. Na prática, com mínimos quadrados e alvos ±1 você precisa de pares simétricos, o dataset cresce K−1 vezes, e o resultado fica parecido com Crammer–Singer com perda quadrática. Na forma do paper do SQQNN não encaixa, porque as features em blocos por classe quebram o polinômio aditivo da Eq. 4. Num circuito variacional dá, mas a entrada fica K vezes maior. Prioridade baixa.

- Har-Peled, Roth & Zimak 2002, *Constraint Classification*, NeurIPS: https://papers.nips.cc/paper/2002/file/16026d60ff9b54410b3435b403afd226-Paper.pdf
- Notas de aula do Roth sobre multiclasse e Kesler: https://cis.upenn.edu/~danroth/Teaching/CS446-17/LectureNotesNew/multiclass/main.pdf

## Perdas multiclasse conjuntas

Não é redução pra binário. Otimiza as K funções de score juntas sob uma perda de margem multiclasse. Weston–Watkins penaliza toda classe errada que chega perto da margem da certa. Crammer–Singer penaliza só a pior. Lee–Lin–Wahba impõe soma zero nos scores e é consistente no sentido de Fisher. Tewari & Bartlett e Zhang dão as condições para uma perda multiclasse ser consistente, e várias extensões naturais da perda binária, incluindo a hinge de Weston–Watkins e de Crammer–Singer, não são.

Abandona a premissa de aprendiz binário e quebra a forma fechada (precisa de QP ou solver iterativo). Serve como teto: roda `LinearSVC(multi_class='crammer_singer')` ou `LogisticRegression` multinomial nas mesmas features pra saber quanto ainda dá pra ganhar. Do lado variacional, um circuito com K saídas treinado com entropia cruzada é exatamente isso.

Benchmark: regressão logística multinomial nas mesmas features, digits grau 1, 97,2; grau 3, 97,8; iris 96,0.

- Weston & Watkins 1999, ESANN: https://web.archive.org/web/20191017234012/https:/citeseerx.ist.psu.edu/viewdoc/summary?doi=10.1.1.43.8167
- Crammer & Singer 2001, JMLR: https://jmlr.csail.mit.edu/papers/volume2/crammer01a/crammer01a.pdf
- Lee, Lin & Wahba 2004, *Multicategory SVMs*, JASA: https://pages.stat.wisc.edu/~wahba/ftp1/lee.lin.wahba.04.pdf
- Tewari & Bartlett 2007, JMLR: http://www.jmlr.org/papers/v8/tewari07a.html
- Zhang 2004, JMLR: https://jmlr.org/papers/v5/zhang04b.html

## Boosting multiclasse

O AdaBoost.OC (Schapire 1997) sorteia uma divisão das classes a cada rodada, repondera os exemplos, treina o aprendiz binário e vai acumulando um código de saída. O SAMME (Zhu, Zou, Rosset & Hastie) é um AdaBoost multiclasse com um termo log(K−1) a mais na atualização, de modo que o aprendiz fraco só precisa ser melhor que 1/K, não que 50%.

Com o SQQNN cada rodada seria um mínimos quadrados ponderado, ainda forma fechada (a Eq. 6 não tem peso, então teria que reamostrar). Mas é ensemble, e o próprio Tree AdaBoost quântico de 2026 empilha milhares de circuitos rasos, o que é um argumento contra chamar o resultado de modelo de um qubit.

- Schapire 1997, ICML: https://www.schapire.net/papers/Schapire97.pdf
- Zhu, Zou, Rosset & Hastie 2009, SAMME: https://web.stanford.edu/~hastie/Papers/samme.pdf
