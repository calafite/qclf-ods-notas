# Avaliação sem vazamento

Vale pra qualquer coisa em que a estrutura do classificador sai dos dados, e não só os pesos: árvore ou código guiados pela matriz de confusão, subclasses do K-means, limiar de erro, limiar por rótulo, PCA, whitening. No seu fluxograma isso é quase tudo.

A regra é que tudo que é ajustado em dado faz parte do modelo. Então cada escolha de estrutura tem que ser feita dentro do fold de treino, só com os dados dele, e o fold de teste externo fica intocado até a nota final. Escolhas que precisam de validação própria (limiar, o "erro > limiar", qual árvore ou código usar) usam uma divisão interna do fold de treino. Isso é validação cruzada aninhada.

Se a matriz de confusão, a árvore, o código ou o K-means forem calculados com todos os dados antes da validação cruzada, os folds de teste já influenciaram o modelo e a estimativa sai otimista. Varma & Simon mostram que esse viés aparece mesmo quando não existe sinal nenhum nos dados. Cawley & Talbot mostram que o viés de sobreajustar a seleção de modelo pode ser do tamanho das diferenças entre os métodos que você está comparando.

## Passo a passo, para cada fold externo

1. Ajusta scaler, PCA/whitening e K-means só no fold de treino.
2. Treina o modelo de primeira passada (OvR ou binary relevance) numa divisão interna e calcula a matriz de confusão na parte de validação interna.
3. Monta a árvore ou o código a partir dessa matriz.
4. Roda o loop de subclasses do K-means decidindo "erro > limiar" na validação interna. Limiar, profundidade máxima e tamanho mínimo de cluster ficam fixados antes de olhar resultado de fold externo.
5. Ajusta os limiares por rótulo (multirrótulo) na divisão interna. Em rótulo raro eles sobreajustam, então suaviza ou amarra entre rótulos (Lin & Lin 2023).
6. Retreina no fold de treino inteiro com a estrutura escolhida e avalia o fold de teste uma vez só.
7. Reporta média e desvio entre os folds externos, com o detalhamento por classe ou por rótulo.

## Como dividir

ODS raro ou combinação rara pode sumir de algum fold. A estratificação iterativa (Sechidis et al. 2011) resolve isso pra multirrótulo, e o `scikit-multilearn` tem implementada (`IterativeStratification`). Pra multiclasse sobre combinações, estratifica pelo id da combinação depois de podar as raras.

As leis têm data, então vale reportar também uma divisão temporal: treina nas mais antigas, testa nas mais novas. É mais honesto sobre como o classificador seria usado de verdade do que validação cruzada aleatória.

## Métricas

Multiclasse: macro-F1 e acurácia balanceada junto com a acurácia, porque com classe desbalanceada a acurácia sozinha engana. Multirrótulo: perda de Hamming, micro-F1, macro-F1, acurácia exata e F1 por ODS. Cada uma premia uma regra de decisão diferente (Dembczyński et al. 2012), então vale dizer pra qual delas o método foi otimizado.

## Quanto isso pesa na prática

Medi no segundo benchmark com uma árvore guiada pela confusão e com subclasses de K-means. Fazendo errado (estrutura construída com todos os dados), o resultado inflou 0 ponto no digits e 1,3 ponto num conjunto sintético com 20 classes. É pouco, mas foi com aprendiz simples e pouco ajuste. Com modelo de mais capacidade ou mais hiperparâmetros pode crescer, e esse caso eu não testei.

## Referências

- Varma & Simon 2006, *Bias in error estimation when using cross-validation for model selection*, BMC Bioinformatics: https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91
- Cawley & Talbot 2010, *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, JMLR: https://jmlr.org/papers/v11/cawley10a.html
- Sechidis, Tsoumakas & Vlahavas 2011, *On the Stratification of Multi-Label Data*: http://lpis.csd.auth.gr/publications/sechidis-ecmlpkdd-2011.pdf
- Lin & Lin 2023, CIKM: https://dl.acm.org/doi/10.1145/3583780.3614996
- Dembczyński et al. 2012, Machine Learning: https://doi.org/10.1007/s10994-012-5285-8
