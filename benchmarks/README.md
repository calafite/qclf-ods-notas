# Benchmarks

Dois benchmarks, os dois usando o classificador do repositório [sqqnn](https://github.com/calafite/sqqnn) (`DataScaler`, `FeatureMap`, `LlsSolver`) sem modificar nada nele. A classificação do SQQNN é mínimos quadrados em forma fechada: W = pinv(X) · arctanh(y) com y em ±(1 − 10⁻¹⁶), e a predição é tanh(XW). Como arctanh(1 − 10⁻¹⁶) ≈ 18,7, na prática é regressão de mínimos quadrados nos rótulos ±1 multiplicados por 18,7.

As tabelas completas, geradas pelos scripts, estão em inglês em `bench1/resultados.md` e `bench2/resultados.md`. Os números crus estão nos `raw_results.json`.

## Benchmark 1: estratégias multiclasse com o aprendiz do SQQNN

Validação cruzada de 5 folds, acurácia em %, sem regularização. "d1" e "d3" são grau 1 e grau 3 do mapa de features polinomial. O one-vs-rest daqui reproduz exatamente o `ClassificationPipeline` do repositório no fold 0 de todas as configurações.

| Estratégia | digits d1 | digits d3 | iris d1 | blobs colineares d1 | wine d1 |
|---|---|---|---|---|---|
| one-vs-rest (o que o repositório faz) | 93,4 | 95,5 | 80,7 | 69,6 | 98,3 |
| OvO, voto | 98,2 | 95,7 | 98,0 | 100 | 98,9 |
| OvO, soma dos tanh | 98,3 | 96,2 | 98,0 | 100 | 98,9 |
| OvO, soma dos scores brutos | 88,6 | 31,3 | 58,7 | 71,1 | 98,3 |
| DDAG | 97,6 | 93,8 | 98,0 | 100 | 98,9 |
| ECOC Hadamard, decodificação linear | 93,4 | 95,4 | 80,7 | 69,6 | 98,3 |
| ECOC Hadamard, Hamming | 90,0 | 92,9 | 72,7 | 66,7 | 97,2 |
| ECOC aleatório denso, linear | 91,8 | 94,4 | 81,3 | 69,3 | 98,3 |
| FDA (LDA nos valores ajustados) | 95,3 | 96,2 | 97,3 | 100 | 98,3 |
| 10 dicotomias aninhadas aleatórias | 96,1 | 96,7 | 92,0 | 99,6 | 98,9 |
| regressão logística multinomial (teto) | 97,2 | 97,8 | 96,0 | 100 | 98,9 |

O que tirei disso:

- O mascaramento aparece. Nos três blobs em linha, com grau 1, o one-vs-rest acerta 8,7% da classe do meio. No iris com grau 1 é a mesma coisa em dado real (80,7 contra 96 a 98 dos outros). Do grau 2 pra cima some.
- ECOC com decodificação linear dá a mesma predição do one-vs-rest com códigos Hadamard e exaustivo (concordância 1,000). Hamming é igual ou pior.
- OvO é o melhor em grau baixo. Somar score bruto quebra porque o score extrapolado não é limitado; com tanh ou voto funciona. O OvO piora com o grau sem regularização (98,2 → 96,0 → 95,7) e l2 = 1e-3 recupera parte.
- FDA é o conserto mais barato: reaproveita a mesma solução do one-vs-rest e tira o mascaramento.
- No digits com grau 3 e sem l2, max|XW| chega a 1,3e14 porque a pseudoinversa fica mal condicionada. Com l2 = 1e-3 cai pra 357.
- Empates do tanh existem (36 a 39% das saídas no digits são exatamente ±1,0) mas quase não mudam a predição: 1 a 6 amostras empatadas em 1.797. Tirar o argmax do score antes do tanh resolve de graça.

Tempo por fold no digits grau 3: one-vs-rest 0,014 s, FDA 0,016 s, logística 0,08 s, OvO/DDAG 0,18 s, 10 dicotomias aninhadas ~0,8 s.

## Benchmark 2: outros aprendizes, multirrótulo e vazamento

### A. O ECOC continua igual ao one-vs-rest com outros aprendizes?

Três aprendizes binários: o SQQNN (l2 = 1e-3), regressão logística L2, e um circuito de um qubit com re-uploading de verdade, R_y(a₃·x + b₃) R_z(a₂·x + b₂) R_y(a₁·x + b₁)|0⟩, score ⟨Z⟩, treinado com Adam por 200 épocas, gradiente analítico conferido contra diferenças finitas (erro 3,5e-10). Digits com PCA pra 16 dimensões, 5 folds. Cada célula é acurácia, e depois da barra a concordância com o one-vs-rest.

| | OvR | OvO soma | denso 15 bits | Hadamard | exaustivo | mínimo 4 bits | mínimo 4 bits pela confusão | 1 árvore aleatória |
|---|---|---|---|---|---|---|---|---|
| SQQNN | 91,9 | 94,4 \| 0,93 | 85,4 \| 0,90 | 91,9 \| 1,000 | 91,9 \| 1,000 | 66,2 \| 0,68 | 62,9 \| 0,65 | 84,5 |
| logística | 93,8 | 95,0 \| 0,98 | 85,6 \| 0,89 | 91,9 \| 0,96 | 92,4 \| 0,97 | 67,4 \| 0,68 | 61,5 \| 0,63 | 83,7 |
| circuito | 96,3 | 98,4 \| 0,97 | 96,1 \| 0,96 | 96,9 \| 0,97 | 97,4 \| 0,97 | 86,3 \| 0,87 | 86,3 \| 0,86 | 93,9 |

- A igualdade exata ECOC = OvR só vale pra códigos equidistantes com o SQQNN. Código aleatório denso é uma mistura distorcida e perde 6,5 pontos.
- Com logística e com o circuito, os códigos equidistantes ficam perto do OvR (concordância 0,96–0,97), nunca acima do OvO.
- Código mínimo perde feio: 26 pontos com os lineares, 10 com o circuito. Atribuir as palavras pela confusão não ajudou.
- OvO foi o melhor com os três aprendizes, e o circuito foi o melhor aprendiz base.
- Nos datasets de 3 classes (iris, wine, blobs) os códigos Hadamard e exaustivo são as próprias colunas do OvR com sinal trocado, então a concordância 1,000 lá não prova nada. Só o digits é informativo pra essa pergunta.

### B. Multirrótulo contra label powerset

5 folds com KFold embaralhado (o `scikit-multilearn` não estava instalado, então não tem estratificação iterativa). Célula: acurácia exata / macro-F1, em %. "BR ajustado" é binary relevance com limiar por rótulo ajustado pra F1 numa divisão interna.

| conjunto (combinações distintas no treino; % delas com < 5 exemplos; % do teste com combinação inédita) | aprendiz | BR limiar 0 | BR ajustado | CC | ECC | LP | LP podado | RAkEL |
|---|---|---|---|---|---|---|---|---|
| sintético 17 rótulos (1192; 86%; 14,6%) | SQQNN | 27,4/31,9 | 13,8/48,8 | 27,7/31,7 | 27,7/31,6 | 29,1/38,3 | 29,0/38,4 | 27,5/32,7 |
| sintético 17 rótulos | logística | 28,1/43,2 | 14,1/48,9 | 28,8/42,2 | 28,7/42,0 | 32,7/45,0 | 33,0/43,3 | 29,6/40,4 |
| sintético difícil, n = 3000 (1217; 93%; 36%) | SQQNN | 10,0/19,1 | 0,3/39,2 | 9,7/17,4 | 10,0/17,3 | 11,7/21,2 | 9,0/20,4 | 10,2/19,1 |
| sintético difícil | logística | 9,2/25,5 | 0,4/39,1 | 9,5/23,4 | 9,7/23,0 | 13,8/26,6 | 11,7/25,8 | 10,4/23,8 |
| yeast, real (182; 65%; 3,4%) | SQQNN | 14,9/35,6 | 4,1/47,3 | 18,8/35,1 | 18,9/35,9 | 22,9/36,7 | 23,3/37,4 | 16,5/35,9 |
| yeast | logística | 14,9/37,4 | 3,5/47,8 | 18,9/38,0 | 19,4/38,5 | 24,4/42,1 | 24,0/41,8 | 16,8/38,0 |

- LP (ou LP podado) teve a melhor acurácia exata nas 6 combinações de conjunto e aprendiz. No sintético a margem é de 1 a 5 pontos com desvio de ~1 ponto entre folds.
- Em macro-F1 o LP ganha dos métodos com limiar 0, mas perde por 10 pontos ou mais pro BR com limiar ajustado. Só que o ajuste destrói a acurácia exata. O LP não teve limiar ajustado, então essa comparação não é de igual pra igual.
- Nas combinações com menos de 5 exemplos ou inéditas, o LP acerta 0% por construção, e os outros também ficam perto de zero (até ~4% com BR ajustado). Nas de frequência média (5 a 19) BR, CC e RAkEL ganham do LP (15,6, 14,5 e 11,9 contra 5,7 no sintético com logística). Nas frequentes o LP ganha (73,6 contra 57,1).
- LP podado não ajudou; no conjunto difícil piorou porque reetiquetou 64% do treino.
- CC/ECC só ajudaram no yeast (+4 pontos de acurácia exata). RAkEL ficou parecido com o BR.
- Custo: LP com logística em ~1.200 classes levou 66 s por fold, BR 1,2 s. LP com OvO nem rodou (~7 × 10⁵ modelos).
- O gerador sintético sorteia os rótulos quase independentes, então as combinações raras dele são raras por acaso. Rótulos reais costumam ter bem mais estrutura. O yeast, que é real, aponta pra mesma direção na acurácia exata.

### C. Vazamento ao construir a estrutura com todos os dados

Árvore bottom-up guiada pela confusão (fundindo as classes mais confundidas, um modelo SQQNN por nó, predição descendo de forma gulosa), com e sem uma etapa de K-means que quebra em 2 subclasses as classes com revocação baixa. Comparei a versão errada (confusão, árvore, K-means e limiar calculados com todos os dados antes da validação cruzada) com a certa (tudo dentro de cada fold). A diferença está em pontos percentuais; positivo quer dizer que a versão errada pareceu melhor.

| conjunto | repetições | OvR | árvore errada / certa | diferença (ep) | árvore + K-means errada / certa | diferença (ep) |
|---|---|---|---|---|---|---|
| digits, n = 1797 | 20 | 93,40 | 94,64 / 94,67 | −0,03 (0,07) | 92,83 / 92,98 | −0,15 (0,16) |
| digits, subamostra n = 300 | 60 | 89,29 | 79,48 / 79,40 | +0,08 (0,39) | 79,61 / 80,07 | −0,46 (0,43) |
| sintético, 20 combinações mais frequentes, n = 2109 | 30 | 84,56 | 74,95 / 73,69 | +1,26 (0,14) | 74,41 / 74,12 | +0,29 (0,25) |

- No digits não teve vazamento mensurável.
- No sintético a árvore vazou pouco mas de forma consistente (+1,26, a versão errada ganhou em 29 de 30 repetições). Com K-means a diferença não se distingue de zero. O erro padrão é otimista porque as repetições usam o mesmo conjunto de dados.
- O que mais chamou atenção foi outra coisa: a árvore gulosa ficou uns 10 pontos abaixo do OvR simples no digits pequeno e no sintético.
- Não testei com aprendiz de mais capacidade, tipo um circuito variacional com muitos parâmetros.

## Como rodar

Precisa de Python 3 com numpy, scipy e scikit-learn, e do repositório do SQQNN clonado:

```bash
git clone https://github.com/calafite/sqqnn ~/sqqnn
export SQQNN_PATH=~/sqqnn   # se clonou em outro lugar, aponta pra lá

cd benchmarks/bench1 && python3 bench_multiclass.py   # ~1 min
cd ../bench2 && python3 bench2.py                     # ~8 min com 6 processos
```

Os scripts escrevem `results.md` e `raw_results.json` na própria pasta, por cima dos que estão aqui. O `bench2` usa o yeast de `bench2/data/` (versão do Mulan, 14 rótulos), porque a API do OpenML estava devolvendo erro 500 quando rodei. Os scripts fixam o BLAS em uma thread; com várias threads as SVDs pequenas ficavam umas 100 vezes mais lentas. O benchmark 1 foi rodado de novo a partir deste repositório e deu os mesmos números; o 2 eu só conferi que importa e acha os dados.
