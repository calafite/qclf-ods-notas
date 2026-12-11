# Comentários sobre o fluxograma

O fluxograma faz sentido e quase tudo nele já tem nome na literatura, o que é bom, porque dá pra citar em vez de defender do zero. Abaixo vai o mapeamento e depois os pontos que eu mudaria. Os números vêm dos dois benchmarks em [benchmarks/](benchmarks/README.md).

| No fluxograma | Nome na literatura | Onde está aqui |
|---|---|---|
| Árvore bottom-up, um qubit por nó, treino em paralelo | hierarquia de classes construída pelos dados / dicotomias aninhadas | [arvores.md](metodos/arvores.md) |
| "Atribuir sequência às classes (ECOC guiado pela confusão)" | ECOC dependente do problema (DECOC, ECOC-ONE) | [codigos.md](metodos/codigos.md) |
| Código de 5 qubits, 32 palavras | ECOC mínimo / leitura por estado da base | [codigos.md](metodos/codigos.md), [quanticos.md](metodos/quanticos.md) |
| K-means nas classes difíceis | subclass ECOC (Escalera et al. 2008) | [codigos.md](metodos/codigos.md) |
| "Sequências livres" | opção de rejeição / detecção de erro | [codigos.md](metodos/codigos.md) |
| Estratégia fuzzy | roteamento suave na árvore, pertinência por rótulo | [arvores.md](metodos/arvores.md), [multirrotulo.md](metodos/multirrotulo.md) |
| Árvore + K-means na versão multirrótulo | HOMER | [multirrotulo.md](metodos/multirrotulo.md) |

## Conta as combinações de ODS antes de qualquer coisa

"Cada lei cai numa classe só, que pode ser um ODS ou uma combinação deles" é o que a literatura chama de *label powerset* (LP). Eu achava que isso ia ser o grande problema do projeto e o benchmark me corrigiu em parte. LP (ou a versão podada dele) teve a melhor acurácia exata (acertar o conjunto inteiro de rótulos) em todos os datasets que testei, só que esse ganho vem das combinações frequentes. Combinação que aparece menos de 5 vezes no treino, ou que nunca apareceu, LP acerta 0%, por construção. E binary relevance com limiar ajustado por rótulo ganhou longe em macro-F1.

O que pega mesmo é escala. Com umas 1.200 combinações, LP com regressão logística levou 66 s por fold, contra 1,2 s do binary relevance. OvO sobre 1.200 classes dá uns 700 mil modelos, inviável. O código de 5 qubits comporta 32 classes. E a árvore fica com folha sem dado. Boa parte da dor de "classe difícil de treinar, então K-means" vem daí.

Então o primeiro passo é contar quantas combinações distintas existem nas ementas, e quantas têm menos de 5 e menos de 20 leis. Se forem algumas dezenas, LP com OvO ou com um ensemble de árvores funciona bem. Se forem centenas, eu iria de multirrótulo como método principal: 17 classificadores binários, um por ODS, com limiar por rótulo, e classifier chains como variante (ajudou no único dataset real que testei). LP fica de baseline em qualquer caso. A pergunta da dissertação, como combinar classificadores binários num ambiente quântico, continua de pé nos dois cenários.

## O loop do K-means volta pro passo errado

Quando o K-means quebra uma classe em subclasses, aparecem classes novas. Na árvore isso obriga a reconstruir a árvore, então a seta tem que voltar pra "Árvore bottom-up" e não pra "Treinar cada nó". No ramo do ECOC as subclasses precisam de palavras-código novas, então volta pra "Atribuir sequência" e não pra "Treinar o circuito". Na hora de prever, junta as subclasses de volta na classe original.

## Quando parar de dividir

O "Não" do losango mistura dois casos, erro aceitável e erro que não dá mais pra dividir. Vale escrever a regra de parada antes de rodar: tamanho mínimo de subclasse (tipo 30 exemplos), número máximo de divisões por classe, e só aceitar a divisão se o macro-F1 na validação interna subir pelo menos um tanto que você fixa antes. Tudo decidido na validação, nunca no teste.

## A árvore bottom-up sozinha foi mal

Uma única árvore gulosa guiada pela matriz de confusão ficou uns 10 pontos abaixo do one-vs-rest simples em dois dos três cenários que testei (digits com 300 amostras: 79,5 contra 89,3; sintético com 20 classes: 75,0 contra 84,6). Só no digits completo ela ganhou, e por pouco (94,6 contra 93,4). Uma árvore aleatória também ficou abaixo do one-vs-rest. Um ensemble de 10 árvores, no primeiro benchmark, passou dele (96,1 contra 93,4).

Quem ganhou em tudo foi o one-vs-one. Com o classificador do SQQNN, com regressão logística e com o circuito de um qubit treinado por gradiente (98,4% no digits com PCA para 16 dimensões, contra 96,3 do one-vs-rest com o mesmo circuito). Eu colocaria OvO como um terceiro ramo da comparação e, se a árvore ficar, usaria ensemble em vez de uma árvore só.

## O código de 5 qubits

Com 32 palavras pra até 32 classes não sobra redundância nenhuma, então um qubit errado já dá classe errada. Testei a versão mínima (4 bits pra 10 classes do digits) e ela perdeu 26 pontos pro one-vs-rest com os classificadores lineares e 10 pontos com o circuito. Escolher as palavras pela matriz de confusão não ajudou nada (62,9 contra 66,2 aleatório, com o SQQNN). Pra "ECOC guiado pela confusão" fazer diferença o código precisa de mais bits que log₂K, aí dá pra afastar as classes que se confundem.

Com ECOC denso também não achei ganho. Com o classificador do SQQNN, códigos equidistantes (Hadamard) dão exatamente a mesma predição que one-vs-rest, porque a solução de mínimos quadrados de cada coluna é combinação linear das colunas do one-vs-rest. Com logística e com o circuito ficou parecido, nunca melhor que OvO. Código aleatório denso ficou pior que one-vs-rest com os lineares (85,4 contra 91,9 no SQQNN) e empatou com o circuito. As palavras não usadas ainda servem como opção de rejeição, isso continua valendo.

## Vazamento

Matriz de confusão, árvore, código, K-means e limiares precisam ser calculados dentro de cada fold de treino, numa divisão interna, sem tocar no fold de teste. Medi quanto isso infla o resultado quando é feito errado: zero no digits e +1,3 ponto no sintético. É pouco, mas banca de dissertação pergunta, e com modelo de mais capacidade pode ser maior. Detalhes em [avaliacao.md](avaliacao.md).

## 1 qubit contra 5 qubits

Do jeito que está, os dois ramos mudam ao mesmo tempo a decomposição (árvore vs código), o circuito, o número de parâmetros e o treino, então se um ganhar não dá pra dizer por quê. Dá pra arrumar cruzando os fatores (árvore com nós de 1 qubit e com nós de 5 qubits, código com colunas de 1 qubit e com o circuito conjunto de 5) ou pelo menos reportando o número de parâmetros junto.

Precisa de baseline clássico nos mesmos embeddings: regressão logística, SVM linear e, se der, BERTimbau com fine-tuning. "Comparar com a literatura" não resolve porque ninguém usou esse corpus. E como tudo roda no Aer, os dois modelos são simulados classicamente; se houver vantagem, ela vai ter que aparecer em acurácia por parâmetro ou por shot, porque em tempo não vai.

## Fuzzy

Do jeito que está escrito ainda é vago. Três versões que fazem sentido, da mais útil pra menos:

1. Grau de pertinência por ODS, μ_j(x) entre 0 e 1, e um limiar. É multirrótulo suave e resolve a explosão de combinações de graça. A probabilidade P(|0⟩) do qubit já faz esse papel depois de calibrada.
2. Roteamento suave na árvore: a amostra desce pelos dois lados com peso, e o score da folha é o produto das probabilidades do caminho (dicotomias aninhadas probabilísticas). A versão com lógica fuzzy disso são as árvores de decisão fuzzy do Janikow.
3. Fuzzy c-means no lugar do K-means na etapa de subclasses.

Pro artigo "rígido vs fuzzy", o lado suave precisa ser comparado com probabilidade calibrada (Platt ou isotônica). Sem isso não dá pra separar o que é fuzzy do que é só ter saída probabilística.

## O fluxo que eu sugeriria

```mermaid
flowchart LR
    A[Ementas do banco<br/>leis de 2000 em diante, sem limpeza] --> B[Embeddings BERTimbau<br/>whitening/PCA ajustado por fold]
    B --> CV{{Fold externo<br/>estratificação iterativa<br/>+ divisão temporal}}
    CV --> CNT{Quantas combinações<br/>de ODS existem?}
    CNT -->|algumas dezenas| LP[Label powerset<br/>OvO / ensemble de árvores com nós de 1 qubit]
    CNT -->|centenas| F[Multirrótulo<br/>17 rótulos]
    F --> BR[Binary relevance<br/>17 classificadores de 1 qubit]
    F --> CC[Classifier chains / RAkEL k=3]
    F --> H[Árvore de rótulos estilo HOMER<br/>K-means balanceado nos rótulos]
    BR --> T[Limiar por rótulo<br/>validação interna]
    CC --> T
    H --> T
    T --> SOFT{Decisão rígida<br/>vs fuzzy/suave}
    CV --> BASE[Baselines clássicos<br/>LogReg / SVM / BERTimbau fine-tuned]
    LP --> E
    SOFT --> E[Métricas no fold externo<br/>macro/micro-F1, Hamming, acurácia exata,<br/>F1 por ODS, shots, parâmetros]
    BASE --> E
```

Se a dissertação precisar manter combinação como classe, o bloco multirrótulo vira: podar combinações raras, montar árvore ou ECOC pela confusão numa divisão interna, rodar o loop de K-means (reconstruindo árvore ou código, com regra de parada) e avaliar.
