# Métodos do lado quântico

Estes só existem porque a saída é um estado quântico. Nenhum deles funciona com o circuito reduzido do paper do SQQNN, que vira uma rotação R_y única, mas todos funcionam com circuito variacional treinado por gradiente, que é o seu caso.

## Estados-rótulo na esfera de Bloch

Pérez-Salinas et al. (o artigo de data re-uploading) escolhem K pontos bem separados na esfera de Bloch, por exemplo os 4 vértices de um tetraedro ou os 6 de um octaedro, e treinam o circuito com uma perda de fidelidade: fidelidade 1 com o estado da classe certa. Na versão ponderada, o alvo pras outras classes é a sobreposição geométrica (1/3 no tetraedro). A predição é o estado-rótulo com maior fidelidade, o que em hardware exige tomografia de um qubit, medindo X, Y e Z. Foi demonstrado em armadilha de íons (Dutta et al. 2022), e o classificador multiclasse por SWAP test usa a mesma ideia.

É o único multiclasse que é nativo de um qubit; OvR, OvO e árvores multiplicam o número de circuitos. Só que o circuito tem que conseguir levar o estado pela esfera toda. O SQQNN reduzido vira uma R_y só e anda num círculo máximo (plano X–Z), aí os estados-rótulo ficariam nesse círculo, que é a codificação simplex em 2D, com separação ruim acima de 3 classes. E perde a forma fechada: precisa do neurônio completo (α, β, γ) com gradiente. O limite de capacidade é a própria esfera, uns 4 a 6 pontos bem separados na prática. Dez dígitos não cabem, 17 ODS muito menos.

- Pérez-Salinas, Cervera-Lierta, Gil-Fuster & Latorre 2020, *Data re-uploading for a universal quantum classifier*, Quantum 4, 226: https://quantum-journal.org/papers/q-2020-02-06-226/ (arXiv: https://arxiv.org/abs/1907.02085)
- Dutta et al. 2022, classificador de um qubit em armadilha de íons, PRA: https://arxiv.org/abs/2106.14059
- *A Multi-Class SWAP-Test Classifier*: https://arxiv.org/abs/2302.02994
- Código de referência: https://github.com/AdrianPerezSalinas/universal_qlassifier

## Leitura multi-observável

Em vez de um valor esperado só, mede vários observáveis (strings de Pauli ou projetores) e trata cada um como score de uma classe, ou compara com estados de referência por fidelidade. Um qubit dá no máximo três números independentes, ⟨X⟩, ⟨Y⟩, ⟨Z⟩ (o vetor de Bloch); com vários qubits aparecem muitas strings de Pauli. Os estudos comparam "maior valor esperado do observável da classe" com "maior fidelidade com o estado de referência" e mostram que a escolha dos observáveis afeta barren plateaus e o colapso neural.

Com um qubit é o mesmo que os estados-rótulo acima, com o mesmo teto. Na R_y do SQQNN, ⟨X⟩ = sin β não traz informação nova e ⟨Y⟩ = 0. Com vários qubits sai da premissa de um qubit.

- *A Multi-Classification Hybrid QNN Using an All-Qubit Multi-Observable Measurement Strategy*, Entropy 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC8947049
- *Empirical Study of Observable Sets in Multiclass Quantum Classification*: https://arxiv.org/abs/2602.08485
- PdrQC, representações no espaço de Pauli: https://arxiv.org/abs/2604.16877

## Qudit ou estados da base de vários qubits

Cada classe vira um estado da base computacional de um qudit de d níveis, ou de log₂K qubits, e a classe prevista é o resultado mais provável. A seção 8 do paper do SQQNN descreve um circuito de preparação de estado de 2 qubits para 4 classes, treinado em sequência e tirando os dados de cada classe depois que o ângulo dela é fixado. O artigo do qudit (Souza, Guingo, Giraldi & Portugal 2025) usa um unitário de dimensão d construído pela transformada de Cayley de uma matriz antissimétrica, com p_j = ∏_{k<j} sin²θ_k cos²θ_{d−j}. Os ângulos vêm de features quadráticas com pesos ajustados por SVM regularizado e escalados por ~100. Reportam 98,88% no EMNIST-Digits e 89,90% no EMNIST-Letters, depois de PCA pra 10 a 40 componentes.

Do ponto de vista clássico, isso é a [cascata sequencial](arvores.md#cascata-sequencial-stick-breaking) com nós SVM em features quadráticas; o qudit só amostra da distribuição categórica resultante. Pra ler os números do EMNIST, o baseline justo é SVM linear ou logística nas mesmas features quadráticas do PCA. Seu circuito de 5 qubits com 32 estados entra aqui também.

- Souza, Guingo, Giraldi & Portugal, *Single-Qudit Quantum Neural Networks for Multiclass Classification*: https://arxiv.org/abs/2503.09269 (QIP 2025: https://link.springer.com/article/10.1007/s11128-025-04998-x)
- *Classification of data with a qudit, a geometric approach*, QMI 2024: https://link.springer.com/article/10.1007/s42484-024-00146-3
- *Data re-uploading with a single qudit*, QMI 2023: https://link.springer.com/article/10.1007/s42484-023-00125-0

## Votação por torneio dentro do circuito

Um circuito de vários qubits com K(K−1)/2 qubits de leitura, cada um codificando o resultado de uma comparação i contra j; a predição é a classe com mais vitórias. Os autores argumentam que, com orçamento fixo de shots, isso resolve melhor que codificação one-hot ou binária na saída. É o voto do OvO dentro de um circuito emaranhado, sem versão de um qubit. A ideia que dá pra aproveitar é agregar na decisão pra aguentar ruído de shot, e isso vale igual pro OvO clássico em cima de saídas de um qubit.

- *Quantum Classification through Tournament Voting for Robust Single-Shot Inference*: https://arxiv.org/abs/2406.04944
- QUILT, ensemble de classificadores quânticos diversos, AAAI 2022: https://arxiv.org/abs/2309.15056
