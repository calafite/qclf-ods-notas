# Catálogo de métodos

Uma linha por método. A nota (1 a 5) é minha e vale pra este contexto específico: classificador binário fraco (o SQQNN resolve mínimos quadrados em forma fechada; o circuito variacional é treinado por gradiente) e a ideia de manter a parte quântica pequena. Fora desse contexto vários desses métodos são ótimos.

A coluna "SQQNN" diz se o método funciona com a implementação do paper sem mexer nela: cada modelo binário continua sendo o circuito reduzido de um qubit, treinado pelo LLS da Eq. 6, e toda a combinação acontece classicamente depois. "Variacional" diz se funciona com circuito treinado por gradiente, que é o seu caso no Qiskit. "Modelos" é quantos classificadores binários (ou circuitos) treinar para K classes ou L rótulos. "Avaliações" é quantos circuitos rodam por predição, o que importa se um dia isso for estimado por shots em hardware.

| Método | Família | Nota | SQQNN | Variacional | Modelos | Avaliações por predição |
|---|---|---|---|---|---|---|
| [One-vs-one](pares.md#one-vs-one) | pares | 5 | sim | sim | K(K−1)/2 | K(K−1)/2 |
| [Acoplamento por pares](pares.md#acoplamento-por-pares-pairwise-coupling) | pares | 3 | sim | sim | K(K−1)/2 | K(K−1)/2 |
| [DDAG](pares.md#ddag) | pares | 3 | sim | sim | K(K−1)/2 | K−1 |
| [OvO com peso por competência](pares.md#ovo-com-peso-por-competência-dynovo-drcw-ovo) | pares | 2 | sim | sim | K(K−1)/2 | K(K−1)/2 + kNN |
| [Híbrido OvR + OvO](pares.md#híbrido-ovr--ovo-all-and-one) | pares | 3 | sim | sim | K + K(K−1)/2 | K + 1 |
| [ECOC denso](codigos.md#ecoc-denso) | códigos | 1 | sim | sim | L (≈10·log₂K) | L |
| [ECOC ternário + decodificação por perda](codigos.md#ecoc-ternário-e-decodificação-por-perda) | códigos | 2 | sim | sim | L | L |
| [ECOC dependente do problema](codigos.md#ecoc-dependente-do-problema-decoc-subclass-ecoc-ecoc-one) | códigos | 2 | sim | sim | ≈K−1 + extras | ≈K |
| [ECOC mínimo](codigos.md#ecoc-mínimo) | códigos | 1 | sim | sim | ⌈log₂K⌉ | ⌈log₂K⌉ |
| [ECOC N-ário](codigos.md#ecoc-n-ário) | códigos | 1 | não | sim | L multiclasse | L |
| [Codificação simplex](codigos.md#codificação-simplex) | códigos | 3 | sim | sim | 1 com K−1 saídas | K−1 |
| [Códigos aprendidos (Crammer–Singer)](codigos.md#códigos-aprendidos-crammersinger) | códigos | 1 | não | não | L | L |
| [ECOC quântico](codigos.md#ecoc-quântico) | códigos | 1 | não | não | L QSVMs | L |
| [Dicotomias aninhadas](arvores.md#dicotomias-aninhadas) | árvores | 4 | sim | sim | K−1 por árvore | K−1, ou ≈log₂K descendo guloso |
| [Cascata sequencial (stick-breaking)](arvores.md#cascata-sequencial-stick-breaking) | árvores | 2 | sim | sim | K−1 | até K−1 |
| [Hierarquia de classes pelos dados](arvores.md#hierarquia-de-classes-construída-pelos-dados) | árvores | 2 | sim | sim | K−1 | ≈log₂K |
| [Filter tree / torneios](arvores.md#filter-tree-e-torneios-com-correção-de-erro) | árvores | 2 | sim | sim | K−1 | log₂K |
| [FDA / optimal scoring](outros.md#fda--optimal-scoring) | pós-processamento | 4 | sim | sim | os K do OvR + LDA | K |
| [Construção de Kesler](outros.md#construção-de-kesler) | um modelo só | 2 | não | sim | 1 em K·d dimensões | K |
| [Perdas multiclasse conjuntas](outros.md#perdas-multiclasse-conjuntas) | direto | 2 | não | sim | 1 conjunto | K saídas |
| [Boosting multiclasse](outros.md#boosting-multiclasse) | ensemble | 1 | sim | sim | T rodadas | T |
| [Estados-rótulo na esfera de Bloch](quanticos.md#estados-rótulo-na-esfera-de-bloch) | quântico | 3 | não | sim | 1 circuito | 1 circuito × 3 bases |
| [Leitura multi-observável](quanticos.md#leitura-multi-observável) | quântico | 2 | não | sim | 1 circuito | 1 × nº de observáveis |
| [Qudit / estados da base de vários qubits](quanticos.md#qudit-ou-estados-da-base-de-vários-qubits) | quântico | 2 | não | sim | 1 circuito | 1 |
| [Votação por torneio no circuito](quanticos.md#votação-por-torneio-dentro-do-circuito) | quântico | 1 | não | sim | 1 circuito, K(K−1)/2 qubits de leitura | 1 |
| [Binary relevance](multirrotulo.md#binary-relevance) | multirrótulo | 4 | sim | sim | L (17 ODS) | L |
| [Classifier chains](multirrotulo.md#classifier-chains-cc-e-ecc) | multirrótulo | 3 | sim | sim | L por cadeia | L, em sequência |
| [Label powerset](multirrotulo.md#label-powerset) | multirrótulo | 2 | sim | sim | multiclasse sobre as combinações | depende da redução |
| [Pruned sets](multirrotulo.md#pruned-sets) | multirrótulo | 1 | sim | sim | multiclasse sobre as combinações frequentes | depende da redução |
| [RAkEL](multirrotulo.md#rakel) | multirrótulo | 2 | sim | sim | m LPs de até 2^k classes | m × custo do LP |
| [HOMER](multirrotulo.md#homer) | multirrótulo | 3 | sim | sim | um nó multirrótulo pequeno por nó interno | ≈log L níveis |

One-vs-rest ficou de fora da tabela de propósito, porque é o ponto de partida e tudo aqui é comparado com ele.

Os arquivos:

- [pares.md](pares.md): one-vs-one e variações
- [codigos.md](codigos.md): códigos de saída (ECOC) em geral
- [arvores.md](arvores.md): árvores, cascatas, torneios
- [outros.md](outros.md): FDA, Kesler, perdas conjuntas, boosting
- [quanticos.md](quanticos.md): métodos que só existem do lado quântico
- [multirrotulo.md](multirrotulo.md): quando uma lei pode ter vários ODS
