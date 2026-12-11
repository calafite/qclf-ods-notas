# Texto: das ementas aos embeddings

## Ementa em vez de texto integral

A decisão de usar a ementa faz sentido. Ela cabe no limite de 512 tokens do BERTimbau, então some o problema de documento longo. Não tem ruído de OCR. E calcular embedding fica muito mais rápido.

O professor tem razão sobre não limpar o texto. O BERT foi pré-treinado em texto cru e usa as palavras funcionais pra entender contexto, então tirar stopword costuma piorar o embedding. Limpeza agressiva fazia sentido em bag-of-words e TF-IDF; com modelo contextual ela atrapalha.

O risco que sobra é a ementa não mencionar todos os ODS que a lei toca, o que derrubaria a revocação nos ODS secundários. Se der tempo, vale comparar com "ementa + primeiros artigos" depois. Num trabalho sobre legislação europeia, os primeiros artigos foram os que mais pesaram na classificação por ODS (*Hybrid Classification of European Legislation Using Sustainable Development Goals*, 2025).

## BERTimbau

É o BERT pré-treinado em português do Brasil (brWaC), nas versões base (768 dimensões) e large (1024). Se um dia voltar ao texto integral, as opções são truncar mantendo o começo, ou quebrar em janelas de até 512 tokens, calcular o embedding de cada uma e fazer média ou máximo, ou ainda um modelo hierárquico pequeno em cima dos embeddings das janelas (Pappagari et al. 2019). Dai, Chalkidis et al. (2022) comparam essas opções em documentos jurídicos e médicos longos.

O embedding congelado (o [CLS] ou a média dos tokens) é o que entra no classificador quântico. Um BERTimbau com fine-tuning pra classificação é o baseline clássico forte que a dissertação precisa reportar.

## Geometria dos embeddings

Embedding cru de BERT é anisotrópico: ocupa um cone estreito do espaço, e a similaridade de cosseno entre quaisquer dois textos dá alta (Ethayarajh 2019). Isso atrapalha o K-means, qualquer coisa baseada em cosseno, e codificação por ângulo que espera feature espalhada num intervalo. A correção mais simples é whitening: centraliza e descorrelaciona com PCA (Su et al. 2021), o que de quebra já reduz a dimensão. Ajusta dentro do fold de treino (ver [avaliacao.md](avaliacao.md)).

## Como colocar 768 números num circuito

| Codificação | Qubits pra d = 768 | Observação |
|---|---|---|
| Estilo SQQNN: produto escalar clássico z = wᵀφ(x), depois uma R_y | 1 | Qualquer d funciona, mas toda a conta está no produto escalar clássico e o qubit só aplica uma sigmoide no resultado |
| Ângulo, uma feature por qubit | 768, ou PCA pra n | Precisa de PCA pra uns 4 a 16, então perde informação antes do circuito |
| Data re-uploading das features do PCA | poucos | Mais camadas em vez de mais qubits, treino por gradiente |
| Amplitude | ⌈log₂768⌉ = 10 | Preparar o estado é caro (profundidade cresce mais ou menos linear com d). No Aer sai de graça, o que deixa a simulação otimista sobre custo em hardware |

A dimensão do PCA ou do whitening é hiperparâmetro e entra na validação interna.

## Sobre o "Laine (2025)"

Não consegui confirmar qual artigo a sua visão geral cita. O candidato mais provável é o Timo Aukusti Laine (Financial Physics Lab, Finlândia), que publicou em 2025 uma série sobre formalismo quântico aplicado a embeddings de LLM:

- *Semantic Wave Functions: Exploring Meaning in Large Language Models Through Quantum Formalism*: https://arxiv.org/abs/2503.10664
- *The Quantum LLM: Modeling Semantic Spaces with Quantum Principles*: https://arxiv.org/abs/2504.13202 (publicado no *OA J Applied Sci Technol* 3(2), 2025)
- *Quantum LLMs Using Quantum Computing to Analyze and Process Semantic Information*: https://arxiv.org/abs/2512.02619

Se for ele, tem duas coisas pra saber. Os circuitos dele estimam similaridade de cosseno entre dois embeddings, não classificam nada. No 2512.02619, cada dimensão do embedding vai pra um qubit ("a QuantumCircuit with the number of qubits equal to the length of the input vectors"), com codificação por amplitude e uma Hadamard, e a probabilidade sai dos shots (128 qubits, 4096 shots, no `ibm_fez`). Do jeito que está descrito, é um estado produto, sem parâmetro treinável e sem emaranhamento entre dimensões, estimando uma quantidade que é trivial de calcular classicamente. A segunda coisa é o veículo: são preprints de autor único, as versões em periódico saíram no *OA Journal of Applied Science and Technology* (Opast Publishers), e o dblp só lista as versões do arXiv.

Isso combina mais com o objetivo original do projeto, similaridade entre normas, do que com um classificador multiclasse treinado. Se ele for a referência de desenho de circuito, a dissertação ainda precisa de uma referência de classificador treinável pro circuito, tipo o data re-uploading ([Pérez-Salinas et al. 2020](https://arxiv.org/abs/1907.02085)) ou o próprio SQQNN.

## Trabalhos parecidos sobre ODS

- RAFA 2030, do STF: ferramenta que etiqueta processos com ODS usando contagem de palavras-chave, aprendizado de máquina clássico e redes neurais. É o precedente brasileiro mais próximo. Documentação: https://agenda2030rafa.github.io/rafa_documentacao/ e artigo na Revista da CGU: https://doi.org/10.36428/revistadacgu.v14i26.548
- *Hybrid Classification of European Legislation Using Sustainable Development Goals* (2025): embeddings de sentença sem supervisão sobre atos da UE estruturados em Akoma Ntoso. https://doi.org/10.1007/978-3-031-80607-0_9
- sdgBERT: BERT em inglês ajustado pra classificar ODS, útil como referência de esquema de rótulos. https://huggingface.co/sadickam/sdgBERT

## Referências

- Souza, Nogueira & Lotufo 2020, *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*, BRACIS: https://link.springer.com/chapter/10.1007/978-3-030-61377-8_28 (modelos: https://huggingface.co/neuralmind/bert-base-portuguese-cased)
- Pappagari et al. 2019, *Hierarchical Transformers for Long Document Classification*: https://arxiv.org/abs/1910.10781
- Dai, Chalkidis et al. 2022, *Revisiting Transformer-based Models for Long Document Classification*: https://aclanthology.org/2022.findings-emnlp.534
- Ethayarajh 2019, *How Contextual are Contextualized Word Representations?*: https://aclanthology.org/D19-1006.pdf
- Su et al. 2021, *Whitening Sentence Representations for Better Semantics and Faster Retrieval*: https://arxiv.org/abs/2103.15316
- dblp do Laine: https://dblp.org/pid/401/9594.html
