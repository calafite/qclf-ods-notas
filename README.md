# qclf-ods-notas

Material que juntei sobre como montar um classificador multiclasse (e multirrótulo) a partir de classificadores binários, pensando no seu projeto de classificar leis por ODS. Uma parte é revisão de literatura. A outra é benchmark que rodei usando como base o classificador de um qubit do SQQNN (o do paper do seu orientador) e um circuito variacional de um qubit simulado em numpy.

Se for ler uma coisa só, lê o [revisao-fluxograma.md](revisao-fluxograma.md). É o comentário direto sobre o fluxograma que você mandou pro professor, com os números dos benchmarks onde eles mudam alguma decisão. O resto é apoio:

- [metodos/](metodos/README.md) tem o catálogo. A tabela no README da pasta põe os 31 métodos numa página só, com nota, custo e se encaixa no SQQNN ou num circuito variacional. Os arquivos por família explicam cada um e trazem os links dos artigos.
- [avaliacao.md](avaliacao.md) trata de como validar sem vazar o conjunto de teste quando a árvore, o código ou o K-means são construídos a partir dos dados.
- [texto.md](texto.md) fala de ementa vs texto integral, BERTimbau, como colocar 768 dimensões dentro de um circuito, e do que eu achei sobre o "Laine (2025)".
- [benchmarks/](benchmarks/README.md) tem os resultados, os scripts e as tabelas completas.

Nada aqui foi rodado nas ementas. Os benchmarks usam digits, iris, wine, yeast e dados sintéticos, todos pequenos, então os números servem pra apontar direção. Sobre ODS em si eles não dizem nada, isso só o seu dado vai dizer.
