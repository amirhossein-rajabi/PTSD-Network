# PTSD-Network

Protein-protein interaction network analysis of the genes reported in war-related post-traumatic stress disorder (PTSD), taken from Table 1 of the systematic review of gene expression and DNA methylation in war-related PTSD.

## Contents

- `PTSD_Supplementary_Tables.xlsx`: Supplementary Tables S1 to S13 (genes, extraction records, exclusions, STRING edges, node metrics, modules, permutation tests, enrichment, expression, disease and drug annotation)
- `Figure_2.png`: network coloured by layer (A) and by Louvain module (B); node size is degree
- `gephi/`: node and edge tables for Gephi
- `code/`: analysis code and notes

## Methods in brief

- 127 protein-coding genes (79 transcriptomic, 42 epigenomic, 6 in both layers) harmonised to HGNC
- STRING v12.5 full network without text mining, combined score of at least 0.400: 82 connected genes, 175 interactions
- Louvain modules (7 modules, Q = 0.560), 10,000-iteration permutation tests, over-representation analysis in g:Profiler
- Annotation from GTEx v8, Human Protein Atlas (release 25) and Open Targets
