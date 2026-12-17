# Code

`analysis.py` contains the code that was run for the war-related PTSD gene network, in order: extraction and HGNC harmonisation, the STRING v12.5 network without text mining, Louvain modules, permutation tests, g:Profiler enrichment, the Gephi and supplementary tables, the figure, and the tables built from the GTEx, Human Protein Atlas and Open Targets annotation (S11 to S13).

It is the executed history and not a cleaned pipeline. Later steps reuse variables from earlier ones and a few steps correct earlier results, so run it top to bottom in one session. Set the environment variable `WORKDIR` to a folder with `.cache/`, `results/`, `papers/` and `gephi_exports/`. The annotation queries were made through the public APIs of GTEx, the Human Protein Atlas and Open Targets and stored in `.cache/omics_R.pkl`; the steps that read that file are included.
