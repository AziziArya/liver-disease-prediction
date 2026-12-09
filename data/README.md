# Data

`ilpd.csv` — **ILPD (Indian Liver Patient Dataset)**, 583 records, UCI Machine Learning Repository.

- Source: https://archive.ics.uci.edu/dataset/225 · DOI [10.24432/C5D02C](https://doi.org/10.24432/C5D02C)
- Citation: Ramana, B. & Venkateswarlu, N. (2022). *ILPD (Indian Liver Patient Dataset)* [Dataset]. UCI Machine Learning Repository.
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

The file is included unchanged. **Its header is in the wrong order** for the last six columns
(a known issue of the widely shared copy). The values follow the UCI variable order
Age, Gender, TB, DB, Alkphos, Sgpt, Sgot, TP, ALB, A/G Ratio, Selector, so the code renames them:

| header in the CSV | real variable |
|---|---|
| tot_proteins | alkphos (Alkaline Phosphotase, IU/L) |
| albumin | sgpt (ALT, IU/L) |
| ag_ratio | sgot (AST, IU/L) |
| sgpt | tot_proteins (Total proteins, g/dL) |
| sgot | albumin (Albumin, g/dL) |
| alkphos | ag_ratio (Albumin/Globulin ratio) |

`is_patient`: 1 = liver patient (416), 2 = no liver disease (167) → recoded to `liver_disease` 1 / 0.
