# Error analysis - HemaReport

- images: 400
- wrong in EN: 16, wrong in FR: 21
- wrong in both languages: 14 (same wrong class in both: 14)
- wrong only in EN: 2, only in FR: 7
- EN and FR predict different classes: 9

## Wrong images per true class (EN or FR)

- monocyte: 6
- immature_granulocyte: 5
- neutrophil: 4
- basophil: 3
- lymphocyte: 2
- erythroblast: 2
- eosinophil: 1

## All errors

| idx | true | EN pred | FR pred | wrong in |
|---|---|---|---|---|
| 328 | neutrophil | immature_granulocyte | neutrophil | EN |
| 533 | monocyte | monocyte | immature_granulocyte | FR |
| 571 | monocyte | lymphocyte | lymphocyte | EN+FR |
| 839 | neutrophil | immature_granulocyte | immature_granulocyte | EN+FR |
| 869 | immature_granulocyte | immature_granulocyte | neutrophil | FR |
| 1018 | basophil | basophil | immature_granulocyte | FR |
| 1027 | lymphocyte | immature_granulocyte | immature_granulocyte | EN+FR |
| 1044 | monocyte | immature_granulocyte | immature_granulocyte | EN+FR |
| 1443 | neutrophil | neutrophil | monocyte | FR |
| 1618 | immature_granulocyte | monocyte | monocyte | EN+FR |
| 1814 | erythroblast | lymphocyte | lymphocyte | EN+FR |
| 1978 | eosinophil | eosinophil | platelet | FR |
| 1993 | immature_granulocyte | monocyte | monocyte | EN+FR |
| 2310 | immature_granulocyte | monocyte | immature_granulocyte | EN |
| 2311 | monocyte | lymphocyte | lymphocyte | EN+FR |
| 2363 | immature_granulocyte | immature_granulocyte | erythroblast | FR |
| 2383 | basophil | basophil | immature_granulocyte | FR |
| 2388 | monocyte | lymphocyte | lymphocyte | EN+FR |
| 2460 | erythroblast | immature_granulocyte | immature_granulocyte | EN+FR |
| 2565 | neutrophil | immature_granulocyte | immature_granulocyte | EN+FR |
| 2738 | lymphocyte | monocyte | monocyte | EN+FR |
| 2773 | monocyte | lymphocyte | lymphocyte | EN+FR |
| 3045 | basophil | immature_granulocyte | immature_granulocyte | EN+FR |
