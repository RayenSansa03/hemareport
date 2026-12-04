# Teacher report quality check

- Lines read: 1440
- Duplicates removed (first kept): 0
- Kept: 1440
- Rejected: 0
- Expected ids still without a clean report: 0

## Kept reports per split and class

| split | basophil | eosinophil | erythroblast | immature_granulocyte | lymphocyte | monocyte | neutrophil | platelet | total |
|---|---|---|---|---|---|---|---|---|---|
| train | 150 | 150 | 150 | 150 | 150 | 150 | 150 | 150 | 1200 |
| val | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 80 |
| test | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 160 |

## Hard rejections (reason: count)

- none

## Soft flags on kept reports (flag: count)

- en_other_class_named_in_findings: 232
- fr_other_class_named_in_findings: 232

## Length (words per report: findings + conclusion)

| language | mean | min | max |
|---|---|---|---|
| en | 35.8 | 16 | 53 |
| fr | 38.3 | 20 | 55 |

## Most frequent openings of the first finding (diversity check)

- en: 'the nucleus is' 49% ; 'the cell is' 31% ; 'the cytoplasm contains' 13% ; 'the cell contains' 2% ; 'the cell has' 2%
- fr: 'le noyau est' 49% ; 'la cellule est' 31% ; 'le cytoplasme contient' 13% ; 'la cellule contient' 2% ; 'la cellule présente' 2%
