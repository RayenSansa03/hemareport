# Teacher report quality check

- Lines read: 1198
- Duplicates removed (first kept): 0
- Kept: 1198
- Rejected: 0
- Expected ids still without a clean report: 242

## Kept reports per split and class

| split | basophil | eosinophil | erythroblast | immature_granulocyte | lymphocyte | monocyte | neutrophil | platelet | total |
|---|---|---|---|---|---|---|---|---|---|
| train | 150 | 150 | 150 | 150 | 150 | 150 | 149 | 149 | 1198 |
| val | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| test | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Hard rejections (reason: count)

- none

## Soft flags on kept reports (flag: count)

- en_other_class_named_in_findings: 195
- fr_other_class_named_in_findings: 195

## Length (words per report: findings + conclusion)

| language | mean | min | max |
|---|---|---|---|
| en | 35.8 | 16 | 51 |
| fr | 38.3 | 20 | 55 |

## Most frequent openings of the first finding (diversity check)

- en: 'the nucleus is' 49% ; 'the cell is' 31% ; 'the cytoplasm contains' 14% ; 'the cell contains' 3% ; 'the cell has' 2%
- fr: 'le noyau est' 49% ; 'la cellule est' 31% ; 'le cytoplasme contient' 14% ; 'la cellule contient' 3% ; 'la cellule présente' 2%
