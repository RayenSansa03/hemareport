| Model | Ext. accuracy EN | Ext. accuracy FR | Ext. coverage EN / FR | Ext. accuracy when answering EN / FR | In-domain accuracy EN / FR | In-domain accuracy when answering EN / FR |
|---|---|---|---|---|---|---|
| v1 | 0.320 (0.25-0.40) | 0.373 (0.30-0.45) | 1.00 / 1.00 | 0.320 / 0.373 | 0.943 / 0.938 | 0.943 / 0.938 |
| v1 + abstention | - | - | 0.55 / 0.61 | 0.415 / 0.396 | 0.943 / 0.938 | 0.994 / 0.985 |
| v2 | 0.300 (0.23-0.38) | 0.307 (0.24-0.38) | 1.00 / 1.00 | 0.300 / 0.307 | 0.915 / 0.910 | 0.915 / 0.910 |
| v2 + abstention | - | - | 0.53 / 0.55 | 0.418 / 0.415 | 0.915 / 0.910 | 0.994 / 0.991 |

Thresholds (chosen on calibration + validation only):

- v1: EN 0.957 (val coverage 0.90), FR 0.896 (val coverage 0.90)
- v2: EN 0.938 (val coverage 0.90), FR 0.905 (val coverage 0.90)

Colour-shift diagnostic (same BloodMNIST images, accuracy original -> shifted):

| Model | cool | magenta | warm | zoomout50 | zoomout70 |
|---|---|---|---|---|---|
| v1 | 0.95->0.94 / 0.95->0.95 | 0.95->0.94 / 0.95->0.95 | 0.95->0.95 / 0.95->0.95 | 0.95->0.71 / 0.95->0.70 | 0.95->0.85 / 0.95->0.81 |
| v2 | 0.95->0.93 / 0.93->0.93 | 0.95->0.94 / 0.93->0.94 | 0.95->0.94 / 0.93->0.94 | 0.95->0.93 / 0.93->0.94 | 0.95->0.96 / 0.93->0.96 |
(EN / FR in each cell)

Paired comparison v1 vs v2 (exact McNemar):

- ext_test EN: n=150, v1 only right 5, v2 only right 2, p = 0.4531
- ext_test FR: n=150, v1 only right 11, v2 only right 1, p = 0.006348
- test EN: n=400, v1 only right 16, v2 only right 5, p = 0.0266
- test FR: n=400, v1 only right 20, v2 only right 9, p = 0.06143
