| Model | Params | Accuracy EN | Accuracy FR | Unknown EN / FR | Report consistency EN / FR | EN/FR agreement |
|---|---|---|---|---|---|---|
| ResNet-18 (1,200 images) | 11M | 0.980 | - | - | - | - |
| ResNet-18 (full train) | 11M | 0.998 | - | - | - | - |
| Qwen3.5-2B zero-shot | 2B | 0.445 | 0.595 | 0.0% / 0.0% | 0.01 / 0.54 | 0.438 |
| MedGemma 1.5 4B zero-shot (4-bit) | 4B | 0.125 | - | 0.0% / - | 0.91 / - | - |
| HemaReport (frozen vision) | 2B | 0.910 | 0.905 | 0.0% / 0.0% | 1.00 / 1.00 | 0.965 |
| HemaReport (QLoRA) | 2B | 0.960 | 0.948 | 0.0% / 0.0% | 1.00 / 1.00 | 0.978 |
| **HemaReport (merged 16-bit)** (deployed) | 2B | 0.943 | 0.938 | 0.0% / 0.0% | 1.00 / 1.00 | 0.983 |

Image classifiers (ResNet-18) output no text: their accuracy is shown in the EN column.
