# Apple Leaf-Disease Classification

Classifies apple leaf conditions from the PlantVillage apple subset (healthy plus scab, black rot,
and cedar apple rust). Method: pretrained backbones as frozen feature extractors, then classical
heads and ensembles.

## Best result (executed)

`notebooks/Apple_Pipeline_v2.ipynb` runs 13 experiments. The final comparison table:

| Experiment | Accuracy | F1 |
|---|---:|---:|
| Exp6: LogReg + 3 backbones (3,584-d) | **99.8%** | 0.998 |
| Exp10: Tuned SVM + 3 backbones | 99.8% | 0.998 |
| Exp3: SVM + 3 backbones | 99.4% | 0.994 |
| Exp15: Optimized ensemble (4 backbones) | 99.7% | 0.997 |
| Exp1: SVM + MobileNetV2 (single backbone) | 98.0% | 0.979 |

Concatenating three backbones is the key jump over a single MobileNetV2; a linear head (LogReg) on
those features is enough to reach 99.8%. Literature benchmarks recorded in the notebook: GoogLeNet
97.62%, EfficientNet-B4 98.34%, DenseNet201 98.75%, AppleLeafNet 98.25%.

`results/confusion_matrix_improved.png` shows the final classifier's confusion matrix.

## Data

PlantVillage apple subset -- see [`data/README.md`](data/README.md).
