# Plant-Disease Classification

Leaf-disease image classification for three crops -- **Apple, Rice, and Tomato** -- sharing one
method: use pretrained CNN backbones as **frozen feature extractors**, then train **classical ML
heads** (SVM, RandomForest, GradientBoosting, LogisticRegression, KNN) and ensembles on the extracted
features. On the small datasets here this transfer-learning-plus-classical-head approach clearly
outperforms end-to-end fine-tuning, which overfits.

## Shared method

1. Data-quality preprocessing: Gaussian blur and CLAHE contrast enhancement, outlier screening, and
   a leakage-safe normalize-after-split protocol (documented for rice in
   [`../docs/Rice_Leaf_19_Step_Pipeline.md`](../docs/Rice_Leaf_19_Step_Pipeline.md)).
2. Feature extraction from one or more backbones -- MobileNetV2, and a concatenated "3 backbones"
   (3,584-d) or "4 backbones" (5,632-d) feature vector.
3. Classical heads and ensembles on the features; optional tuning.
4. Optional attention and regularization helpers in
   [`shared_utilities/`](shared_utilities/) -- CBAM, Mixup, and knowledge distillation.

## Results by crop (executed)

| Crop | Dataset | Classes | Best experiment | Accuracy | F1 |
|---|---|---:|---|---:|---:|
| Rice leaf | UCI 486 (120 images) | 3 | LogReg / Ensemble + 3 backbones | 100.0% | 1.000 |
| Apple | PlantVillage apple subset | 4 | LogReg + 3 backbones (and tuned SVM) | 99.8% | 0.998 |
| Tomato | PlantVillage tomato + pepper | multi | SVM + 3 backbones | 98.2% | 0.982 |

Each crop folder's README gives the full experiment table and the progression that reached these
numbers. The apple result exceeds the literature benchmarks recorded in the notebook (GoogLeNet
97.6%, EfficientNet-B4 98.3%, DenseNet201 98.75%).

## Layout

```text
apple/      Apple_Pipeline_v2 + confusion matrix
rice_leaf/  v2 -> v5 progression (best_result = v5), improved pipelines, EfficientNetB3 trials
tomato/     Tomato_Pipeline_v2 (best) + ablation study on preprocessing
shared_utilities/  CBAM / Mixup / distillation notebook and helper module
```

Datasets and trained weights are not included; see each `data/README.md`.
