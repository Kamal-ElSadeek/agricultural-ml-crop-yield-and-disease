# Tomato Leaf-Disease Classification

Classifies tomato (and bell-pepper) leaf conditions from the PlantVillage subset. Same method as the
other crops -- backbone features with classical heads -- plus a dedicated **ablation study** on the
preprocessing pipeline.

## Best result (executed)

`notebooks/best_result/Tomato_Pipeline_v2.ipynb`, final table:

| Experiment | Accuracy | F1 |
|---|---:|---:|
| Exp3: SVM + 3 backbones | **98.2%** | 0.982 |
| Exp6: LogReg + 3 backbones | 97.8% | 0.978 |
| Exp8: Ensemble (SVM+RF+GBM) | 97.5% | 0.975 |
| Exp1: SVM + MobileNetV2 | 92.3% | 0.923 |

The v1 ablation baseline was 89.6%; three-backbone features lift it to 98.2% (+8.6 points).

## Ablation study

`results/ablation_study_results.csv` and `ablation_study_comparison.png` isolate the effect of each
preprocessing technique on a MobileNetV2 baseline:

| Step | Test accuracy |
|---|---:|
| Baseline (no techniques) | 89.6% |
| + Gaussian blur | 90.6% |
| + CLAHE | 89.4% |
| + standard augmentation | 83.5% |
| + domain-aware augmentation | 81.9% |
| + two-phase fine-tuning | 85.6% |

Finding: on this setup Gaussian blur gives a small gain, while heavy augmentation and fine-tuning
*reduce* accuracy and cost far more time -- which motivated the frozen-feature + classical-head
design used for the best result. The `archive/` notebooks hold the GPU training runs, the K-fold
ensemble variant, and repeated ablation runs.

## Data

PlantVillage tomato + pepper subset -- see [`data/README.md`](data/README.md).
