# Rice Leaf-Disease Classification

Classifies three rice leaf diseases -- **Bacterial leaf blight, Brown spot, and Leaf smut** -- from
the small UCI dataset (120 images, 40 per class). Because the dataset is tiny, the work centers on a
careful data-quality pipeline plus backbone features with classical heads, rather than end-to-end
deep training.

## Best result (executed)

`notebooks/best_result/Rice_Leaf_Pipeline_v5.ipynb`, final table:

| Experiment | Accuracy | F1 |
|---|---:|---:|
| Exp7: LogReg + 3 backbones | **100.0%** | 1.000 |
| Exp8: Ensemble (SVM+RF+GBM) + 3 backbones | 100.0% | 1.000 |
| Exp4/Exp6: SVM / GBM + 3 backbones | 99.5% | 0.995 |
| Exp2: SVM + MobileNetV2 | 99.0% | 0.990 |

## Progression

- **v2** (`archive/Rice_Leaf_Pipeline_v2.ipynb`) -- MobileNetV2 features + heads; ensemble 89.5%. Also shows that naive augmentation and CBAM *hurt* on this tiny set (some experiments collapse to 10-30%).
- **v3, v4** (`archive/`) -- add more backbones and ensembling; reach 94.4%.
- **v5** (`best_result/`) -- three-backbone features with a linear head reach 100% on the held-out split.
- **Improved pipelines** (`archive/Improved_Rice_Disease_Pipeline.ipynb`, `Improved_MobileNetV2_Pipeline.ipynb`) -- 5-fold cross-validated variants confirming ~94% mean with high per-fold variance (small-sample effect).
- **EfficientNetB3 trials** (`archive/EfficientNetB3_*`, `Rice_Leaf_EfficientNetB3_COMPLETE.ipynb`) -- end-to-end deep fine-tuning attempts; underperform the frozen-feature approach on this dataset.

The 19-step data-quality pipeline (Gaussian blur, CLAHE, outlier detection, leakage-safe
normalization) is documented in [`../../docs/Rice_Leaf_19_Step_Pipeline.md`](../../docs/Rice_Leaf_19_Step_Pipeline.md);
a full dataset overview is in [`../../docs/Rice_Leaf_Dataset_Overview.md`](../../docs/Rice_Leaf_Dataset_Overview.md).

`results/` holds the final comparison figure, combined confusion matrices, and cross-validation plots.

## Data

UCI Rice Leaf Diseases dataset (ID 486) -- see [`data/README.md`](data/README.md).
