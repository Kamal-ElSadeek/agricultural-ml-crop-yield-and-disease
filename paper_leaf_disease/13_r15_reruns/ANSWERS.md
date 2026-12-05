# Paper 1 - R15: answers to the v12 review tracker

Updated 2026-11-19 04:37. Numbers come from the files on disk at that time; items marked 'not run yet' fill in as stages finish. Tables: analysis\ and supplement\. Pictures: review\ and figures\.

**#1/#2** Balanced accuracy and macro-F1, L3b:
  - cassava L5 - L3 (balanced accuracy): +8.10 (95% CI 5.55 to 10.66; 90% CI 6.14 to 10.07; TOST p = 0.999 -> not shown equivalent)
  - cassava L5 - L3 (macro f1): +7.58 (95% CI 5.33 to 9.84; 90% CI 5.85 to 9.31; TOST p = 0.999 -> not shown equivalent)
  - cassava L5 - L3b (balanced accuracy): +7.89 (95% CI 4.97 to 10.81; 90% CI 5.65 to 10.13; TOST p = 0.997 -> not shown equivalent)
  - cassava L3b - L3 (accuracy): -3.31 (95% CI -3.87 to -2.75; 90% CI -3.77 to -2.85; TOST p = 1.000 -> not shown equivalent)
  - plantdoc L5 - L3 (balanced accuracy): +0.13 (95% CI -1.25 to 1.50; 90% CI -1.01 to 1.26; TOST p = 0.006 -> equivalent within +-2)
  - plantdoc L5 - L3 (macro f1): -0.82 (95% CI -2.33 to 0.69; 90% CI -2.06 to 0.42; TOST p = 0.058 -> not shown equivalent)
  - plantdoc L5 - L3b (balanced accuracy): -0.12 (95% CI -1.56 to 1.33; 90% CI -1.30 to 1.07; TOST p = 0.007 -> equivalent within +-2)
  - plantdoc L3b - L3 (accuracy): -0.02 (95% CI -0.54 to 0.49; 90% CI -0.45 to 0.40; TOST p = 0.000 -> equivalent within +-2)
  - pp2020 L5 - L3 (balanced accuracy): -0.53 (95% CI -5.03 to 3.97; 90% CI -4.23 to 3.17; TOST p = 0.248 -> not shown equivalent)
  - pp2020 L5 - L3 (macro f1): -0.84 (95% CI -4.77 to 3.08; 90% CI -4.07 to 2.38; TOST p = 0.269 -> not shown equivalent)
  - pp2020 L5 - L3b (balanced accuracy): -1.66 (95% CI -5.33 to 2.02; 90% CI -4.68 to 1.36; TOST p = 0.423 -> not shown equivalent)
  - pp2020 L3b - L3 (accuracy): -0.26 (95% CI -0.86 to 0.35; 90% CI -0.76 to 0.24; TOST p = 0.000 -> equivalent within +-2)

**#3** PP 2020 seeds per configuration: L0 3, L3 3, L3b 3, L4 3, L5 3, L5p_LPFT 3, L5p_LPonly 3, L5p_draft 3, L6_LLRD 3

**#4** New candidates vs L3 and vs B (accuracy):
  - cassava L5p_LPFT - L3 (accuracy): +4.13 (95% CI 2.91 to 5.34; 90% CI 3.19 to 5.06; TOST p = 0.996 -> not shown equivalent)
  - cassava L5p_draft - L3 (accuracy): +1.90 (95% CI 0.49 to 3.31; 90% CI 0.82 to 2.99; TOST p = 0.428 -> not shown equivalent)
  - cassava L6_LLRD - L3 (accuracy): +5.41 (95% CI 4.64 to 6.18; 90% CI 4.82 to 6.00; TOST p = 1.000 -> not shown equivalent)
  - cassava L5p_LPFT - L5 (accuracy): -0.09 (95% CI -0.58 to 0.40; 90% CI -0.46 to 0.29; TOST p = 0.000 -> equivalent within +-2)
  - cassava L5p_draft - L5 (accuracy): -2.31 (95% CI -3.84 to -0.78; 90% CI -3.49 to -1.14; TOST p = 0.700 -> not shown equivalent)
  - cassava L6_LLRD - L5 (accuracy): +1.20 (95% CI 0.59 to 1.80; 90% CI 0.73 to 1.66; TOST p = 0.010 -> equivalent within +-2)
  - cassava L5p_LPonly - L3 (accuracy): -0.71 (95% CI -1.39 to -0.02; 90% CI -1.23 to -0.18; TOST p = 0.003 -> equivalent within +-2)
  - plantdoc L5p_LPFT - L3 (accuracy): -2.08 (95% CI -4.36 to 0.19; 90% CI -3.96 to -0.21; TOST p = 0.531 -> not shown equivalent)
  - plantdoc L5p_draft - L3 (accuracy): -2.27 (95% CI -4.19 to -0.35; 90% CI -3.84 to -0.69; TOST p = 0.616 -> not shown equivalent)
  - plantdoc L6_LLRD - L3 (accuracy): +0.57 (95% CI -1.73 to 2.87; 90% CI -1.32 to 2.46; TOST p = 0.102 -> not shown equivalent)
  - plantdoc L5p_LPFT - L5 (accuracy): -2.15 (95% CI -3.94 to -0.36; 90% CI -3.62 to -0.68; TOST p = 0.571 -> not shown equivalent)
  - plantdoc L5p_draft - L5 (accuracy): -2.34 (95% CI -4.00 to -0.67; 90% CI -3.70 to -0.97; TOST p = 0.664 -> not shown equivalent)
  - plantdoc L6_LLRD - L5 (accuracy): +0.50 (95% CI -1.26 to 2.26; 90% CI -0.95 to 1.95; TOST p = 0.045 -> equivalent within +-2)
  - plantdoc L5p_LPonly - L3 (accuracy): -1.30 (95% CI -2.94 to 0.34; 90% CI -2.65 to 0.05; TOST p = 0.187 -> not shown equivalent)
  - pp2020 L5p_LPFT - L3 (accuracy): +0.02 (95% CI -1.20 to 1.24; 90% CI -0.98 to 1.02; TOST p = 0.002 -> equivalent within +-2)
  - pp2020 L5p_draft - L3 (accuracy): -0.17 (95% CI -1.74 to 1.41; 90% CI -1.46 to 1.13; TOST p = 0.013 -> equivalent within +-2)
  - pp2020 L6_LLRD - L3 (accuracy): +0.37 (95% CI -0.90 to 1.63; 90% CI -0.67 to 1.40; TOST p = 0.007 -> equivalent within +-2)
  - pp2020 L5p_LPFT - L5 (accuracy): +0.42 (95% CI -1.23 to 2.07; 90% CI -0.94 to 1.78; TOST p = 0.030 -> equivalent within +-2)
  - pp2020 L5p_draft - L5 (accuracy): +0.24 (95% CI -0.95 to 1.43; 90% CI -0.74 to 1.21; TOST p = 0.003 -> equivalent within +-2)
  - pp2020 L6_LLRD - L5 (accuracy): +0.77 (95% CI -0.47 to 2.01; 90% CI -0.25 to 1.79; TOST p = 0.026 -> equivalent within +-2)
  - pp2020 L5p_LPonly - L3 (accuracy): -0.00 (95% CI -0.76 to 0.76; 90% CI -0.63 to 0.63; TOST p = 0.000 -> equivalent within +-2)

**#5** TOST recomputed from fold-level differences:
  - cassava L5 - L3 (accuracy): +4.22 (95% CI 3.08 to 5.35; 90% CI 3.34 to 5.09; TOST p = 0.997 -> not shown equivalent)
  - plantdoc L5 - L3 (accuracy): +0.07 (95% CI -1.43 to 1.56; 90% CI -1.16 to 1.29; TOST p = 0.007 -> equivalent within +-2)
  - pp2020 L5 - L3 (accuracy): -0.40 (95% CI -1.75 to 0.95; 90% CI -1.51 to 0.71; TOST p = 0.012 -> equivalent within +-2)

**#6** Factorial main effects (points of accuracy, 95%% CI): cassava backbone +6.8 (6.4 to 7.3); cassava input size +3.7 (3.2 to 4.1); cassava preprocessing +0.9 (0.6 to 1.3); plantdoc backbone +10.2 (8.9 to 11.5); plantdoc input size +4.0 (3.0 to 5.0); plantdoc preprocessing +2.1 (1.2 to 2.9).

**#7** Embedding check (ConvNeXt-B features, cosine >= 0.95): PlantDoc has 44 extra pairs not grouped by dHash; removing test images with such a neighbour in training (133 test evaluations) gives L5 - L3 = +0.07 points (-1.46 to 1.60). Sweep over tau 0.90-0.98 in supplement\S14b; picture sheet in review\embedding_pairs_plantdoc.

**#8** Throughput (images/s): A (L0) GPU b1 2; L3 (frozen) GPU b1 4; L5 (B, inference) GPU b1 3; A (L0) GPU b32 81; L3 (frozen) GPU b32 63; L5 (B, inference) GPU b32 98; A (L0) CPU b1 1; L3 (frozen) CPU b1 0; A (L0) CPU b8 3; L3 (frozen) CPU b8 0. Params/MACs per image: A (L0) 13.3M / 3.52 GMACs; L3 (frozen) 87.6M / 45.12 GMACs; L5 (B, inference) 87.6M / 45.12 GMACs

**#8b** Logistic-regression head refit on cached features (CPU, all images): rice A (L0) 0.8 s; rice L3 0.1 s; apple A (L0) 2.7 s; apple L3 0.7 s; tomato A (L0) 57.3 s; tomato L3 23.5 s; cassava A (L0) 151.8 s; cassava L3 20.7 s; plantdoc A (L0) 36.4 s; plantdoc L3 13.6 s; pp2020 A (L0) 4.6 s; pp2020 L3 0.8 s

**#9** Optional ImageNet-1k-only ConvNeXt-B: not run (Keras ships only the 21k->1k weights). DINOv2 (stage H) is run instead as the extra frozen backbone.

**#12** PlantDoc: 0 image files are in the folders but not in the fold file. Formats/modes: -. cv2 cannot read 0 of them. Class with the largest folder-vs-fold-file gap: none. See review\plantdoc_dropped\ (CSV + picture sheet).

**#13** ANAS: statement on how B's settings (architecture, phase schedule, learning rates) were developed - only Anas can confirm. Not a rerun.

**#14** A's tomato accuracy on the five seed-17 folds: 98.82% (folds: 98.79, 98.93, 99.01, 98.62, 98.76).

**#15** ANSWERED FROM THE CODE: n_train in the corrected t-test is the full training fold (compute.py uses 0.8 x dataset size for the benchmark families; R11 records n_train = n_fit + n_val for L4/L5). Not the 90% fit split.

**#16** PP 2020 has 5 pairs at dHash distance <= 5 and 5 at 6-8. They were not in the visual audit file (dup_audit.csv), so they have not been checked by eye yet: look at review\pp2020_pairs\pp2020_near_pairs_sheet.png and fill the verdict column in pp2020_near_pairs_FILL_verdict.csv.

**#18** Amendment date: written automatically to outputs_r15\pp2020_plan_amendment.json when stage G starts. Note: the original plan already had three seeds for A and L3, so the amendment adds seeds 42 and 1337 for L4 and L5 only - the v12 sentence should say so.

**#19** DECIDED: no Zenodo/OSF. Code, manifests and predictions go to GitHub; the paper gives the repository link.

**#20** Software: python 3.10.21, platform Windows-10-10.0.26200-SP0, numpy 1.23.5, pandas 2.0.3, sklearn 1.3.2, scipy 1.11.4, opencv 4.8.1, cpu Intel64 Family 6 Model 85 Stepping 4, GenuineIntel, tensorflow 2.10.1, keras 2.10.0, gpu Quadro RTX 6000, cuda 64_112, cudnn 64_8

**#21** Fig. 2 regenerated with broken lines and L3b / L5' -> outputs_r15\figures\fig2_ladder_regenerated.png.

**#22** Fig. 3 with L3 instead of A -> outputs_r15\figures\fig3_cassava_cm_L3_vs_L5.png; per-class recall and diseased-called-healthy rates -> analysis\diseased_called_healthy_s17.csv.

**#23/#24/#27** Venue: Prof. Habib decides. Supplement tables are written to outputs_r15\supplement\ (S6 extended, S8a, S14, S14b, S16).

**#25** DECIDED: keep the published-results table as it is in v12.

**#26** DECIDED: narrowed novelty claim approved; +-2-point margin kept.
