# Agricultural Machine Learning: Crop-Yield Forecasting and Plant-Disease Classification
> **July 2026 snapshot (git tag `july-2026`).** Kept for the record. The headline numbers below were obtained before the duplicate-row audit and without leakage-controlled splits; they are superseded by the two paper folders at the top of this repository.


Research code by **Kamal M. El Sadeek**. This repository collects two related lines of applied
machine-learning work in agriculture, each organized by task with one clearly identified
best-result notebook and an archive that preserves the experimental progression.

## The two research streams

| Stream | Task | Data type | Best headline result |
|---|---|---|---|
| [`crop_yield_forecasting/`](crop_yield_forecasting/) | Predict cereal yield per country and year | Tabular / time-series (FAOSTAT) | Wheat R2 0.956, Maize R2 0.966, Rice R2 0.940 |
| [`plant_disease_classification/`](plant_disease_classification/) | Classify leaf-disease images | Image classification (transfer learning) | Rice 100%, Apple 99.8%, Tomato 98.2% accuracy |

Each stream folder has its own README explaining the models, the experiment progression, and how
to obtain the datasets. **No raw datasets or trained model weights are included in this repository**
-- every dataset has a `data/README.md` with an authorized download route.

## Repository layout

```text
crop_yield_forecasting/
  README.md            models, progression, and results guide
  notebooks/
    best_result/       final comparison and strongest models
    archive/           earlier and superseded experiments
  results/             metric tables and per-model prediction CSVs
  data/README.md       how to obtain the FAOSTAT-based dataset

plant_disease_classification/
  README.md            shared method and cross-dataset results
  apple/ rice_leaf/ tomato/
    notebooks/         best_result and archive per crop
    results/           confusion matrices and comparison figures
    data/README.md     how to obtain each image dataset
  shared_utilities/    CBAM attention, Mixup, and distillation helpers

docs/                  dataset overviews and paper reference lists
```

## Evidence labels

- **Executed result** -- the metric is present in saved notebook output or a recorded results table.
- **Reported result** -- a value stated in a report whose executed notebook is not preserved here.

All headline numbers in this repository are executed results traceable to a notebook output cell or
a results CSV. See each stream's README for the exact source of every figure.

## Notes on reproducing

Several notebooks were developed on Google Colab and read their data from a
`/content/drive/MyDrive/...` path. Update that path to your local dataset location (documented in
each `data/README.md`) before running. Package versions vary by notebook; each pipeline installs its
own requirements in its first cells.
