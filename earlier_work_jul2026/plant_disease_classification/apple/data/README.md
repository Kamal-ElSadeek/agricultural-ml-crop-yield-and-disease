# Apple Data -- How to Obtain

Uses the **apple** classes of the PlantVillage dataset (Apple scab, Apple black rot,
Cedar apple rust, healthy). Not redistributed here.

Sources:
- PlantVillage on Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease
- Original repository (spMohanty): https://github.com/spMohanty/PlantVillage-Dataset

After downloading, keep only the four `Apple___*` class folders and point the notebook's
`apple_disease_data` path at them. The notebook extracts backbone features into a local cache the
first time it runs.
