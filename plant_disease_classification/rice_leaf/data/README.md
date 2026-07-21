# Rice Leaf Data -- How to Obtain

Uses the **UCI Rice Leaf Diseases** dataset: 120 images, 3 balanced classes (Bacterial leaf blight,
Brown spot, Leaf smut). Not redistributed here.

Source (UCI Machine Learning Repository, dataset 486):
- Page: https://archive.ics.uci.edu/dataset/486/rice+leaf+diseases
- Direct: https://archive.ics.uci.edu/static/public/486/rice+leaf+diseases.zip

After downloading, extract the three class folders and point the notebook's dataset path at them.
The notebooks apply Gaussian blur + CLAHE and cache preprocessed arrays (e.g. `rice_preprocessed.npz`)
locally. A full dataset overview is in `../../docs/Rice_Leaf_Dataset_Overview.md`.
