# Data for the crop-yield paper

The raw files are not redistributed here. All runs use the public Kaggle "Crop Yield Prediction Dataset" (FAO and World Bank data):
https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset

Put the five CSV files in one folder and set the data path in the configuration cell of each notebook in `../code/`.

## Files audited (SHA-256)

Check that your copy is the same table before comparing results:

| File | Rows (incl. header) | SHA-256 |
|---|---:|---|
| `yield_df.csv` | 28,243 | `3d47d3fdc35950b5333348c0d28dbe5534346237813dd1db9d4c26f2935d888b` |
| `yield.csv` | 56,718 | `ddd4855e82cc072433555c972fef6728a05b28f17651221aeb5aac9136ec358c` |
| `rainfall.csv` | 6,728 | `684df19bb1bdc27f389643758ad852f0cc247cb982bebf9cf4c0fb1e3797e4c4` |
| `pesticides.csv` | 4,350 | `913fa4d98285a18eb4893210340c585010d2756019d2c6a0120ec86b39e21fca` |
| `temp.csv` | 71,312 | `0635487775a8948dc6f8035750690dc1f6f988b7f2c15e113866e2c84df158ae` |
| Kaggle download (zip) | — | `3ab6c44ca3040571b82e082746822ac2afa0456254fd8fcab497a1bfc7143f11` |

## Known properties of the table

Measured by `../code/benchmark_audit.py` and the R3 audit stage (`../results/R3_revision/A_audit/audit_r3.json`):

- 28,242 rows but 13,130 distinct country–crop–year keys; the extra copies differ only in `avg_temp`.
- `temp.csv` has up to 52 records per country-year and starts in 1743.
- Rainfall is one value per country, repeated in every year.
- 2003 is missing for every series.

## Terms of use

The files are not ours to redistribute. See the Kaggle page and the FAOSTAT and World Bank terms of use.
