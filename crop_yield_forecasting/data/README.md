# Crop-Yield Data -- How to Obtain

The models use a FAOSTAT-based table joining crop yield with climate and input variables by country
and year. The raw files are **not redistributed here**; obtain them from the official sources below.

## Files the notebooks expect

| File | Contents | Source |
|---|---|---|
| `yield.csv` | FAOSTAT crop yield (Element = Yield, hg/ha) for Maize, Wheat, Rice paddy | FAOSTAT "Crops and livestock products" (QCL) |
| `rainfall.csv` | Average rainfall (mm/year) by country and year | World Bank Climate Change Knowledge Portal |
| `pesticides.csv` | Pesticide use (tonnes of active ingredients) by country and year | FAOSTAT "Pesticides Use" |
| `temp.csv` | Average temperature by country and year | Berkeley Earth / FAOSTAT temperature-change series |
| `yield_df.csv` | Pre-joined table (yield + rainfall + pesticides + avg_temp) | Produced by the join step; also available as the Kaggle "Crop Yield Prediction Dataset" |

## Fastest route

The pre-joined `yield_df.csv` matches the public **Kaggle "Crop Yield Prediction Dataset"**
(Patel), which bundles the four FAOSTAT/World Bank sources already merged on country and year. Search
Kaggle for "Crop Yield Prediction Dataset" and download it, or rebuild `yield_df.csv` from the
individual sources above.

## Official primary sources

- FAOSTAT: https://www.fao.org/faostat/en/#data (Yield under QCL; Pesticides under RP)
- World Bank rainfall: https://climateknowledgeportal.worldbank.org/download-data
- Berkeley Earth temperature: https://berkeleyearth.org/data/

## After downloading

Place the files in this `data/` folder (or any location) and update the `DATA_FILE` /
data-directory path in each notebook's configuration cell. The notebooks filter to Wheat, Maize, and
Rice (paddy) and construct lagged features and the per-country train/test split internally.
