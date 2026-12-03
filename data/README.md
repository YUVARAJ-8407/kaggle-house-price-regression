# Dataset Directory (`data/`)

Place the Kaggle **House Prices: Advanced Regression Techniques** dataset files directly inside this folder:

- `data/train.csv` — Training dataset containing house features and the target column `SalePrice`
- `data/test.csv` — Test dataset containing house features (and `Id`) for generating `outputs/submission.csv`

## Current Status

> **Notice:** No existing CSV files were found when the workspace was initialized, so a **realistic synthetic housing dataset** (`data/train.csv` and `data/test.csv`) matching standard Kaggle House Prices schema and realistic property price relationships was generated automatically so the entire pipeline and Streamlit UI run end-to-end immediately.
>
> To switch to the real Kaggle dataset at any time, simply replace `data/train.csv` and `data/test.csv` with your downloaded Kaggle CSVs and re-run:
> ```bash
> .venv/Scripts/python.exe src/eda.py
> .venv/Scripts/python.exe src/train.py
> .venv/Scripts/python.exe src/evaluate.py
> .venv/Scripts/python.exe src/predict.py
> ```

