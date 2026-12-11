# Sales Forecasting and Demand Prediction

Forecasts daily unit sales and store transactions for a grocery chain, so a business can plan inventory, staffing and promotions.

Built on Kaggle's store-sales time series data (Corporación Favorita stores in Ecuador, 2013 to 2017).

**Live demo:** [Store Sales Forecasting on Hugging Face](https://huggingface.co/spaces/ibrahim-abd-elhady/store-sales-forecasting). Pick a store and product family and compare the forecast with actual sales.

## Results

| Model | Metric | Validation |
|---|---|---|
| LightGBM, unit sales | RMSLE | 0.276 |
| LightGBM, unit sales | R² | 0.966 |

## How it works

1. **Cleaning and EDA:** merges sales, stores, oil prices, holidays and events, and transactions; the EDA report is in `reports/`.
2. **External data:** `src/collecting_weather_data.py` geocodes the 22 store cities and pulls daily temperature and precipitation for 2013 to 2017.
3. **Feature engineering:** calendar features, holiday and event types, sales lags (1, 7, 14, 28 days) and rolling means (7, 14, 28 days) per store and product family.
4. **Models:** two LightGBM models, one for transactions and one for unit sales, which uses transactions as an input. Forecasts run recursively, one day at a time.
5. **Serving:** a Flask API (`POST /predict`) and a Streamlit app that takes a history CSV and a future plan CSV and returns forecasts.

## Repository layout

| Folder | Contents |
|---|---|
| `NoteBooks/` | Cleaning, EDA, feature engineering, baselines and tuning, final model |
| `deployment/` | Flask API, Streamlit app and trained models |
| `src/` | Weather data collection |
| `reports/` | EDA and feature engineering reports |
| `Data/` | Processed Parquet data |
| `demo/` | Precomputed forecasts behind the live demo, and the script that makes them |

## Run it

```bash
pip install -r requirements.txt
cd deployment
streamlit run deploy_stremlit.py   # web app
python deployment.py               # Flask API on port 5000
```

The EDA dashboard reads the cleaned data in `Data/`:

```bash
streamlit run NoteBooks/dashboard.py
```

## Tech stack

Python, pandas, NumPy, LightGBM, scikit-learn, Plotly, Streamlit, Flask, Parquet

## License

MIT. See [LICENSE](LICENSE).
