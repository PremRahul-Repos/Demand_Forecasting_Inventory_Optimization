# Demand Forecasting & Inventory Optimization

A retail demand forecasting and inventory planning project using the M5 forecasting dataset. The project explores sales patterns, builds and evaluates forecasting models, and estimates inventory replenishment needs through an interactive Streamlit dashboard.

## Project Overview

The project follows a demand forecasting workflow:

- Explore and prepare historical retail sales data
- Analyze demand patterns across products and stores
- Build and compare forecasting models
- Evaluate forecasts using time-based validation
- Estimate safety stock and reorder points
- Explore demand and replenishment recommendations in a Streamlit dashboard
- Upload sales and stock data to calculate demand-based reorder estimates

## Dataset

This project uses the M5 Forecasting dataset.

The original dataset is not included in this repository because of its size. Download it from the [M5 Forecasting competition on Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).

Place the required source files in the project's `raw` folder before running the notebooks. The notebooks may require the dataset files to be in the expected locations.

## Project Structure

```text
Demand-Forecasting-Inventory-Optimization/
│
├── app.py
├── Data_Exploration.ipynb
├── Demand_Analysis.ipynb
├── Demand Forecasting Models.ipynb
├── Multi_Series_Forecasting.ipynb
├── Inventory_Optimization.ipynb
├── requirements.txt
├── README.md
├── sample_m5_style_reorder_test.csv
└── processed/
```

## Notebooks

1. **Data Exploration** — initial inspection and understanding of the datasets
2. **Demand Analysis** — analysis of demand patterns and selected product-store series
3. **Demand Forecasting Models** — forecasting experiments for a selected series
4. **Multi-Series Forecasting** — forecasting and comparison across selected product-store series
5. **Inventory Optimization** — safety stock and reorder point estimates based on forecast demand and validation errors

## Forecasting Results

The initial multi-series evaluation produced the following mean WAPE results:

| Approach | Mean WAPE |
|---|---:|
| Recursive Random Forest | 22.73% |
| Moving-average baseline | 23.95% |

The Random Forest performed better on 2 of the 5 selected series. Results are reported for the selected series and validation period; they should not be interpreted as performance across every product in the full M5 dataset.

## Streamlit Dashboard

The dashboard includes:

- Overview of selected product-store series
- Forecast analysis
- Model comparison
- Inventory optimization estimates
- Demand and replenishment information
- Upload Stock File tab for CSV or Excel data

The upload feature estimates target stock and suggested order quantities using the uploaded demand and stock information. These are planning estimates and do not account for all real-world purchasing constraints.

## Test the Upload Feature

A small sample CSV is included to test the dashboard's upload workflow:

[Download sample CSV](sample_m5_style_reorder_test.csv)

Upload the file in the **Upload Stock File** tab and map the product, date, units sold, and current stock columns.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

From the project directory, run:

```bash
streamlit run app.py
```

## Dashboard Screenshots

### Dashboard Overview
--

### Forecast Analysis
--

### Model Comparison
--

### Inventory Optimization
--

### Upload & Reorder Recommendations
--


## Notes

- The original M5 dataset is not included in this repository.
- Forecasting and inventory results depend on the selected products, stores, and validation period.
- Reorder estimates are illustrative and should be reviewed before being used for actual purchasing decisions.
