# ☀️ Solar Power Generation and Regional Irradiance Estimator

A machine learning app that estimates hourly solar irradiance for **Ahmedabad, Bengaluru and Mumbai**, and gives a rough estimate of rooftop solar savings.

## Features
| Tab | What it does |
|---|---|
| Daily predictor | Compares predicted and actual irradiance for a chosen date |
| Rooftop savings | Estimates yearly energy, savings and simple payback |
| Batch CSV | Predicts irradiance for an uploaded hourly file |
| Model insights | Shows validation and test scores |

📂Kaggle Dataset Details & Local Setup Structure
Datasets Used
| Dataset | Source | Description |
|---|---|---|
| Ahmedabad solar irradiance.csv | Kaggle |The datasets focuses on the Solar irradiance in the Ahmedabad region obtained via NASA POWER API |
| Bengluru solar irradiance.csv | Kaggle | The datasets focuses on the Solar irradiance in the Bengluru region obtained via NASA POWER API |
| Mumbai Solar irradiance.csv | Kaggle | The datasets focuses on the Solar irradiance in the Mumbai region obtained via NASA POWER API |

## Model
- **Type:** residual neural network (ResMLP) built in PyTorch, with 3 residual blocks of width 384
- **Inputs:** 32 features covering time, solar zenith angle, weather, earlier weather values and 24-hour averages
- **Target:** `ALLSKY_SFC_SW_DWN` (surface solar irradiance)
- **Split:** 70% training, 15% validation and 15% test, in time order for each city

## Results
| Data | R² | RMSE (W/m²) |
|---|---|---|
| Validation | 0.974 | 56.43 |
| Test (all cities) | 0.922 | 73.67 |
| Test: Ahmedabad | 0.939 | 71.61 |
| Test: Bengaluru | 0.907 | 79.24 |
| Test: Mumbai | 0.914 | 69.81 |

## Tech stack
Python, PyTorch, pandas, NumPy, scikit-learn (training), Plotly, Streamlit, Google Colab
| Layer | Technology |
|---|---|
| Programming | Python |
| Modelling | PyTorch  |
| Preprocessing | pandas  |
| Calculations | NumPy |
| Evaluation | scikit-learn |
|  Visualisation | Plotly |
| Interface | Streamlit |
| Training | Google Colab |

## Project structure
    app.py              Streamlit app
    requirements.txt    Packages needed to run the app
    models/             Trained model
    data/               Hourly data for the three cities
    notebooks/          Training notebook

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
- Covers three cities only.
- Predicts irradiance, not measured panel output.
- Savings use assumed prices and performance ratio, which you can change in the app.

## Team
| Member | Role |
|---|---|
| Name 1 | Data analysis |
| Name 2 | Model training |
| Name 3 | App and deployment |


| Member 1 | Sourabh Choudhary |

| Member 2 | Shreas Shivam |

| Member 3 | Somya Singh |
