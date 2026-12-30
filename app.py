"""Solar irradiance and rooftop savings app. Run: streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn

ROOT = Path(__file__).parent
TARGET = "ALLSKY_SFC_SW_DWN"
# Order matters: it matches city_code 0, 1, 2 used in training.
CITIES = {
    "Ahmedabad": "Ahmedabad solar irradiance.csv",
    "Bengaluru": "Bengluru solar irradiance.csv",
    "Mumbai": "Mumbai Solar irradiance.csv",
}


class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        layers = []
        for _ in range(2):
            layers += [nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.15), nn.Linear(dim, dim)]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.block(x)


class SolarResMLP(nn.Module):
    def __init__(self, in_dim, hidden=384):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(3)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h).squeeze(-1)


@st.cache_resource
def load_model():
    # weights_only=False is needed for this file; only load checkpoints you trust.
    ckpt = torch.load(ROOT / "models" / "best_solar_resmlp.pt",
                      map_location="cpu", weights_only=False)
    model = SolarResMLP(ckpt["in_dim"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def build_features(raw, city_code):
    """Same steps as the training notebook. Rows must be hourly for one city."""
    g = raw.sort_values(["YEAR", "MO", "DY", "HR"]).reset_index(drop=True)
    g["city_code"] = city_code
    for name, col, period in [("hr", "HR", 24), ("mo", "MO", 12)]:
        g[f"{name}_sin"] = np.sin(2 * np.pi * g[col] / period)
        g[f"{name}_cos"] = np.cos(2 * np.pi * g[col] / period)
    sza = g["SZA"].replace(-999.0, np.nan)
    g["cos_sza_pos"] = np.clip(np.cos(np.deg2rad(sza)), 0, 1)
    g["day_mask"] = (sza < 90).astype(float)
    for met in ["T2M", "PS", "PSC", "WSC", "PRECTOTCORR"]:
        if met in g:
            s = g[met].replace(-999.0, np.nan)
            g[met] = s
            g[f"{met}_lag1"] = s.shift(1)
            g[f"{met}_lag24"] = s.shift(24)
            g[f"{met}_roll24_mean"] = s.rolling(24, min_periods=1).mean()
    return g


def predict(raw, city_code):
    model, ckpt = load_model()
    g = build_features(raw, city_code)
    x = g.reindex(columns=ckpt["features"]).fillna(ckpt["medians"]).to_numpy(np.float32)
    x = ((x - ckpt["scaler_center"]) / ckpt["scaler_scale"]).astype(np.float32)
    with torch.no_grad():
        y = model(torch.from_numpy(x)).numpy() * ckpt["y_std"] + ckpt["y_mean"]
    g["predicted"] = np.where(g["day_mask"] > 0.5, np.clip(y, 0, None), 0.0)
    return g


@st.cache_data
def load_city(city):
    raw = pd.read_csv(ROOT / "data" / CITIES[city])
    raw = raw[raw[TARGET] >= -100]
    g = predict(raw, list(CITIES).index(city))
    g["date"] = pd.to_datetime(dict(year=g.YEAR, month=g.MO, day=g.DY))
    return g


st.set_page_config(page_title="Solar estimator", layout="wide")
st.title("Solar power and irradiance estimator")
city = st.sidebar.selectbox("City", list(CITIES))
data = load_city(city)

daily, roi, batch, insights = st.tabs(
    ["Daily predictor", "Rooftop savings", "Batch CSV", "Model insights"])

with daily:
    first, last = data.date.min().date(), data.date.max().date()
    date = st.date_input("Date", last, min_value=first, max_value=last)
    day = data[data.date.dt.date == date]
    chart = day.rename(columns={TARGET: "Actual", "predicted": "Predicted"})
    st.plotly_chart(px.line(chart, x="HR", y=["Actual", "Predicted"],
                            labels={"HR": "Hour", "value": "W/m²", "variable": ""}))
    st.caption("Past data only. Some of these dates were used to train the model.")

with roi:
    # Average daily kWh/m2 equals peak sun hours.
    sun = data[TARGET].mean() * 24 / 1000
    st.metric(f"Average peak sun hours in {city}", f"{sun:.2f} per day")
    st.caption("From the dataset. Price and performance values are assumptions.")
    size = st.number_input("System size (kW)", 1.0, 100.0, 3.0)
    ratio = st.slider("Performance ratio", 0.5, 0.9, 0.75)
    tariff = st.number_input("Electricity tariff (₹/kWh)", 1.0, 20.0, 7.0)
    cost = st.number_input("Installed cost per kW (₹)", 10000, 200000, 55000, step=1000)
    energy = size * sun * 365 * ratio
    a, b, c = st.columns(3)
    a.metric("Yearly energy", f"{energy:,.0f} kWh")
    b.metric("Yearly savings", f"₹{energy * tariff:,.0f}")
    c.metric("Simple payback", f"{size * cost / (energy * tariff):.1f} years")

with batch:
    needed = ["YEAR", "MO", "DY", "HR", "SZA", "T2M", "PS", "PRECTOTCORR"]
    st.write(f"Upload hourly data for {city}, with no gaps. Columns: " + ", ".join(needed))
    st.caption("PSC and WSC are optional. Include at least 24 earlier hours for best results.")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        raw = pd.read_csv(file)
        missing = [c for c in needed if c not in raw]
        if missing:
            st.error("Add these missing columns: " + ", ".join(missing))
        else:
            out = predict(raw, list(CITIES).index(city))[["YEAR", "MO", "DY", "HR", "predicted"]]
            st.dataframe(out)
            st.download_button("Download predictions", out.to_csv(index=False),
                               "predictions.csv", "text/csv")

with insights:
    st.write("Residual neural network (ResMLP) with 32 inputs, split by time in each city.")
    st.table(pd.DataFrame({
        "Set": ["Validation", "Test", "Test: Ahmedabad", "Test: Bengaluru", "Test: Mumbai"],
        "R²": [0.974, 0.922, 0.939, 0.907, 0.914],
        "RMSE (W/m²)": [56.43, 73.67, 71.61, 79.24, 69.81],
    }))
