
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

from src.forecast import forecast_energy
from utils.carbon import calculate_carbon, calculate_solar_savings
from utils.recommendations import get_recommendations


BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "energy_data.csv"
CSS_PATH = BASE / "assets" / "style.css"

st.set_page_config(
    page_title="EcoWatt AI",
    page_icon="🌱",
    layout="wide"
)

if CSS_PATH.exists():
    st.markdown(
        f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )

st.markdown(
    '<div class="main-title">🌱 EcoWatt AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Energy Forecasting & Sustainability Intelligence</div>',
    unsafe_allow_html=True
)

if not DATA_PATH.exists():
    st.error("Dataset missing. Run python data/generate_data.py")
    st.stop()

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

st.sidebar.title("🌿 EcoWatt Navigation")

page = st.sidebar.radio(
    "Explore",
    [
        "Dashboard",
        "AI Forecast",
        "Energy Analytics",
        "Carbon Tracker",
        "Green Insights",
        "Energy Simulator",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("EcoWatt AI | Sustainable Technology")


# DASHBOARD
if page == "Dashboard":

    st.header("Energy Intelligence Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    total = df["consumption_kwh"].sum()
    solar = df["solar_generation_kwh"].sum()
    grid = df["grid_import_kwh"].sum()
    average = df["consumption_kwh"].mean()

    c1.metric("Total Consumption", f"{total:,.0f} kWh")
    c2.metric("Solar Generation", f"{solar:,.0f} kWh")
    c3.metric("Grid Import", f"{grid:,.0f} kWh")
    c4.metric("Average Usage", f"{average:.2f} kWh")

    st.subheader("Electricity Consumption Trend")

    daily = (
        df.set_index("timestamp")
        .resample("D")["consumption_kwh"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        daily,
        x="timestamp",
        y="consumption_kwh",
        title="Daily Energy Consumption",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)

    with left:
        solar_fig = px.area(
            df.tail(168),
            x="timestamp",
            y="solar_generation_kwh",
            title="Recent Solar Generation",
            color_discrete_sequence=["#16a34a"]
        )
        st.plotly_chart(solar_fig, use_container_width=True)

    with right:
        hourly = df.groupby("hour")[
            "consumption_kwh"
        ].mean().reset_index()

        hourly_fig = px.bar(
            hourly,
            x="hour",
            y="consumption_kwh",
            title="Average Hourly Consumption",
            color="consumption_kwh",
            color_continuous_scale="Greens"
        )
        st.plotly_chart(hourly_fig, use_container_width=True)


# AI FORECAST
elif page == "AI Forecast":

    st.header("🤖 AI Energy Forecast")

    if not (BASE / "models" / "energy_lstm.pth").exists():
        st.warning("Train the model first: python -m src.train")
        st.stop()

    horizon = st.slider(
        "Forecast horizon (hours)",
        min_value=6,
        max_value=72,
        value=24,
        step=6
    )

    if st.button("Generate AI Forecast"):

        with st.spinner("Generating predictions..."):
            prediction = forecast_energy(horizon)

        st.session_state["forecast"] = prediction

    if "forecast" in st.session_state:

        prediction = st.session_state["forecast"]

        total_forecast = prediction["predicted_kwh"].sum()

        a, b, c = st.columns(3)

        a.metric(
            "Forecast Energy",
            f"{total_forecast:.2f} kWh"
        )

        b.metric(
            "Average Hourly Demand",
            f"{prediction['predicted_kwh'].mean():.2f} kWh"
        )

        c.metric(
            "Peak Forecast",
            f"{prediction['predicted_kwh'].max():.2f} kWh"
        )

        fig = px.line(
            prediction,
            x="timestamp",
            y="predicted_kwh",
            markers=True,
            title="Future Electricity Demand",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Forecast CSV",
            prediction.to_csv(index=False),
            file_name="energy_forecast.csv",
            mime="text/csv"
        )


# ENERGY ANALYTICS
elif page == "Energy Analytics":

    st.header("📊 Energy Analytics")

    start = st.date_input(
        "Start date",
        value=df["timestamp"].min().date()
    )

    end = st.date_input(
        "End date",
        value=df["timestamp"].max().date()
    )

    if start > end:
        st.error("Start date must be before end date.")
        st.stop()

    filtered = df[
        (df["timestamp"].dt.date >= start)
        & (df["timestamp"].dt.date <= end)
    ]

    if filtered.empty:
        st.warning("No records in this date range.")
        st.stop()

    hourly = filtered.groupby("hour")[
        "consumption_kwh"
    ].mean().reset_index()

    fig = px.bar(
        hourly,
        x="hour",
        y="consumption_kwh",
        title="Hourly Consumption Profile",
        color="consumption_kwh",
        color_continuous_scale="Greens"
    )

    st.plotly_chart(fig, use_container_width=True)

    weekday = filtered.groupby("day_of_week")[
        "consumption_kwh"
    ].mean().reset_index()

    fig2 = px.bar(
        weekday,
        x="day_of_week",
        y="consumption_kwh",
        title="Consumption by Day of Week"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(filtered.tail(100), use_container_width=True)


# CARBON TRACKER
elif page == "Carbon Tracker":

    st.header("🌍 Carbon Footprint Tracker")

    grid = df["grid_import_kwh"].sum()
    solar = df["solar_generation_kwh"].sum()

    emissions = calculate_carbon(grid)
    savings = calculate_solar_savings(solar)

    c1, c2, c3 = st.columns(3)

    c1.metric("Estimated Grid Emissions", f"{emissions:,.2f} kg CO₂")
    c2.metric("Illustrative Solar Benefit", f"{savings:,.2f} kg CO₂")
    c3.metric("Solar Generation", f"{solar:,.2f} kWh")

    st.info(
        "Emissions use an illustrative 0.70 kg CO₂/kWh factor. "
        "Solar benefit assumes solar electricity displaces grid electricity. "
        "These are estimates, not measured carbon reductions."
    )

    fig = px.pie(
        names=["Grid Import", "Solar Generation"],
        values=[grid, solar],
        title="Energy Supply Composition"
    )

    st.plotly_chart(fig, use_container_width=True)


# GREEN INSIGHTS
elif page == "Green Insights":

    st.header("🌱 Green Energy Recommendations")

    average = df["consumption_kwh"].mean()
    peak = df["consumption_kwh"].max()
    solar = df["solar_generation_kwh"].mean()

    recommendations = get_recommendations(
        average,
        peak,
        solar
    )

    for i, recommendation in enumerate(recommendations, 1):
        st.success(f"{i}. {recommendation}")

    st.subheader("Energy Profile")

    st.write("Average consumption:", round(average, 2), "kWh")
    st.write("Peak consumption:", round(peak, 2), "kWh")
    st.write("Average solar generation:", round(solar, 2), "kWh")


# ENERGY SIMULATOR
elif page == "Energy Simulator":

    st.header("⚡ Energy Saving Simulator")

    consumption = st.slider(
        "Current daily electricity consumption (kWh)",
        10, 1000, 200
    )

    reduction = st.slider(
        "Hypothetical reduction (%)",
        0, 50, 10
    )

    emission_factor = 0.70

    new_consumption = consumption * (1 - reduction / 100)
    energy_saved = consumption - new_consumption

    st.metric(
        "Hypothetical Daily Energy Savings",
        f"{energy_saved:.2f} kWh"
    )

    st.metric(
        "Estimated Daily CO₂ Avoided",
        f"{energy_saved * emission_factor:.2f} kg"
    )

    st.metric(
        "New Daily Consumption",
        f"{new_consumption:.2f} kWh"
    )

    st.caption(
        "Scenario estimate only. Assumes the reduction displaces "
        "grid electricity at the illustrative emissions factor."
    )


# ABOUT
elif page == "About Project":

    st.header("About EcoWatt AI")

    st.markdown("""
    ### Project Mission

    EcoWatt AI demonstrates how artificial intelligence
    can support energy awareness and demand forecasting.

    ### Technology

    - Python
    - PyTorch LSTM
    - Pandas and NumPy
    - Plotly
    - Streamlit

    ### Dataset

    Locally generated synthetic hourly electricity data.

    ### Disclaimer

    This is an educational forecasting prototype.
    Forecasts and simulated environmental estimates
    are not verified operational measurements.
    """)
