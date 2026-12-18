
import streamlit as st
import pandas as pd
import numpy as np
import cloudpickle
import gzip
import json
from pathlib import Path

# Configure the application
st.set_page_config(
    page_title="Bento Motors | Vehicle Valuation",
    page_icon="🚘",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Cache deployment artefacts to avoid repeated loading
@st.cache_resource
def load_model():
    with gzip.open(
        BASE_DIR / "vehicle_price_model.pkl.gz", "rb"
    ) as file:
        return cloudpickle.load(file)

@st.cache_data
def load_metadata():
    with open(BASE_DIR / "vehicle_metadata.json") as file:
        return json.load(file)

model = load_model()
metadata = load_metadata()
categories = metadata["categories"]

# Application introduction
st.title("Bento Motors")
st.subheader("Intelligent Vehicle Valuation")

st.write(
    "Estimate advertised vehicle prices using a trained "
    "machine learning model."
)

st.info(
    "This model reflects historical vehicle market data "
    "and does not provide live market valuations."
)

st.divider()

# Collect vehicle specifications
st.header("Vehicle Specifications")

left, right = st.columns(2)

with left:

    make = st.selectbox(
        "Manufacturer",
        categories["standard_make"]
    )

    available_models = metadata["make_model_mapping"].get(
        make, []
    )

    vehicle_model = st.selectbox(
        "Model",
        available_models + ["Other / Unlisted"]
    )

    if vehicle_model == "Other / Unlisted":
        vehicle_model = st.text_input("Enter vehicle model")

    condition = st.selectbox(
        "Vehicle condition",
        categories["vehicle_condition"]
    )

    registration_year = st.number_input(
        "Registration year",
        min_value=1900,
        max_value=metadata["reference_year"],
        value=2017,
        step=1
    )

    mileage = st.number_input(
        "Mileage (miles)",
        min_value=0,
        value=35000,
        step=1000
    )

with right:

    body_type = st.selectbox(
        "Body type",
        categories["body_type"]
    )

    fuel_type = st.selectbox(
        "Fuel type",
        categories["fuel_type"]
    )

    colour = st.selectbox(
        "Colour",
        categories["standard_colour"]
    )

    crossover = st.selectbox(
        "Crossover car and van classification",
        categories["crossover_car_and_van"]
    )

st.divider()

# Generate predictions using the complete fitted pipeline
if st.button(
    "Estimate Vehicle Price",
    type="primary",
    use_container_width=True
):

    if not vehicle_model.strip():
        st.error("Please enter a vehicle model.")
        st.stop()

    vehicle = pd.DataFrame([{
        "standard_make": make,
        "standard_model": vehicle_model,
        "vehicle_condition": condition,
        "year_of_registration": registration_year,
        "mileage": mileage,
        "body_type": body_type,
        "fuel_type": fuel_type,
        "standard_colour": colour,
        "crossover_car_and_van": crossover,
        "reg_code": np.nan
    }])

    vehicle = vehicle.reindex(
        columns=metadata["input_columns"]
    )

    prediction = float(model.predict(vehicle)[0])

    # Retrieve training coverage for the selected vehicle
    identity = f"{make} | {vehicle_model}"

    model_count = metadata["make_model_counts"].get(
        identity, 0
    )

    make_count = metadata["make_counts"].get(
        make, 0
    )

    st.header("Valuation Results")

    first, second, third = st.columns(3)

    first.metric(
        "Estimated Advertised Price",
        f"£{prediction:,.0f}"
    )

    second.metric(
        "Manufacturer Observations",
        make_count
    )

    third.metric(
        "Make–Model Observations",
        model_count
    )

    # Communicate limitations associated with training coverage
    if model_count == 0:
        st.error(
            "Unseen vehicle model. This vehicle was not "
            "represented during model training. "
            "Manual valuation is strongly recommended."
        )

    elif model_count < 5:
        st.warning(
            "Limited training representation. "
            "The estimated price should be reviewed "
            "by a vehicle valuation specialist."
        )

    else:
        st.info(
            "This vehicle model was represented during training. "
            "Representation alone does not guarantee accuracy."
        )

    st.caption(
        "Training coverage is a reliability indicator, "
        "not a statistical confidence interval."
    )

# Communicate model performance and limitations
st.divider()

with st.expander("Model Performance and Methodology"):

    st.write(
        "Random Forest regression with hybrid categorical "
        "encoding and logarithmic target transformation."
    )

    a, b, c, d = st.columns(4)

    a.metric("Test MAE", "£3,271")
    b.metric("Test RMSE", "£22,189")
    c.metric("Test R²", "0.408")
    d.metric("Test RMSLE", "0.247")

    st.write(
        "The model demonstrates competitive predictive "
        "performance but remains sensitive to unusual "
        "and high-value specialist vehicles."
    )

    st.caption(
        "Performance was evaluated on the assessment test "
        "partition, which was reused during model development."
    )

with st.expander("Responsible AI and Limitations"):

    st.markdown("""
    - Predictions are estimates of advertised prices,
      not guaranteed sale prices.
    - Rare and unseen vehicles may be substantially undervalued.
    - Vehicle history, mechanical condition, optional equipment
      and current market demand are not fully represented.
    - Historical training data may not reflect current prices.
    - Human oversight is recommended before making
      commercial pricing decisions.
    """)

st.divider()

st.caption(
    "Bento Motors | Machine Learning Vehicle Valuation | "
    "Academic Deployment Prototype"
)
