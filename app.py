
import streamlit as st
import pandas as pd
import joblib

# ----------------------------------
# 1. Streamlit Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="Car Price Calculator",
    page_icon="🚗",
    layout="centered"
)

# ----------------------------------
# 2. Load Saved ML Artifacts
# ----------------------------------

@st.cache_resource(show_spinner="Loading, please wait...")
def load_artifacts():
    model = joblib.load("artifacts/app_model.pkl")
    scaler = joblib.load("artifacts/app_scaler.pkl")
    features = joblib.load("artifacts/app_feature_columns.pkl")
    options = joblib.load("artifacts/category_options.pkl")
    typical = joblib.load("artifacts/typical_values.pkl")
    price_info = joblib.load("artifacts/price_info.pkl")

    return model, scaler, features, options, typical, price_info

model, scaler, feature_columns, options, typical, price_info = load_artifacts()

# ----------------------------------
# 3. Simple Names for the Customer
# ----------------------------------

make_names = {
    "alfa-romero": "Alfa Romeo",
    "bmw": "BMW",
    "mercedes-benz": "Mercedes-Benz",
    "peugot": "Peugeot"
}

body_names = {
    "convertible": "Convertible (open roof)",
    "hardtop": "Hardtop",
    "hatchback": "Hatchback",
    "sedan": "Sedan",
    "wagon": "Station wagon"
}

wheel_names = {
    "fwd": "Front wheels",
    "rwd": "Rear wheels",
    "4wd": "All four wheels"
}

def show_make(make):
    return make_names.get(make, make.title())

st.title("🚗 Car Price Calculator")

st.write("Answer a few simple questions about the car and get an estimated price.")

st.info("Prices are for cars from 1985, in US dollars of that time.")

# ----------------------------------
# 4. Car Input Form
# ----------------------------------

st.subheader("Step 1: Choose the car")

make = st.selectbox(
    "Which company made the car?",
    options["make"],
    index=options["make"].index("toyota"),
    format_func=show_make
)

# Most common values of the selected company, used to fill the form
car = typical.loc[make]

st.subheader("Step 2: Tell us about the car")

st.write(
    f"We have filled in the usual values for {show_make(make)}. "
    "Change only what you know."
)

with st.form("prediction_form"):

    body_style = st.selectbox(
        "What type of car is it?",
        options["body_style"],
        index=options["body_style"].index(car["body_style"]),
        format_func=body_names.get
    )

    engine_litres = st.number_input(
        "Engine size (in litres)",
        min_value=1.0,
        max_value=5.0,
        value=round(car["engine_size"] / 61.02, 1),
        step=0.1,
        format="%.1f",
        help="Written in the car papers, for example 1.6 L or 2.0 L"
    )

    horsepower = st.number_input(
        "Engine power (in horsepower)",
        min_value=50,
        max_value=185,
        value=int(car["horsepower"]),
        help="Written in the car papers as HP or BHP. More horsepower means a more powerful car"
    )

    highway_mpg = st.number_input(
        "Mileage on highway (miles per gallon)",
        min_value=15,
        max_value=50,
        value=int(car["highway_mpg"]),
        help="How far the car goes on one gallon of fuel. 10 km per litre is about 24 miles per gallon"
    )

    drive_wheels = st.selectbox(
        "Which wheels get the engine power?",
        options["drive_wheels"],
        index=options["drive_wheels"].index(car["drive_wheels"]),
        format_func=wheel_names.get,
        help="If you are not sure, keep the selected answer"
    )

    turbo = st.radio(
        "Does the car have a turbo engine?",
        ["No", "Yes"],
        horizontal=True,
        help="If you are not sure, keep No"
    )

    submit = st.form_submit_button("Get Car Price", type="primary")

# ----------------------------------
# 5. Prediction
# ----------------------------------

if submit:

    # Create new car dataframe
    new_car = pd.DataFrame([{

        "aspiration": 0 if turbo == "No" else 1,
        "engine_size": engine_litres * 61.02,   # 1 litre = 61.02 cubic inches
        "horsepower": horsepower,
        "highway_mpg": highway_mpg,
        f"make_{make}": 1,
        f"body_style_{body_style}": 1,
        f"drive_wheels_{drive_wheels}": 1

    }])

    # Ensure exact training feature order, other one hot columns are 0
    new_car = new_car.reindex(columns=feature_columns, fill_value=0)

    # Apply previously fitted scaler
    scaled_car = scaler.transform(new_car)

    # Generate prediction
    prediction = model.predict(scaled_car)[0]

    st.divider()

    st.subheader("Estimated Price")

    # Price is outside the prices in the dataset
    if prediction < price_info["min_price"] or prediction > price_info["max_price"]:

        st.warning(
            "We could not find a good price for this car, because "
            "we have not seen cars like this. Please check your answers."
        )

    else:

        low = prediction - price_info["error"]
        high = prediction + price_info["error"]

        st.metric(
            label=f"{show_make(make)}, {body_names[body_style]}",
            value=f"${prediction:,.0f}"
        )

        st.write(f"The real price can be around {low:,.0f} to {high:,.0f} dollars.")

        st.caption(
            f"Our estimates are wrong by about {price_info['error']:,.0f} dollars on average, "
            "so please use this only as a guide."
        )
