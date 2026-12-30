# Automobile Price Prediction

Predicting the price of a car from its specifications using Linear Regression, with a simple Streamlit app where anyone can enter the car details and get an estimated price.

![App](images/app_form.png)

## Problem Statement

A car company wants to predict the price of cars based on their specifications like engine size, horsepower, body style, mileage and make. This helps to fix the right price for a car and to understand which features increase the price.

**Target variable:** `price` (in US dollars, 1985 cars)

## Dataset

[UCI Automobile dataset](https://archive.ics.uci.edu/dataset/10/automobile) with 205 cars and 26 columns. The files are in the `automobile` folder. Missing values are given as `?`.

## Steps

1. Exploratory data analysis (histograms, boxplots, correlation heatmap)
2. Handling missing values (mean, median and mode)
3. Removing outliers using the IQR method
4. Checking multicollinearity using VIF
5. Hypothesis testing for categorical features (t-test and ANOVA)
6. Label encoding and one hot encoding
7. Train test split and feature scaling
8. Linear Regression model and evaluation
9. A smaller model for the app, using only the details a customer can answer
10. Streamlit app

## Results

| Model | Test R2 | Test MAE | Cross validation MAE |
|---|---|---|---|
| All features | 0.886 | $1,755 | $1,715 |
| App model (easy questions only) | 0.877 | $1,660 | $1,817 |

![Actual vs Predicted](images/actual_vs_predicted.png)

## How to Run

You need Python 3.11 or above.

**1. Clone the repo**

```
git clone https://github.com/aadharsh2003/automobile-price-prediction.git
cd automobile-price-prediction
```

**2. Install the libraries**

```
pip install -r requirements.txt
```

**3. Run the app**

```
python -m streamlit run app.py
```

It opens at `http://localhost:8501`. The trained model is already saved in the `artifacts` folder, so the notebook does not have to be run first.

**4. Open the notebook (optional)**

```
python -m notebook Automobile_price_prediction.ipynb
```

If the app is already running, stop it before running all the cells, because the notebook also starts the app on port 8501.

## Using the App

Choose the company that made the car. The usual values for that company are filled in, so change only the details you know and click **Get Car Price**.

![Result](images/app_result.png)

## Project Structure

```
├── Automobile_price_prediction.ipynb   # full analysis and model training
├── app.py                              # Streamlit app
├── Preprocessed_automobile_data.csv    # cleaned data used for training
├── requirements.txt                    # libraries
├── artifacts/                          # saved models and scalers
├── automobile/                         # original dataset
└── images/                             # images for this README
```

## Limitations

- The data is from 1985, so the prices are not for today's cars.
- The dataset is small (185 cars after cleaning), so the model overfits a little.
- Very costly cars are harder to predict.
- Chevrolet is not in the app because the training data had no Chevrolet cars.

## Credits

Schlimmer, J. (1985). Automobile [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5B01C. Licensed under CC BY 4.0.
