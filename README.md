### \# Retail Pricing Decision Engine

###### 

###### End-to-end machine learning system for pricing optimization using demand forecasting, elasticity modeling, and scenario simulation.

###### 

###### \## Features

###### \- Demand forecasting (ML)

###### \- Price elasticity modeling

###### \- Scenario simulation (what-if analysis)

###### \- Price optimization

###### \- Streamlit dashboard

###### 

###### \## Tech Stack

###### Python, Pandas, Scikit-learn, Streamlit

###### 

###### \## Run

###### ```bash

###### pip install -r requirements.txt

###### python main.py

###### streamlit run app/app.py

###### 

###### 

# Retail Pricing Decision Engine

An end-to-end pricing data science project built to match a modern retail Pricing Data Scientist role. It includes:

* synthetic retail pricing dataset
* feature engineering pipeline
* demand forecasting model
* price elasticity estimation
* scenario simulation engine
* price optimization logic
* Streamlit dashboard for business users

This project is aligned to pricing, forecasting, promotion, simulation, and optimization requirements from the uploaded role description. The role emphasizes predictive and prescriptive pricing models, elasticity, scenario analysis, and interpretable business recommendations. fileciteturn0file0

## Project structure

```text
pricing-decision-engine/
│
├── data/
│   ├── raw/pricing\\\_data.csv
│   └── processed/
├── src/
│   ├── \\\_\\\_init\\\_\\\_.py
│   ├── config.py
│   ├── data\\\_prep.py
│   ├── features.py
│   ├── train\\\_model.py
│   ├── elasticity.py
│   ├── optimize\\\_price.py
│   ├── simulate.py
│   └── evaluate.py
├── app/
│   └── app.py
├── outputs/
│   ├── models/
│   ├── figures/
│   └── results/
├── main.py
├── requirements.txt
└── README.md
```

## Business problem

Retail pricing teams need to answer:

* How sensitive is demand to price changes?
* What happens to revenue and margin if price changes by 3%, 5%, or 10%?
* How should we react if a competitor drops price?
* Which price point maximizes revenue or margin under realistic constraints?

## Dataset

The included synthetic dataset contains daily observations by product across multiple regions and store formats with:

* product and category
* price and competitor price
* discount and promotion flag
* stock, quantity, revenue, and margin
* inflation and unemployment proxy indicators
* holiday effects

## Model design

### 1\. Demand model

A Gradient Boosting Regressor predicts quantity using pricing, promotional, competitive, operational, and seasonal features.

### 2\. Elasticity model

A log-log linear regression estimates own-price elasticity by product and overall.

### 3\. Scenario simulation

The simulation engine lets you test changes such as:

* price increase/decrease
* competitor price drop
* promotion on/off

### 4\. Optimization

For a chosen product, the optimizer simulates a grid of possible prices and returns the best price for:

* revenue maximization
* margin maximization

## How to run

### 1\. Open PowerShell and move into the project folder

```powershell
cd C:\\\\Users\\\\User\\\\Downloads\\\\pricing-decision-engine
```

### 2\. Create and activate a virtual environment

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\\\venv\\\\Scripts\\\\Activate.ps1
```

### 3\. Install packages

```powershell
pip install -r requirements.txt
```

### 4\. Train the project

```powershell
python main.py
```

This creates:

* processed modeling dataset
* trained demand model
* elasticity estimates
* optimization results
* figures for demand and optimization curves

### 5\. Run the dashboard

```powershell
streamlit run app\\\\app.py
```

## Example interview story

"I built a retail pricing decision engine combining demand forecasting, elasticity estimation, scenario simulation, and price optimization. The system integrates price, competitor, promotion, seasonality, and operational variables to estimate volume response and recommend revenue- or margin-maximizing prices. I then wrapped the outputs in a Streamlit dashboard so category or pricing managers could run what-if scenarios themselves."

## Suggested CV bullets

* Built a retail pricing decision engine combining demand forecasting, price elasticity modeling, and scenario simulation to support revenue and margin optimization.
* Developed product-level pricing optimization logic and interactive what-if analysis for competitor and promotion scenarios.
* Designed a dashboard for pricing stakeholders to test pricing strategies and interpret model outputs through business-focused KPIs and charts.

