# Stock Analytics Dashboard

This project is an interactive web application built with Streamlit that helps you explore, analyze, and predict stock price movements using machine learning.  
It is designed to run completely offline once your dataset is prepared, making it practical, lightweight, and easy to use anywhere.

The goal of this project is to provide a clean and visual environment where you can study stock behavior, experiment with predictive models, and understand how data-driven insights can be built from raw market data.

---

## Overview

The dashboard combines powerful data visualization with predictive analytics.  
You can select any stock from your dataset, view its historical performance, generate technical indicators like moving averages and volatility, and train multiple machine learning models to forecast prices.  

Each model’s performance is automatically evaluated, so you can compare results and understand how well different approaches perform for your selected stock.

Everything works locally — there are no live API calls or internet dependencies once the data is available.

---

## How to Run

Follow these simple steps to set up and run the project on your system.

1. Open a terminal inside your project folder  

2. Create and activate a virtual environment  

   ```bash
   python3 -m venv venv
   source venv/bin/activate

## Running the Application

Before launching the dashboard, make sure all dependencies are installed and your dataset is in place.

### 1. Install Dependencies

Run the following command inside your project folder:

    pip install -r requirements.txt

### 2. Launch the Application

Start the Streamlit app using the command below:

   
    streamlit run app.py
### Dashboard Overview
![Dashboard Overview](images/dashboard_overview.png.png)

### Model Comparison
![Model Comparison](images/model_comparison.png.png)

