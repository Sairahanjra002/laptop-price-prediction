# Laptop Price Prediction System

## Project Overview

This project is a Machine Learning application developed to predict the market price of laptops based on their technical specifications. By analyzing various features such as RAM, weight, company, and CPU configuration, the system provides an estimated price to assist users in valuation. The project integrates data processing, machine learning modeling, and a web-based user interface.

## Key Features

* **Data Preprocessing:** Automated cleaning of raw data, including handling missing values and formatting technical specifications (e.g., converting RAM and weight to numeric values).
* **Price Prediction (Regression):** Utilizes a Random Forest Regressor algorithm to estimate the specific price of a laptop with high accuracy.
* **Type Classification:** Includes classification models (Random Forest, Naive Bayes) to categorize laptops into different types based on their features.
* **Web Interface:** A responsive web application built with Flask allows users to input specifications and view predictions instantly.
* **Performance Analysis:** Generates visualization graphs to evaluate the performance of different machine learning models used in the project.

## Technologies Used

* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Sklearn)
* **Visualization:** Matplotlib
* **Web Framework:** Flask
* **Frontend:** HTML, CSS

## Installation Guide

Follow these steps to set up and run the project on your local machine:

1. **Access the Repository**
    You can view and download the project files from the following link:
    [https://github.com/Sairahanjra002/laptop-price-prediction.git](https://github.com/Sairahanjra002/laptop-price-prediction.git)

2. **Install Required Libraries**
    Ensure you have Python installed, then run the following command in your terminal to install the necessary dependencies:

    ```bash
    pip install flask pandas numpy scikit-learn matplotlib
    ```

3. **Run the Application**
    Execute the main script to train the model and start the server:

    ```bash
    python app.py
    ```

    *(Note: Ensure your main script name matches the file you are running)*

4. **Open the Web App**
    Once the server is running, open your web browser and go to:
    `http://127.0.0.1:5000`

## How to Use

1. Open the web interface in your browser.
2. Fill in the details for the laptop (e.g., Company, Type, RAM, Weight, etc.) in the provided form.
3. Click the "Predict Price" button.
4. The system will process the inputs and display the estimated price in Euros.

## Project Structure

* **app.py**: The main entry point script that handles data loading, model training, and the Flask web server.
* **templates/**: Directory containing the HTML file for the user interface.
* **laptop_data.csv**: The dataset file containing laptop specifications and prices.
* **README.md**: Documentation for the project.

## Disclaimer

This project is developed for educational purposes. The price predictions are based on historical data provided in the dataset and may differ from current real-time market rates.
