import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression 
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
from flask import Flask, render_template, request

print("--- SETTING UP PROJECT ENVIRONMENT ---")

if not os.path.exists('templates'):
    os.makedirs('templates')

html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Laptop Price Predictor</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #1e272e; color: #d2dae2; padding: 20px; text-align: center; }
        h1 { color: #00d2d3; text-shadow: 0 0 10px #00d2d3; }
        .container { background-color: #2f3640; max-width: 800px; margin: 30px auto; padding: 30px; border-radius: 15px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
        .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; text-align: left; }
        label { color: #54a0ff; font-weight: bold; font-size: 0.9em; }
        select, input { width: 100%; padding: 12px; background: #353b48; border: 1px solid #718093; color: white; border-radius: 5px; box-sizing: border-box; }
        button { grid-column: span 2; background: linear-gradient(45deg, #e84118, #c0392b); border: none; padding: 15px; color: white; font-size: 1.2em; font-weight: bold; border-radius: 8px; cursor: pointer; transition: 0.3s; margin-top: 20px; }
        button:hover { transform: scale(1.02); box-shadow: 0 0 15px #e84118; }
        .result { margin-top: 30px; padding: 20px; background: #2f3542; border: 2px solid #00d2d3; border-radius: 10px; color: #00d2d3; font-size: 1.5em; font-weight: bold; }
    </style>
</head>
<body>
    <h1>AI Laptop Price Predictor</h1>
    <div class="container">
        <form action="/predict" method="POST">
            <div class="form-grid">
                {% for feature in feature_names %}
                <div class="form-group">
                    <label>{{ feature }}</label>
                    {% if feature in options %}
                        <select name="{{ feature }}" required>
                            <option value="" disabled selected>Select {{ feature }}</option>
                            {% for opt in options[feature] %}
                                <option value="{{ opt }}">{{ opt }}</option>
                            {% endfor %}
                        </select>
                    {% else %}
                        <input type="number" step="any" name="{{ feature }}" placeholder="Enter value" required>
                    {% endif %}
                </div>
                {% endfor %}
                <button type="submit">Predict Price</button>
            </div>
        </form>
        {% if prediction_text %}
        <div class="result">{{ prediction_text }}</div>
        {% endif %}
    </div>
</body>
</html>
"""

with open('templates/index.html', 'w') as f:
    f.write(html_content)

print("HTML Template created successfully.\n")

print("--- DATA LOADING AND PRE-PROCESSING ---")

filename = 'laptop_data.csv'
try:
    df = pd.read_csv(filename, encoding='latin-1')
except FileNotFoundError:
    print(f"[ERROR] '{filename}' not found.")
    sys.exit()

df['Ram'] = df['Ram'].str.replace('GB', '').astype(int)
df['Weight'] = df['Weight'].str.replace('kg', '').astype(float)

if 'Unnamed: 0' in df.columns: df.drop('Unnamed: 0', axis=1, inplace=True)
if 'id' in df.columns: df.drop('id', axis=1, inplace=True)

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].mean())

print("Data cleaning complete.")

print("\n--- LAB 11: PRICE REGRESSION COMPARISON & GRAPHS ---")

Y_reg_lab = df['Price']
X_reg_lab = df.drop('Price', axis=1)

X_reg_lab_enc = X_reg_lab.copy()
cat_cols_lab = X_reg_lab_enc.select_dtypes(['object']).columns
for col in cat_cols_lab:
    X_reg_lab_enc[col] = pd.factorize(X_reg_lab_enc[col])[0]

X_train_r, X_test_r, Y_train_r, Y_test_r = train_test_split(X_reg_lab_enc, Y_reg_lab, test_size=0.2, random_state=42)

regressors = {
    'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42),
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'KNeighbors': KNeighborsRegressor(n_neighbors=5)
}

names = []
r2_scores = []
mse_scores = []

for name, model in regressors.items():
    model.fit(X_train_r, Y_train_r)
    y_pred = model.predict(X_test_r)
    names.append(name)
    r2 = r2_score(Y_test_r, y_pred)
    mse = mean_squared_error(Y_test_r, y_pred)
    r2_scores.append(r2)
    mse_scores.append(mse)
    print(f"{name}: R² = {r2:.4f} | MSE = {mse:.0f}")

plt.figure(figsize=(10, 5))
plt.bar(names, r2_scores)
plt.title("Lab 11: R² Score Comparison")
plt.xlabel("Algorithm")
plt.ylabel("R² Score")
plt.grid(axis='y')
plt.show()

plt.figure(figsize=(10, 5))
plt.bar(names, mse_scores)
plt.title("Lab 11: MSE Comparison")
plt.xlabel("Algorithm")
plt.ylabel("MSE")
plt.grid(axis='y')
plt.show()

rf_model = regressors['Random Forest']
rf_pred_final = rf_model.predict(X_test_r)

plt.figure(figsize=(8, 6))
plt.scatter(Y_test_r, rf_pred_final, alpha=0.6)
plt.plot([Y_test_r.min(), Y_test_r.max()], [Y_test_r.min(), Y_test_r.max()], 'r--')
plt.title("Actual vs. Predicted (Random Forest)")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.grid(True)
plt.show()

print("\n--- LAB 12: TRAINING FINAL MODEL & STARTING SERVER ---")

Y_reg = df['Price']
X_reg = df.drop('Price', axis=1)

encoders = {}
cat_columns = X_reg.select_dtypes(['object']).columns

for col in cat_columns:
    le = LabelEncoder()
    X_reg[col] = le.fit_transform(X_reg[col].astype(str)) 
    encoders[col] = le

X_train_f, X_test_f, Y_train_f, Y_test_f = train_test_split(X_reg, Y_reg, test_size=0.2, random_state=42)
price_model = RandomForestRegressor(n_estimators=100, random_state=42)
price_model.fit(X_train_f, Y_train_f)

print(f"Final Price Model Trained. R² Score: {price_model.score(X_test_f, Y_test_f):.2f}")
print("Starting Flask App...")

app = Flask(__name__)

@app.route('/')
def index():
    options = {col: le.classes_.tolist() for col, le in encoders.items()}
    return render_template('index.html', options=options, feature_names=X_reg.columns.tolist())

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_vals = []
        for feature in X_reg.columns:
            val = request.form.get(feature)
            if feature in encoders:
                le = encoders[feature]
                encoded_val = le.transform([val])[0] if val in le.classes_ else 0
                input_vals.append(encoded_val)
            else:
                input_vals.append(float(val))
        
        prediction = price_model.predict([input_vals])[0]
        return render_template(
            'index.html',
            prediction_text=f"Estimated Price: {int(prediction):,} Euros",
            options={col: le.classes_.tolist() for col, le in encoders.items()},
            feature_names=X_reg.columns.tolist()
        )
    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"ERROR: {str(e)}",
            options={col: le.classes_.tolist() for col, le in encoders.items()},
            feature_names=X_reg.columns.tolist()
        )

if __name__ == '__main__':
    app.run(debug=True)
