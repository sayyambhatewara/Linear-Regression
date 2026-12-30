import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "regression.pkl"), "rb") as f:
    model = pickle.load(f)

# IMPORTANT: these codes must match the encoding used during training.
# They assume scikit-learn's LabelEncoder (alphabetical order).
CHOICES = {
    "Fuel_Type": {"CNG": 0, "Diesel": 1, "LPG": 2, "Petrol": 3},
    "Transmission": {"Automatic": 0, "Manual": 1},
    "Owner_Type": {"First": 0, "Second": 2, "Third": 3, "Fourth & above": 1},
}

# name: (label, min, max, step, example)
NUMBERS = {
    "Brand": ("Brand code", 0, 1000, 1, 10),
    "Model": ("Model code", 0, 10000, 1, 50),
    "Year": ("Year of purchase", 1990, 2026, 1, 2015),
    "Kilometers_Driven": ("Kilometres driven", 0, 1000000, 1, 50000),
    "Mileage": ("Mileage (kmpl)", 0, 50, "any", 18),
    "Engine": ("Engine (CC)", 500, 7000, "any", 1200),
    "Power": ("Power (bhp)", 20, 700, "any", 80),
    "Seats": ("Seats", 2, 10, 1, 5),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Used car price estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;600;800&display=swap" rel="stylesheet">
<style>
  :root { --navy:#10233f; --blue:#1f4e8c; --yellow:#ffc83d; --mist:#eef2f7; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Barlow,Arial,sans-serif; background:var(--mist); color:var(--navy); }
  header { background:var(--navy); color:#fff; padding:40px 20px 90px; border-bottom:8px solid var(--yellow); }
  .wrap { max-width:820px; margin:auto; }
  h1 { margin:0 0 6px; font-size:clamp(2rem,6vw,3.2rem); font-weight:800; line-height:1.05; }
  header p { margin:0; color:#c5d3e8; font-size:1.1rem; }
  main { padding:0 16px 40px; margin-top:-55px; }
  form, .result { background:#fff; border-radius:14px; box-shadow:0 12px 30px rgba(16,35,63,.15); padding:26px; }
  .result { margin-bottom:18px; background:var(--yellow); }
  .result strong { display:block; font-size:2.6rem; font-weight:800; }
  .error { background:#ffe1dc; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:18px; }
  label { display:block; font-weight:600; margin-bottom:6px; }
  input, select { width:100%; padding:12px; font:inherit; color:var(--navy); background:#f8fafc;
                  border:2px solid #d5deea; border-radius:8px; }
  input:focus, select:focus { outline:3px solid var(--yellow); border-color:var(--blue); }
  button { width:100%; margin-top:24px; padding:15px; border:0; border-radius:8px; cursor:pointer;
           background:var(--blue); color:#fff; font:800 1.15rem Barlow,Arial,sans-serif; }
  button:hover { background:var(--navy); }
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Used car price estimator</h1>
  <p>Enter your car's details to get an estimated price.</p>
</div></header>
<main><div class="wrap">
  {% if price is not none %}
    <div class="result" role="status">Estimated price<strong>{{ "{:,.0f}".format(price) }}</strong></div>
  {% endif %}
  {% if error %}<div class="result error" role="alert">{{ error }}</div>{% endif %}
  <form method="post">
    <div class="grid">
      {% for name, (label, lo, hi, step, example) in numbers.items() %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <input type="number" id="{{ name }}" name="{{ name }}" min="{{ lo }}" max="{{ hi }}"
               step="{{ step }}" value="{{ values.get(name, example) }}" required>
      </div>
      {% endfor %}
      {% for name, options in choices.items() %}
      <div>
        <label for="{{ name }}">{{ name.replace('_', ' ') }}</label>
        <select id="{{ name }}" name="{{ name }}">
          {% for text in options %}
          <option {% if values.get(name) == text %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </div>
      {% endfor %}
    </div>
    <button type="submit">Estimate price</button>
  </form>
</div></main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    price, error = None, None
    if request.method == "POST":
        try:
            row = {name: float(request.form[name]) for name in NUMBERS}
            for name, options in CHOICES.items():
                row[name] = options[request.form[name]]
            data = pd.DataFrame([row], columns=model.feature_names_in_)
            price = float(model.predict(data)[0])
            if price < 0:
                price, error = None, "The model gave a negative price for these details. Check the values and codes."
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid value."
    return render_template_string(PAGE, price=price, error=error, values=request.form,
                                  numbers=NUMBERS, choices=CHOICES)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))