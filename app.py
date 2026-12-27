import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "model.pkl", "rb") as f:
    model = pickle.load(f)

# Dropdowns: the numbers must match the LabelEncoder used during training.
CHOICES = {
    "gender": ("Gender", [(0, "Female"), (1, "Male"), (2, "Other")]),
    "hypertension": ("Hypertension", [(0, "No"), (1, "Yes")]),
    "heart_disease": ("Heart disease", [(0, "No"), (1, "Yes")]),
    "smoking_history": ("Smoking history", [
        (4, "Never"), (3, "Former"), (5, "Not current"),
        (1, "Current"), (2, "Ever"), (0, "No info"),
    ]),
}

# Number fields: (label, min, max, example)
NUMBERS = {
    "age": ("Age (years)", 0, 120, 45),
    "bmi": ("BMI (kg/m²)", 10, 100, 26.5),
    "HbA1c_level": ("HbA1c level (%)", 3, 15, 5.8),
    "blood_glucose_level": ("Blood glucose (mg/dL)", 50, 500, 120),
}

SECTIONS = [
    ("👤 Personal details", ["gender", "age", "smoking_history"]),
    ("❤️ Medical history", ["hypertension", "heart_disease"]),
    ("🧪 Measurements", ["bmi", "HbA1c_level", "blood_glucose_level"]),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes Prediction</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 32px 16px; min-height: 100vh; color: #134e4a;
         font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         background: linear-gradient(135deg, #064e3b, #0f766e 50%, #0284c7); }
  main { max-width: 760px; margin: auto; }
  header { color: #fff; text-align: center; margin-bottom: 24px; }
  h1 { margin: 0 0 6px; font-size: 2rem; }
  header p { margin: 0; opacity: .85; }
  .card, .result { background: #fff; border-radius: 16px; padding: 22px 24px;
                   margin-bottom: 16px; box-shadow: 0 10px 30px rgba(0,0,0,.18); }
  h2 { margin: 0 0 16px; font-size: 1.05rem; color: #0f766e; }
  .grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); }
  label { display: block; font-size: .87rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 11px 12px; font: inherit; background: #f8fffd;
                  border: 1.5px solid #cbe8e2; border-radius: 10px; }
  input:focus, select:focus { outline: 3px solid #99f6e4; border-color: #0d9488; }
  button { width: 100%; padding: 15px; border: 0; border-radius: 12px; cursor: pointer;
           font: 700 1.05rem system-ui, sans-serif; color: #064e3b; background: #a7f3d0; }
  button:hover { background: #6ee7b7; }
  .result { text-align: center; border-top: 8px solid; }
  .result strong { display: block; font-size: 1.6rem; margin-bottom: 6px; }
  .low { border-color: #16a34a; color: #14532d; }
  .high { border-color: #dc2626; color: #7f1d1d; }
  .note { color: #e0f2f1; font-size: .83rem; text-align: center; }
</style>
</head>
<body>
<main>
  <header>
    <h1>🩺 Diabetes Prediction</h1>
    <p>Fill in the details below and click Predict.</p>
  </header>

  {% if error %}<div class="result high" role="alert">{{ error }}</div>{% endif %}
  {% if prediction == 1 %}
  <div class="result high" role="status"><strong>⚠️ Diabetes predicted</strong>
    Please see a doctor for a proper test.</div>
  {% elif prediction == 0 %}
  <div class="result low" role="status"><strong>✅ Diabetes not predicted</strong>
    This does not rule out diabetes. See a doctor if you are concerned.</div>
  {% endif %}

  <form method="post">
    {% for title, names in sections %}
    <section class="card">
      <h2>{{ title }}</h2>
      <div class="grid">
      {% for name in names %}
        <div>
        {% if name in choices %}
          <label for="{{ name }}">{{ choices[name][0] }}</label>
          <select id="{{ name }}" name="{{ name }}">
            {% for value, text in choices[name][1] %}
            <option value="{{ value }}" {% if values.get(name) == value|string %}selected{% endif %}>{{ text }}</option>
            {% endfor %}
          </select>
        {% else %}
          {% set label, lo, hi, example = numbers[name] %}
          <label for="{{ name }}">{{ label }}</label>
          <input type="number" step="any" id="{{ name }}" name="{{ name }}" min="{{ lo }}" max="{{ hi }}"
                 placeholder="e.g. {{ example }}" value="{{ values.get(name, '') }}" required>
        {% endif %}
        </div>
      {% endfor %}
      </div>
    </section>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>

  <p class="note">Student demo project. Not a medical diagnosis; do not use it for health decisions.</p>
</main>
</body>
</html>
"""


def read_form(form):
    """Validate the form and return one row in the model's column order."""
    row = {}
    for name in model.feature_names_in_:
        value = float(form[name])
        if name in CHOICES:
            valid = value in [v for v, _ in CHOICES[name][1]]
        else:
            _, lo, hi, _ = NUMBERS[name]
            valid = lo <= value <= hi
        if not valid:
            raise ValueError(name)
        row[name] = value
    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = error = None
    status = 200
    if request.method == "POST":
        try:
            data = read_form(request.form)
        except (KeyError, ValueError):
            error, status = "Please fill in every field with a value in range.", 400
        else:
            prediction = int(model.predict(data)[0])

    page = render_template_string(PAGE, sections=SECTIONS, choices=CHOICES, numbers=NUMBERS,
                                  values=request.form, prediction=prediction, error=error)
    return page, status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
