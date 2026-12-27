import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# ---------------------------------------------------------------- model ----
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_1.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = [
    "gender", "age", "hypertension", "heart_disease",
    "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level",
]

# Label-encoder mappings (alphabetical order, as produced by sklearn LabelEncoder)
GENDER_MAP = {"Female": 0, "Male": 1, "Other": 2}
SMOKING_MAP = {
    "No Info": 0, "current": 1, "ever": 2,
    "former": 3, "never": 4, "not current": 5,
}

# (min, max) sanity ranges for validation
RANGES = {
    "age": (0.08, 120),
    "bmi": (10, 100),
    "HbA1c_level": (3, 15),
    "blood_glucose_level": (50, 500),
}

# ----------------------------------------------------------------- page ----
PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes Risk Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root{
    --bg1:#0f172a; --bg2:#1e1b4b;
    --card:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
    --brand:#4f46e5; --brand2:#06b6d4;
    --ok:#059669; --okbg:#ecfdf5; --bad:#dc2626; --badbg:#fef2f2;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Inter',system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
    min-height:100vh; color:var(--ink);
    background:
      radial-gradient(900px 500px at 10% -10%, rgba(6,182,212,.35), transparent 60%),
      radial-gradient(800px 500px at 100% 0%, rgba(79,70,229,.45), transparent 60%),
      linear-gradient(160deg,var(--bg1),var(--bg2));
    background-attachment:fixed;
    padding:32px 16px 48px;
  }
  .wrap{max-width:860px;margin:0 auto}
  header{text-align:center;color:#fff;margin-bottom:28px}
  .badge{
    display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;
    background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.2);
    font-size:13px;font-weight:600;letter-spacing:.3px;backdrop-filter:blur(6px);
  }
  h1{font-size:clamp(28px,5vw,44px);font-weight:800;margin:16px 0 8px;letter-spacing:-.5px}
  h1 span{background:linear-gradient(90deg,#67e8f9,#a5b4fc);-webkit-background-clip:text;background-clip:text;color:transparent}
  header p{color:#cbd5e1;max-width:560px;margin:0 auto;line-height:1.6}

  .card{
    background:var(--card);border-radius:20px;padding:32px;
    box-shadow:0 25px 60px -15px rgba(0,0,0,.5);
  }
  .section-title{
    font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:1.2px;
    color:var(--brand);margin:6px 0 14px;display:flex;align-items:center;gap:10px;
  }
  .section-title::after{content:"";flex:1;height:1px;background:var(--line)}
  .grid{display:grid;grid-template-columns:repeat(2,1fr);gap:18px 20px;margin-bottom:24px}
  .field label{display:block;font-size:13px;font-weight:600;margin-bottom:7px}
  .field label small{font-weight:500;color:var(--muted)}
  .field input,.field select{
    width:100%;padding:12px 14px;font:inherit;font-size:15px;color:var(--ink);
    border:1.5px solid var(--line);border-radius:12px;background:#f8fafc;
    transition:border-color .15s, box-shadow .15s, background .15s;outline:none;
  }
  .field input:focus,.field select:focus{
    border-color:var(--brand);background:#fff;box-shadow:0 0 0 4px rgba(79,70,229,.15);
  }
  button{
    width:100%;padding:15px;border:0;border-radius:14px;cursor:pointer;
    font:inherit;font-size:16px;font-weight:700;color:#fff;
    background:linear-gradient(90deg,var(--brand),var(--brand2));
    box-shadow:0 10px 25px -8px rgba(79,70,229,.7);
    transition:transform .15s, box-shadow .15s, opacity .15s;
  }
  button:hover{transform:translateY(-2px);box-shadow:0 14px 30px -8px rgba(79,70,229,.8)}
  button:active{transform:translateY(0)}
  button:disabled{opacity:.6;cursor:wait;transform:none}

  .result{
    display:none;margin-top:26px;padding:22px 24px;border-radius:16px;
    align-items:center;gap:18px;animation:pop .4s ease;
  }
  .result.show{display:flex}
  .result.ok{background:var(--okbg);border:1.5px solid #a7f3d0}
  .result.bad{background:var(--badbg);border:1.5px solid #fecaca}
  .result .icon{
    flex:none;width:56px;height:56px;border-radius:50%;display:grid;place-items:center;
    font-size:28px;color:#fff;
  }
  .ok .icon{background:var(--ok)} .bad .icon{background:var(--bad)}
  .result h2{font-size:20px;margin-bottom:4px}
  .ok h2{color:#065f46} .bad h2{color:#991b1b}
  .result p{color:#475569;font-size:14px;line-height:1.55}
  .error{color:var(--bad);font-weight:600;margin-top:16px;text-align:center;display:none}
  @keyframes pop{from{opacity:0;transform:translateY(10px) scale(.98)}to{opacity:1;transform:none}}

  .disclaimer{
    margin-top:22px;text-align:center;font-size:12.5px;color:#94a3b8;line-height:1.6;
  }
  footer{text-align:center;margin-top:22px;color:#94a3b8;font-size:13px}

  @media(max-width:640px){
    .card{padding:22px 18px}
    .grid{grid-template-columns:1fr}
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="badge">🩺 Machine Learning &middot; SVM Classifier</div>
    <h1>Diabetes <span>Risk Predictor</span></h1>
    <p>Enter a few health details and the model will estimate whether the profile indicates diabetes.</p>
  </header>

  <main class="card">
    <form id="form" autocomplete="off">
      <div class="section-title">Personal</div>
      <div class="grid">
        <div class="field">
          <label for="gender">Gender</label>
          <select id="gender" name="gender" required>
            <option value="Female">Female</option>
            <option value="Male">Male</option>
            <option value="Other">Other</option>
          </select>
        </div>
        <div class="field">
          <label for="age">Age <small>(years)</small></label>
          <input id="age" name="age" type="number" step="any" min="0.08" max="120" placeholder="e.g. 45" required>
        </div>
        <div class="field">
          <label for="smoking_history">Smoking history</label>
          <select id="smoking_history" name="smoking_history" required>
            <option value="never">Never</option>
            <option value="No Info">No info</option>
            <option value="former">Former</option>
            <option value="current">Current</option>
            <option value="not current">Not current</option>
            <option value="ever">Ever</option>
          </select>
        </div>
        <div class="field">
          <label for="bmi">BMI <small>(kg/m²)</small></label>
          <input id="bmi" name="bmi" type="number" step="any" min="10" max="100" placeholder="e.g. 27.3" required>
        </div>
      </div>

      <div class="section-title">Medical history</div>
      <div class="grid">
        <div class="field">
          <label for="hypertension">Hypertension</label>
          <select id="hypertension" name="hypertension" required>
            <option value="0">No</option>
            <option value="1">Yes</option>
          </select>
        </div>
        <div class="field">
          <label for="heart_disease">Heart disease</label>
          <select id="heart_disease" name="heart_disease" required>
            <option value="0">No</option>
            <option value="1">Yes</option>
          </select>
        </div>
      </div>

      <div class="section-title">Lab results</div>
      <div class="grid">
        <div class="field">
          <label for="HbA1c_level">HbA1c level <small>(%)</small></label>
          <input id="HbA1c_level" name="HbA1c_level" type="number" step="any" min="3" max="15" placeholder="e.g. 5.7" required>
        </div>
        <div class="field">
          <label for="blood_glucose_level">Blood glucose <small>(mg/dL)</small></label>
          <input id="blood_glucose_level" name="blood_glucose_level" type="number" step="any" min="50" max="500" placeholder="e.g. 140" required>
        </div>
      </div>

      <button id="btn" type="submit">Predict</button>
      <div class="error" id="error"></div>
    </form>

    <div class="result" id="result" role="status" aria-live="polite">
      <div class="icon" id="icon"></div>
      <div>
        <h2 id="title"></h2>
        <p id="text"></p>
      </div>
    </div>

    <p class="disclaimer">
      This tool is for educational purposes only and is not a medical diagnosis.
      Please consult a qualified healthcare professional for medical advice.
    </p>
  </main>
  <footer>Built with Flask &amp; scikit-learn</footer>
</div>

<script>
const form = document.getElementById('form');
const btn = document.getElementById('btn');
const box = document.getElementById('result');
const err = document.getElementById('error');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  err.style.display = 'none';
  box.classList.remove('show');
  btn.disabled = true; btn.textContent = 'Analyzing…';
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(Object.fromEntries(new FormData(form)))
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Something went wrong');
    const pos = data.prediction === 1;
    box.className = 'result show ' + (pos ? 'bad' : 'ok');
    document.getElementById('icon').textContent = pos ? '!' : '✓';
    document.getElementById('title').textContent = pos ? 'Diabetes indicated' : 'No diabetes indicated';
    document.getElementById('text').textContent = pos
      ? 'The model predicts this profile is associated with diabetes. Consider speaking with a doctor for proper testing.'
      : 'The model predicts this profile is not associated with diabetes. Keep up healthy habits and regular check-ups.';
    box.scrollIntoView({behavior: 'smooth', block: 'nearest'});
  } catch (ex) {
    err.textContent = ex.message; err.style.display = 'block';
  } finally {
    btn.disabled = false; btn.textContent = 'Predict';
  }
});
</script>
</body>
</html>
"""


# --------------------------------------------------------------- routes ----
@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/health")
def health():
    return jsonify(status="ok")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json(silent=True) or request.form.to_dict()

        if d.get("gender") not in GENDER_MAP:
            raise ValueError("Invalid gender.")
        if d.get("smoking_history") not in SMOKING_MAP:
            raise ValueError("Invalid smoking history.")

        row = {
            "gender": GENDER_MAP[d["gender"]],
            "age": float(d["age"]),
            "hypertension": int(d["hypertension"]),
            "heart_disease": int(d["heart_disease"]),
            "smoking_history": SMOKING_MAP[d["smoking_history"]],
            "bmi": float(d["bmi"]),
            "HbA1c_level": float(d["HbA1c_level"]),
            "blood_glucose_level": float(d["blood_glucose_level"]),
        }

        if row["hypertension"] not in (0, 1) or row["heart_disease"] not in (0, 1):
            raise ValueError("Hypertension and heart disease must be Yes or No.")
        for key, (lo, hi) in RANGES.items():
            if not lo <= row[key] <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}.")

        X = pd.DataFrame([row], columns=FEATURES)
        pred = int(model.predict(X)[0])
        return jsonify(prediction=pred)

    except (KeyError, TypeError):
        return jsonify(error="Please fill in all fields."), 400
    except ValueError as e:
        msg = str(e)
        if msg.startswith("could not convert") or msg.startswith("invalid literal"):
            msg = "Please enter valid numbers in all fields."
        return jsonify(error=msg), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Server error while predicting."), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
