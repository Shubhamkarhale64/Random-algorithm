import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# ---------------- Model ----------------
# Only load pickle files that you created or trust.
MODEL_PATH = Path(__file__).parent / "random.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Each option's position is the number sent to the model (0, 1, 2 ...).
# These assume sklearn's LabelEncoder (alphabetical order).
# If you encoded differently in your notebook, change the order here.
CHOICES = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes",
                          "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare",
                           "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol",
                   "Penicillin"],
}
NUMBERS = {  # name: (min, max, default, step)
    "Age": (18, 85, 45, 1),
    "Billing Amount": (0, 52000, 25000, 100),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test Result Predictor</title>
<style>
  :root{--ink:#14213d;--muted:#64748b;--brand:#0f766e;--soft:#e6f4f1;--line:#dbe4ea}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);
       background:linear-gradient(160deg,#e0f2fe,#ecfdf5 55%,#fef9c3);min-height:100vh;padding:32px 16px}
  main{max-width:1040px;margin:auto}
  header{margin-bottom:24px}
  h1{font-size:clamp(1.8rem,4vw,2.6rem);letter-spacing:-.02em}
  header p{color:var(--muted);margin-top:6px}
  .grid{display:grid;grid-template-columns:1.6fr 1fr;gap:20px;align-items:start}
  .card{background:#fff;border-radius:20px;padding:24px;box-shadow:0 12px 32px rgba(15,60,80,.09)}
  fieldset{border:0;margin-bottom:20px;min-width:0}
  legend,.label{font-weight:600;margin-bottom:8px;display:block}
  .row{display:flex;justify-content:space-between}
  output{color:var(--brand);font-weight:700}
  input[type=range]{width:100%;accent-color:var(--brand);height:28px}
  .chips{display:flex;flex-wrap:wrap;gap:8px}
  .chips input{position:absolute;opacity:0}
  .chips span{display:block;padding:8px 14px;border:1.5px solid var(--line);border-radius:999px;
              cursor:pointer;font-size:.92rem;transition:.15s}
  .chips span:hover{border-color:var(--brand);transform:translateY(-1px)}
  .chips input:checked+span{background:var(--brand);border-color:var(--brand);color:#fff}
  .chips input:focus-visible+span{outline:3px solid #f59e0b}
  .actions{display:flex;gap:10px;flex-wrap:wrap}
  button{font:inherit;font-weight:600;padding:12px 20px;border-radius:12px;cursor:pointer;
         border:1.5px solid var(--brand);background:#fff;color:var(--brand)}
  button.primary{background:var(--brand);color:#fff;flex:1}
  aside{position:sticky;top:20px;text-align:center}
  #verdict{font-size:2rem;font-weight:800;margin:8px 0}
  #confidence{color:var(--muted);margin-bottom:20px}
  .bar{text-align:left;margin-bottom:14px}
  .track{height:10px;background:var(--soft);border-radius:99px;overflow:hidden;margin-top:6px}
  .fill{height:100%;width:0;border-radius:99px;transition:width .45s ease}
  .note{font-size:.82rem;color:var(--muted);margin-top:18px;line-height:1.5}
  @media(max-width:780px){.grid{grid-template-columns:1fr}aside{position:static}}
</style>
</head>
<body>
<main>
  <header>
    <h1>🩺 Test Result Predictor</h1>
    <p>Adjust the patient details and the prediction updates as you go.</p>
  </header>
  <div class="grid">
    <form id="form" class="card">
      {% for name,(lo,hi,val,step) in numbers.items() %}
      <fieldset>
        <div class="row"><label class="label" for="n{{loop.index}}">{{name}}</label><output>{{val}}</output></div>
        <input type="range" id="n{{loop.index}}" name="{{name}}" min="{{lo}}" max="{{hi}}" value="{{val}}" step="{{step}}">
      </fieldset>
      {% endfor %}
      {% for name,options in choices.items() %}
      <fieldset>
        <legend>{{name}}</legend>
        <div class="chips">
          {% for o in options %}
          <label><input type="radio" name="{{name}}" value="{{o}}" {% if loop.first %}checked{% endif %}><span>{{o}}</span></label>
          {% endfor %}
        </div>
      </fieldset>
      {% endfor %}
      <div class="actions">
        <button class="primary" type="submit">Predict</button>
        <button type="button" id="random">🎲 Random patient</button>
        <button type="reset">Reset</button>
      </div>
    </form>

    <aside class="card" aria-live="polite">
      <div class="label">Predicted test result</div>
      <div id="verdict">…</div>
      <div id="confidence"></div>
      <div id="bars"></div>
      <p class="note">Educational demo only. Not medical advice and not for clinical decisions.</p>
    </aside>
  </div>
</main>
<script>
const form = document.getElementById("form");
const colors = {Normal:"#16a34a", Abnormal:"#dc2626", Inconclusive:"#d97706"};
let timer, latest = 0;

const syncLabels = () => form.querySelectorAll("input[type=range]").forEach(r =>
  r.closest("fieldset").querySelector("output").textContent = Number(r.value).toLocaleString());

async function predict(){
  const id = ++latest;
  const verdict = document.getElementById("verdict");
  try{
    const res = await fetch("/predict", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify(Object.fromEntries(new FormData(form)))});
    const data = await res.json();
    if(id !== latest) return;               // ignore out-of-date replies
    if(!res.ok) throw new Error(data.error);
    verdict.textContent = data.prediction;
    verdict.style.color = colors[data.prediction];
    document.getElementById("confidence").textContent =
      Math.round(data.probabilities[data.prediction]*100) + "% of model vote";
    const bars = document.getElementById("bars");
    for(const [name,p] of Object.entries(data.probabilities)){
      let bar = bars.querySelector(`[data-k="${name}"]`);
      if(!bar){
        bars.insertAdjacentHTML("beforeend", `<div class="bar" data-k="${name}"><div class="row">
          <span>${name}</span><b></b></div><div class="track"><div class="fill"></div></div></div>`);
        bar = bars.lastElementChild;
      }
      bar.querySelector("b").textContent = Math.round(p*100) + "%";
      const fill = bar.querySelector(".fill");
      fill.style.background = colors[name];
      fill.style.width = (p*100) + "%";
    }
  }catch(e){
    verdict.textContent = "Error";
    document.getElementById("confidence").textContent = e.message;
  }
}

const update = () => { syncLabels(); clearTimeout(timer); timer = setTimeout(predict, 200); };
form.addEventListener("input", update);
form.addEventListener("submit", e => { e.preventDefault(); predict(); });
form.addEventListener("reset", () => setTimeout(update));
document.getElementById("random").onclick = () => {
  form.querySelectorAll("input[type=range]").forEach(r => {
    const steps = Math.floor((r.max - r.min) / r.step);
    r.value = +r.min + Math.floor(Math.random()*(steps+1)) * r.step;
  });
  form.querySelectorAll(".chips").forEach(g => {
    const o = g.querySelectorAll("input");
    o[Math.floor(Math.random()*o.length)].checked = true;
  });
  update();
};
syncLabels(); predict();
</script>
</body>
</html>"""


@app.get("/")
def home():
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        row = {}
        for name, (lo, hi, _, _) in NUMBERS.items():
            value = float(data[name])
            if not lo <= value <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}")
            row[name] = value
        for name, options in CHOICES.items():
            row[name] = options.index(data[name])
    except (KeyError, TypeError, ValueError) as e:
        return jsonify(error=f"Invalid input: {e}"), 400

    X = pd.DataFrame([row], columns=model.feature_names_in_)
    probs = model.predict_proba(X)[0]
    result = {str(c): float(p) for c, p in zip(model.classes_, probs)}
    return jsonify(prediction=max(result, key=result.get), probabilities=result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
