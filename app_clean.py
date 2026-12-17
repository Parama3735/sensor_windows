import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sensor_windows.csv"
MODEL_PATH = BASE_DIR / "sensor_stage_rf_clean.pkl"

# Use ONLY the 6 sensor features (drop window_id; keep subject_id only for GroupKFold)
FEATURES = ["f1_mean", "f2_std", "f3_peak", "f4_rms", "f5_zcr", "f6_dom_freq"]
STAGE_ORDER = ["rest", "pre", "active", "post"]
RANDOM_STATE = 42


def load_or_train_model():
    """Load the local 6-feature model, or train a fresh one matching this sklearn version."""
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
            if isinstance(saved, dict) and saved.get("features") == FEATURES:
                print(f"Loaded local model from {MODEL_PATH}")
                return saved["model"]
        except Exception as exc:
            print(f"Could not load {MODEL_PATH} ({exc}); retraining locally...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Copy sensor_windows.csv into {BASE_DIR} and run again."
        )

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df["stage"]
    groups = df["subject_id"]

    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    leaky = cross_val_score(rf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
    honest = cross_val_score(rf, X, y, cv=GroupKFold(5), groups=groups)

    print(f"Rows: {len(df)} | Subjects: {groups.nunique()} | Missing values: {df.isna().sum().sum()}")
    print(f"Leaky  5-fold StratifiedKFold accuracy: {leaky.mean():.4f} (+/- {leaky.std():.4f})")
    print(f"Honest 5-fold GroupKFold accuracy:      {honest.mean():.4f} (+/- {honest.std():.4f})")

    rf.fit(X, y)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": rf, "features": FEATURES}, f)
    print(f"Saved clean 6-feature model to {MODEL_PATH}")
    return rf


model = load_or_train_model()

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sensor Stage Classifier</title>
    <style>
        body { font-family: Segoe UI, sans-serif; background: #f3f5f9; padding: 2rem 1rem; color: #1f2937; }
        .card { max-width: 600px; margin: auto; background: #fff; padding: 2rem; border-radius: 12px; box-shadow: 0 6px 20px rgba(0,0,0,.08); }
        h1 { font-size: 1.4rem; margin: 0 0 .4rem; }
        .note { background: #fef9c3; border-left: 4px solid #ca8a04; padding: .7rem .9rem; font-size: .85rem; margin: .9rem 0 1.2rem; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: .85rem; }
        label { display: block; font-weight: 600; font-size: .85rem; margin-bottom: .25rem; }
        input { width: 100%; padding: .55rem; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; }
        button { margin-top: 1.1rem; padding: .6rem 1rem; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
        .primary { background: #2563eb; color: #fff; }
        .secondary { background: #e2e8f0; color: #1e293b; margin-left: .4rem; }
        .result { margin-top: 1.2rem; padding: 1rem; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; }
        .err { margin-top: 1rem; color: #991b1b; background: #fee2e2; padding: .7rem; border-radius: 6px; }
    </style>
</head>
<body>
<div class="card">
    <h1>Sensor Stage Classifier (6 Features)</h1>
    <div class="note">Honest 5-fold <code>GroupKFold</code> accuracy on unseen subjects is <strong>~53.9%</strong> (vs ~99.3% on a leaky random split). <code>window_id</code> and <code>subject_id</code> are excluded.</div>
    <form method="post" action="/predict">
        <div class="grid">
            {% for f in features %}
            <div>
                <label for="{{ f }}">{{ f }}</label>
                <input type="number" step="any" id="{{ f }}" name="{{ f }}" value="{{ values.get(f, '') }}" required>
            </div>
            {% endfor %}
        </div>
        <button type="submit" class="primary">Predict Stage</button>
        <button type="button" class="secondary" onclick="fill({f1_mean:-0.1321,f2_std:1.74773,f3_peak:1.49559,f4_rms:-1.80952,f5_zcr:-0.83401,f6_dom_freq:5.02506})">S00 Row 0 (rest)</button>
        <button type="button" class="secondary" onclick="fill({f1_mean:-0.04898,f2_std:1.76879,f3_peak:1.57251,f4_rms:-1.79763,f5_zcr:-0.91401,f6_dom_freq:8.02506})">S00 Row 1 (pre)</button>
    </form>
    {% if error %}<div class="err">{{ error }}</div>{% endif %}
    {% if pred %}
    <div class="result">
        <strong>Predicted Stage: {{ pred|upper }}</strong>
        <ul>{% for s, pct in probs %}<li>{{ s }}: {{ pct }}%</li>{% endfor %}</ul>
    </div>
    {% endif %}
</div>
<script>
function fill(vals) {
    for (const [k, v] of Object.entries(vals)) document.getElementById(k).value = v;
}
</script>
</body>
</html>"""


@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE, features=FEATURES, values={})


@app.route("/predict", methods=["POST"])
def predict():
    # JSON API mode (PowerShell Invoke-RestMethod / curl / Postman)
    if request.is_json:
        try:
            data = request.get_json(force=True)
            rows = [data] if isinstance(data, dict) else data
            df_in = pd.DataFrame(rows)
            missing = [col for col in FEATURES if col not in df_in.columns]
            if missing:
                return jsonify({"success": False, "error": f"Missing features: {missing}"}), 400
            df_in = df_in[FEATURES].astype(float)
            preds = [str(p) for p in model.predict(df_in)]
            return jsonify({"success": True, "predictions": preds})
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc)}), 400

    # HTML form mode (browser UI)
    raw = {col: request.form.get(col, "").strip() for col in FEATURES}
    try:
        parsed = {col: float(val) for col, val in raw.items()}
    except ValueError:
        return render_template_string(
            HTML_PAGE,
            features=FEATURES,
            values=raw,
            error="Please enter valid numbers for all 6 sensor features.",
        )

    df_in = pd.DataFrame([parsed], columns=FEATURES)
    pred = str(model.predict(df_in)[0])
    raw_probs = dict(zip(model.classes_, model.predict_proba(df_in)[0]))
    probs = [(s, round(float(raw_probs.get(s, 0.0)) * 100, 1)) for s in STAGE_ORDER]
    return render_template_string(
        HTML_PAGE, features=FEATURES, values=raw, pred=pred, probs=probs
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)