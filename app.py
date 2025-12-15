from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import json

app = Flask(__name__)

# =====================
# LOAD DATA
# =====================
def load_data():
    return pd.read_csv("water_potability.csv")

# =====================
# MONTE CARLO FUNCTIONS
# =====================
def monte_carlo_potability(values, n_sim=10000):
    sims = np.random.choice(values, size=n_sim, replace=True)
    prob = sims.mean()

    # confidence interval sederhana
    low = np.percentile(sims, 2.5)
    high = np.percentile(sims, 97.5)

    return prob, low, high, sims.tolist()

def monte_carlo_numeric(values, n_sim=10000, sample_size=1):
    results = []
    for _ in range(n_sim):
        sample = np.random.choice(values, size=sample_size, replace=True)
        results.append(sample.mean())

    results = np.array(results)
    mean = results.mean()
    low = np.percentile(results, 2.5)
    high = np.percentile(results, 97.5)

    return mean, low, high, results.tolist()

# =====================
# ROUTE
# =====================
@app.route("/", methods=["GET", "POST"])
def index():
    df = load_data()

    # daftar parameter
    params = ["Potability"] + [
        c for c in df.columns if c not in ["Potability", "Unnamed: 0"]
    ]

    # ========= GET =========
    if request.method == "GET":
        return render_template(
            "index.html",
            params=params
        )

    # ========= POST =========
    param = request.form.get("param")
    n_sim = int(request.form.get("n_sim", 10000))
    sample_size = int(request.form.get("sample_size", 1))

    # validasi param
    if param not in params:
        return render_template(
            "index.html",
            params=params,
            error="Parameter tidak valid"
        )

    # ===== POTABILITY =====
    if param == "Potability":
        values = df["Potability"].dropna().astype(int).values
        prob, low, high, sims = monte_carlo_potability(values, n_sim)

        return render_template(
            "result.html",
            type="potability",
            param=param,
            n_sim=n_sim,
            prob=round(prob * 100, 2),
            low=round(low * 100, 2),
            high=round(high * 100, 2),
            distribution=json.dumps(sims)
        )

    # ===== NUMERIC PARAM =====
    values = df[param].dropna().astype(float).values
    mean, low, high, results = monte_carlo_numeric(
        values,
        n_sim=n_sim,
        sample_size=sample_size
    )

    return render_template(
        "result.html",
        type="numeric",
        param=param,
        n_sim=n_sim,
        sample_size=sample_size,
        mean=round(mean, 4),
        low=round(low, 4),
        high=round(high, 4),
        distribution=json.dumps(results)
    )

# =====================
# RUN
# =====================
if __name__ == "__main__":
    app.run(debug=True)
