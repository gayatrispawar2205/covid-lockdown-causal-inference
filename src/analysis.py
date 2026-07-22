"""
Causal effect of lockdown policy on COVID-19 case growth: a Difference-in-Differences
analysis of the Nordic countries during the first wave (Spring 2020).

Research question:
    Did the lockdown measures imposed by Denmark, Norway, and Finland in March 2020
    causally reduce COVID-19 case growth, relative to Sweden, which did not impose
    a comparable lockdown?

Design:
    - Treatment group: Denmark, Norway, Finland (raised stringency sharply ~Mar 12, 2020)
    - Control group:   Sweden (did not)
    - Outcome:         new_cases_smoothed_per_million
    - Event date:      2020-03-12

Data source: Our World in Data COVID-19 dataset (github.com/owid/covid-19-data)
"""

import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_URL = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"
COUNTRIES = ["Sweden", "Denmark", "Norway", "Finland"]
EVENT_DATE = pd.Timestamp("2020-03-12")
PLACEBO_DATE = pd.Timestamp("2020-02-24")


def load_data(path=None):
    """Load OWID data either from a local path or directly from GitHub."""
    source = path if path else DATA_URL
    df = pd.read_csv(
        source,
        low_memory=False,
        usecols=["location", "date", "new_cases_smoothed_per_million", "stringency_index"],
    )
    df["date"] = pd.to_datetime(df["date"])
    return df[df["location"].isin(COUNTRIES)]


def check_parallel_trends(df, event_date=EVENT_DATE):
    """Fit a simple pre-treatment linear trend per country as a diagnostic check."""
    import numpy as np

    pre = df[df.date < event_date].dropna(subset=["new_cases_smoothed_per_million"]).copy()
    pre["t"] = (pre.date - pre.date.min()).dt.days
    results = {}
    for c in COUNTRIES:
        d = pre[pre.location == c]
        slope = np.polyfit(d.t, d.new_cases_smoothed_per_million, 1)[0]
        results[c] = {"slope": slope, "mean_level": d.new_cases_smoothed_per_million.mean()}
    return results


def run_did(df, event_date, window_start=None, window_end=None):
    """Run a standard two-way Difference-in-Differences regression."""
    d = df.copy()
    if window_start:
        d = d[d.date >= window_start]
    if window_end:
        d = d[d.date <= window_end]

    d["treated"] = (d.location != "Sweden").astype(int)
    d["post"] = (d.date >= event_date).astype(int)
    d["did"] = d["treated"] * d["post"]

    model = smf.ols(
        "new_cases_smoothed_per_million ~ treated + post + did", data=d
    ).fit(cov_type="HC1")
    return model


def plot_counterfactual(df, event_date, out_path):
    """Plot actual treated/control trends alongside the DiD-implied counterfactual."""
    d = df.copy()
    d["treated"] = (d.location != "Sweden").astype(int)

    treated_avg = d[d.treated == 1].groupby("date")["new_cases_smoothed_per_million"].mean().reset_index()
    control_avg = d[d.treated == 0].groupby("date")["new_cases_smoothed_per_million"].mean().reset_index()

    pre_treated_baseline = treated_avg[treated_avg.date < event_date]["new_cases_smoothed_per_million"].mean()
    pre_control_baseline = control_avg[control_avg.date < event_date]["new_cases_smoothed_per_million"].mean()

    counterfactual = control_avg.copy()
    counterfactual["counterfactual"] = (
        counterfactual["new_cases_smoothed_per_million"] - pre_control_baseline + pre_treated_baseline
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(treated_avg.date, treated_avg.new_cases_smoothed_per_million,
            color="#2166ac", linewidth=2, label="Treated (Denmark, Norway, Finland) — actual")
    ax.plot(control_avg.date, control_avg.new_cases_smoothed_per_million,
            color="#b2182b", linewidth=2, label="Control (Sweden) — actual")
    ax.plot(counterfactual.date, counterfactual.counterfactual,
            color="#2166ac", linewidth=2, linestyle="--", alpha=0.7,
            label="Treated — counterfactual (no lockdown)")
    ax.axvline(event_date, color="gray", linestyle=":", linewidth=1.5)
    ax.fill_between(
        treated_avg.date, treated_avg.new_cases_smoothed_per_million, counterfactual.counterfactual,
        where=(treated_avg.date >= event_date), color="#2166ac", alpha=0.15,
        label="Estimated causal effect",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("New cases (smoothed, per million)")
    ax.set_title("Causal Effect of Lockdown Policy on COVID-19 Case Growth\n"
                  "Difference-in-Differences: Nordic Countries, Spring 2020")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    print("Loading data...")
    df = load_data()

    print("\n--- Parallel trends check (pre-treatment) ---")
    trends = check_parallel_trends(df[df.date >= "2020-02-15"])
    for country, stats in trends.items():
        print(f"  {country}: slope={stats['slope']:.4f}, mean_level={stats['mean_level']:.2f}")

    print("\n--- DiD: short window (Mar 12 - Apr 15) ---")
    model_short = run_did(df, EVENT_DATE, window_start="2020-02-15", window_end="2020-04-15")
    print(f"  DiD coefficient: {model_short.params['did']:.3f}  (p={model_short.pvalues['did']:.3f})")

    print("\n--- DiD: extended window (Mar 12 - May 31), accounting for reporting lag ---")
    model_extended = run_did(df, EVENT_DATE, window_start="2020-02-15", window_end="2020-05-31")
    print(f"  DiD coefficient: {model_extended.params['did']:.3f}  (p={model_extended.pvalues['did']:.5g})")

    print("\n--- Placebo test (fake event date: 2020-02-24, pre-treatment period only) ---")
    placebo_window = df[df.date < EVENT_DATE]
    model_placebo = run_did(placebo_window, PLACEBO_DATE)
    print(f"  Placebo DiD coefficient: {model_placebo.params['did']:.3f}  (p={model_placebo.pvalues['did']:.3f})")

    print("\nGenerating counterfactual plot...")
    plot_counterfactual(
        df[(df.date >= "2020-02-15") & (df.date <= "2020-05-31")],
        EVENT_DATE,
        "results/did_final_chart.png",
    )
    print("Saved to results/did_final_chart.png")
