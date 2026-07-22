# Causal Effect of Lockdown Policy on COVID-19 Case Growth
### A Difference-in-Differences Analysis of the Nordic Countries, Spring 2020

## Motivation

Most analyses of policy interventions rely on simple correlations, which are
misleading when treatment assignment is itself driven by the outcome. In this
case, governments typically raised stringency measures *because* case counts were
already rising — so naively regressing cases on stringency conflates the effect of
the policy with the reason the policy was introduced.

This project uses a **Difference-in-Differences (DiD)** design to isolate the
causal effect of lockdown policy from this confound, using a natural experiment:
in March 2020, Denmark, Norway, and Finland all imposed strict lockdowns within
days of each other, while neighboring Sweden — comparable in healthcare system,
demographics, and starting epidemic trajectory — did not.

## Research Question

Did the lockdowns imposed in Denmark, Norway, and Finland (~March 12, 2020)
causally reduce COVID-19 case growth, relative to Sweden?

## Data

[Our World in Data COVID-19 dataset](https://github.com/owid/covid-19-data)
(daily, country-level, 2020–2022). Outcome variable: `new_cases_smoothed_per_million`.

## Method

1. **Design**: Treatment group = Denmark, Norway, Finland. Control group = Sweden.
   Event date = 2020-03-12 (when Denmark and Norway sharply raised their stringency index).
2. **Parallel trends check**: pre-treatment slopes were computed for all four
   countries. All were small and of similar magnitude (0.02–0.14 new cases per
   million per day), supporting — though not perfectly confirming — the parallel
   trends assumption required for DiD to be valid.
3. **DiD regression**:
   `new_cases_smoothed_per_million ~ treated + post + treated:post`
   with heteroscedasticity-robust (HC1) standard errors.
4. **Robustness check**: a placebo test re-runs the same design using a fake
   event date (2020-02-24) within the genuine pre-treatment period, where no
   real policy change occurred.

## Results

| Specification | DiD coefficient | p-value | Interpretation |
|---|---|---|---|
| Short window (Mar 12 – Apr 15) | +1.42 | 0.634 | No detectable effect |
| Extended window (Mar 12 – May 31) | **-21.99** | **<0.001** | Large, significant effect |
| Placebo (fake date, pre-period only) | +0.09 | 0.759 | No spurious effect, as expected |

**Key finding**: the short-window specification found no significant effect —
plausible given COVID-19's ~5-day incubation period plus reporting lag, meaning
a lockdown's impact on *confirmed cases* would not appear for 2–3 weeks. Extending
the post-treatment window to account for this lag revealed a large, statistically
significant reduction: lockdown countries averaged roughly 22 fewer new cases per
million per day than Sweden by late May 2020. The placebo test found no effect at
a fake pre-treatment date, which supports the extended-window result being a real
policy effect rather than a spurious trend difference between the two groups.

![Counterfactual chart](results/did_final_chart.png)

## Limitations

- Four countries is a small sample; standard errors likely understate true
  uncertainty (no clustering was possible with this few units).
- Pre-treatment trends were similar but not identical across countries — a
  synthetic control approach could construct a more precise counterfactual.
- Case counts are affected by testing capacity, which changed over this period
  and is not controlled for.
- This design estimates the effect of the *bundle* of policies enacted around
  March 12, not any single measure in isolation.

## Possible Extensions

- Synthetic control method using a wider donor pool of European countries.
- Event-study specification to visualize the full dynamic treatment effect
  (rather than a single pre/post average).
- Extend to death counts (less sensitive to testing capacity than case counts).

## Interactive Dashboard

A Streamlit app (`app.py`) presents the full analysis interactively: an overview
page, a specification switcher (short window / extended window / placebo) with
a live counterfactual chart, a parallel trends diagnostic, a specification
comparison table, and limitations.

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens in your browser at `http://localhost:8501`. It reads the bundled
`data/nordic_countries_data.csv` (no internet access needed at runtime) — to
regenerate that file from the full OWID dataset, run `src/analysis.py` first.

To share a live link (e.g. for a Master's application), deploy for free on
[Streamlit Community Cloud](https://streamlit.io/cloud): push this repo to
GitHub, connect it at share.streamlit.io, and point it at `app.py`.

A static, no-install version is also included at `results/dashboard.html` —
just double-click it to open in a browser.

## Repository Structure

```
├── app.py                     # Streamlit interactive dashboard
├── src/analysis.py            # Full analysis pipeline (data loading, DiD, placebo, plotting)
├── results/                   # Generated charts + static HTML dashboard
├── data/nordic_countries_data.csv   # Bundled trimmed dataset (Feb-May 2020, 4 countries)
├── requirements.txt
└── README.md
```

## Reproducing the analysis pipeline

```bash
pip install -r requirements.txt
python src/analysis.py
```

## Data Source

Our World in Data, COVID-19 Dataset. https://github.com/owid/covid-19-data
