"""ECON 3916 final project: predict a county's median real estate tax, with an honest range.

Run it with:  streamlit run app.py
The model predicts; it does not explain. Nothing here says what CAUSES a county's tax to be high or low.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
DATA = Path(__file__).parent / "data" / "acs_county.csv"
STATE_ABBR = {"01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
              "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
              "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
              "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
              "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
              "56": "WY", "72": "PR"}
INPUTS = ["median_home_value", "median_hh_income", "median_year_built", "population"]


def make_features(d):
    """The four predictors; the skewed ones are logged, as in the notebook."""
    pos = lambda s: s.where(s > 0)
    X = pd.DataFrame(index=d.index)
    X["log_home_value"] = np.log(pos(d["median_home_value"]))
    X["log_income"] = np.log(pos(d["median_hh_income"]))
    X["median_year_built"] = d["median_year_built"]
    X["log_population"] = np.log(pos(d["population"]))
    return X


def make_model():
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler()),
                     ("model", Ridge(alpha=1.0))])


@st.cache_data
def load_data():
    d = pd.read_csv(DATA, dtype={"state": str, "county": str, "geoid": str})
    d["state_abbr"] = d["state"].map(STATE_ABBR).fillna(d["state"])
    d["label"] = d["NAME"] + " (" + d["state_abbr"] + ")"
    return d


@st.cache_resource
def fit_model(d):
    """Fit on every county with a tax; get the range from predictions made for states the model had not seen."""
    m = d[d["median_re_tax"].notna()].reset_index(drop=True)
    X, y, groups = make_features(m), np.log(m["median_re_tax"]), m["state_abbr"]
    try:
        folds = GroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    except TypeError:                                    # older scikit-learn
        folds = GroupKFold(n_splits=5)
    oof = np.full(len(m), np.nan)
    for a, b in folds.split(X, y, groups):               # each fold holds out whole states
        oof[b] = make_model().fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])
    resid = y - oof
    lo, hi = np.quantile(resid, [0.10, 0.90])
    med_pct_err = float(np.median(np.abs(np.exp(oof) - np.exp(y)) / np.exp(y)) * 100)
    return make_model().fit(X, y), float(lo), float(hi), med_pct_err


st.set_page_config(page_title="County property tax estimator", layout="centered")
st.title("What property tax will homeowners pay in a county?")
st.caption("A prediction tool, not a causal one. It estimates the median real estate tax paid by homeowners in a U.S. county "
           "from four facts about the county. Data: American Community Survey 5-year estimates, 2023 release (U.S. Census Bureau).")

df = load_data()
model, q_lo, q_hi, med_pct_err = fit_model(df)
known = df[df["median_re_tax"].notna()]

st.subheader("1. Describe a county")
mode = st.radio("Start from", ["My own numbers", "A real county"], horizontal=True)
actual = None
if mode == "A real county":
    pick = st.selectbox("County", sorted(known["label"]), index=None, placeholder="Type a county name")
    if pick is None:
        st.info("Pick a county to fill in its numbers, or switch to My own numbers.")
        st.stop()
    row = known[known["label"] == pick].iloc[0]
    vals = {c: row[c] for c in INPUTS}
    actual = float(row["median_re_tax"])
    st.write(f"Home value ${vals['median_home_value']:,.0f} · household income ${vals['median_hh_income']:,.0f} · "
             f"homes built about {vals['median_year_built']:.0f} · population {vals['population']:,.0f}")
else:
    med = known[INPUTS].median()
    c1, c2 = st.columns(2)
    vals = {
        "median_home_value": c1.slider("Median home value ($)", 40_000, 1_500_000, int(med["median_home_value"]), 5_000),
        "median_hh_income": c2.slider("Median household income ($)", 20_000, 200_000, int(med["median_hh_income"]), 1_000),
        "median_year_built": c1.slider("Median year homes were built", 1940, 2022, int(med["median_year_built"])),
        "population": c2.number_input("County population", 100, 10_000_000, int(med["population"]), 1_000),
    }

x = make_features(pd.DataFrame([vals]))
log_pred = float(model.predict(x)[0])
pred, low, high = np.exp(log_pred), np.exp(log_pred + q_lo), np.exp(log_pred + q_hi)

st.subheader("2. The estimate")
st.metric("Estimated median real estate tax ($ a year)", f"${pred:,.0f}")
st.markdown(f"**Likely range: ${low:,.0f} to ${high:,.0f}** (about 80% of the time the real figure falls in this range). "
            f"Treat the single number as a midpoint, not an answer.")
if actual is not None:
    where = "inside" if low <= actual <= high else "outside"
    st.write(f"The Census's actual median for this county is **${actual:,.0f}**, which is {where} the range.")

warnings = []
if vals["population"] < known["population"].quantile(0.2):
    warnings.append("Small county: the Census estimate of the tax is itself noisier for small counties.")
if pred >= 10_000 or low >= 9_000:
    warnings.append("Near the Census's top category ($10,000 or more): the data cannot show taxes above this, so the model cannot be trusted there.")
if pred <= 300:
    warnings.append("Near the Census's bottom category ($200 or less): the model cannot be trusted below this.")
for col, name in [("median_home_value", "home value"), ("median_hh_income", "income")]:
    if not known[col].quantile(0.01) <= vals[col] <= known[col].quantile(0.99):
        warnings.append(f"The {name} you entered is outside the range of almost all counties in the data, so this is an extrapolation.")
for w in warnings:
    st.warning(w)

st.subheader("3. Where it sits among real counties")
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.scatter(known["median_home_value"], known["median_re_tax"], s=6, color="#CCCCCC", label="real counties")
ax.errorbar([vals["median_home_value"]], [pred], yerr=[[pred - low], [high - pred]], fmt="o", color="#C44E52",
            capsize=5, markersize=8, label="estimate and likely range")
if actual is not None:
    ax.scatter([vals["median_home_value"]], [actual], marker="x", color="black", s=70, zorder=5, label="Census actual")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set(xlabel="median home value ($, log scale)", ylabel="median real estate tax ($ a year, log scale)")
ax.legend(fontsize=8)
st.pyplot(fig)

with st.expander("How much to trust this"):
    st.markdown(
        f"- **Model:** ridge regression on the log of the tax, using home value, income, home age and population. "
        f"Trained on {len(known):,} counties.\n"
        f"- **Tested on states it had not seen.** In the project, the typical miss on held-out states was about 27% to 30% "
        f"(guessing one national figure misses by 58%), and only about 4 in 10 counties landed within 20% of the truth. "
        f"The range above is built from predictions for states held out of training, and it held the true tax for 82% of "
        f"the held-out test counties. For all counties in this app, the typical miss is {med_pct_err:.0f}%.\n"
        f"- **Main way it fails:** it does not know the state, and state tax rules move a whole state's counties together. "
        f"A typical new state is off by about 35% in one direction. What to monitor: compare estimates with actual bills, state by state.\n"
        f"- **Decision rule:** if the top of the range would change your decision, get the county's actual tax rate before committing.\n"
        f"- This predicts a tax; it does not explain why a tax is high or low.")
