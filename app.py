"""ECON 3916 final project: predict a county's median real estate tax, with an honest range.

Run it with:  streamlit run app.py
The model predicts; it does not explain. Nothing here says what CAUSES a county's tax to be high or low.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA = Path(__file__).parent / "data" / "acs_county.csv"
STATE_ABBR = {"01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
              "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
              "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
              "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
              "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
              "56": "WY", "72": "PR"}
INPUTS = ["median_home_value", "median_hh_income", "median_year_built", "population"]


NUM = ["log_home_value", "log_income", "median_year_built", "log_population"]


def make_features(d):
    """The four predictors; the skewed ones are logged, as in the notebook. The state code rides along for the state-aware model."""
    pos = lambda s: s.where(s > 0)
    X = pd.DataFrame(index=d.index)
    X["log_home_value"] = np.log(pos(d["median_home_value"]))
    X["log_income"] = np.log(pos(d["median_hh_income"]))
    X["median_year_built"] = d["median_year_built"]
    X["log_population"] = np.log(pos(d["population"]))
    X["state"] = d["state"].astype(str).values if "state" in d else ""
    return X


def make_model(use_state=False):
    """Ridge on the four facts. With use_state=True it also gets one dummy column per state."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    parts = [("num", numeric, NUM)]
    if use_state:
        parts.append(("state", OneHotEncoder(handle_unknown="ignore"), ["state"]))
    return Pipeline([("pre", ColumnTransformer(parts)), ("model", Ridge(alpha=1.0))])


@st.cache_data
def load_data():
    d = pd.read_csv(DATA, dtype={"state": str, "county": str, "geoid": str})
    d["state_abbr"] = d["state"].map(STATE_ABBR).fillna(d["state"])
    d["label"] = d["NAME"] + " (" + d["state_abbr"] + ")"
    return d


@st.cache_resource
def fit_models(d):
    """Fit both models on every county with a tax, and build each one's likely range from predictions on counties it had not trained on.

    State-blind: the range comes from whole states held out (the model has never seen the state).
    State-aware: the range comes from random counties held out (the state is known and in the data)."""
    m = d[d["median_re_tax"].notna()].reset_index(drop=True)
    X, y, groups = make_features(m), np.log(m["median_re_tax"]), m["state_abbr"]
    try:
        gfolds = GroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    except TypeError:                                    # older scikit-learn
        gfolds = GroupKFold(n_splits=5)
    kfolds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out = {}
    for name, use_state, folds, grp in [("blind", False, gfolds, groups), ("aware", True, kfolds, None)]:
        oof = np.full(len(m), np.nan)
        for a, b in folds.split(X, y, grp):
            oof[b] = make_model(use_state).fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])
        lo, hi = np.quantile(y - oof, [0.10, 0.90])
        pct = float(np.median(np.abs(np.exp(oof) - np.exp(y)) / np.exp(y)) * 100)
        out[name] = (make_model(use_state).fit(X, y), float(lo), float(hi), pct)
    return out


st.set_page_config(page_title="County property tax estimator", layout="centered")
st.title("What property tax will homeowners pay in a county?")
st.caption("A prediction tool, not a causal one. It estimates the median real estate tax paid by homeowners in a U.S. county "
           "from four facts about the county. Data: American Community Survey 5-year estimates, 2023 release (U.S. Census Bureau).")

df = load_data()
models = fit_models(df)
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
    state_code = row["state"]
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
    state_names = {r["state"]: r["state_abbr"] for _, r in known[["state", "state_abbr"]].drop_duplicates().iterrows()}
    pick_state = st.selectbox("State (optional, but it makes the estimate much tighter)", ["I don't know"] + sorted(state_names.values()))
    state_code = {v: k for k, v in state_names.items()}.get(pick_state)

if mode == "A real county":
    use_state = st.checkbox("Tell the model this county's state", value=True)
else:
    use_state = state_code is not None
which = "aware" if use_state else "blind"
model, q_lo, q_hi, med_pct_err = models[which]
x = make_features(pd.DataFrame([{**vals, "state": state_code if use_state else ""}]))
log_pred = float(model.predict(x)[0])
pred, low, high = np.exp(log_pred), np.exp(log_pred + q_lo), np.exp(log_pred + q_hi)

st.subheader("2. The estimate")
st.metric("Estimated tax for a typical home in the county ($ a year, the county median)", f"${pred:,.0f}")
st.markdown(f"**Likely range: ${low:,.0f} to ${high:,.0f}** (about 80% of the time the county's median falls in this range). "
            f"This is a range for the county's typical home, not for one home's bill. Treat the single number as a midpoint, not an answer.")
st.caption("Using the state: the estimate knows the state's tax rules, so the range is narrower." if use_state else
           "Not using the state: the range is wider because state tax rules are unknown. Choose a state above to tighten it.")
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
    b, a = models["blind"][3], models["aware"][3]
    st.markdown(
        f"- **Model:** ridge regression on the log of the tax, using home value, income, home age and population, "
        f"and the state when you give it. Trained on {len(known):,} counties.\n"
        f"- **Two numbers, for two different questions.**\n"
        f"  - *State not known (state-blind):* tested on states it had not seen, the typical miss was about 27% to 30% "
        f"(guessing one national figure misses by 58%), and only about 4 in 10 counties landed within 20% of the truth. "
        f"The range held the true tax for 82% of the held-out test counties. Across all counties in this app, the typical miss is {b:.0f}%.\n"
        f"  - *State known (state-aware):* the typical miss is about {a:.0f}%, and about 7 in 10 counties land within 20%. "
        f"The state-aware range is narrower, about 0.79 to 1.26 times the estimate, and held the true tax for about 80% of "
        f"counties that were not used to set it. This is a random-county check, so every state was in the training data.\n"
        f"- **Which to use:** if you know the state, use the state-aware number. The state-blind number is the cautious one for a place the model has not seen.\n"
        f"- **What the state-aware number does not tell you:** the county is new, but the state is not. It does not show how the model would do in a state that is missing from the data.\n"
        f"- **Main way the state-blind model fails:** state tax rules move a whole state's counties together. "
        f"A typical new state is off by about 35% in one direction. What to monitor: compare estimates with actual bills, state by state.\n"
        f"- **Decision rule:** if the top of the range would change your decision, get the county's actual tax rate before committing.\n"
        f"- **County median, not one home:** the target is the Census's median tax for a county, so the range is for the typical home. "
        f"Individual homes in a county vary around that median, and this data has no home-level taxes, so the range would be wider for one specific home by an amount I could not measure here.\n"
        f"- This predicts a tax; it does not explain why a tax is high or low.")
