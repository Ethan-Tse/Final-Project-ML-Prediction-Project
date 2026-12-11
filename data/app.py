"""Streamlit app (milestone 3: a title and one chart).
Run it with:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "acs_county.csv"
STATE_ABBR = {"01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
              "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
              "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
              "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
              "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
              "56": "WY", "72": "PR"}


@st.cache_data
def load_data():
    d = pd.read_csv(DATA, dtype={"state": str, "county": str, "geoid": str})
    d["state_abbr"] = d["state"].map(STATE_ABBR).fillna(d["state"])
    return d.dropna(subset=["median_re_tax", "median_home_value"])


st.set_page_config(page_title="County property tax", layout="centered")
st.title("What do homeowners pay in property tax?")
st.caption("Median real estate taxes paid by owner-occupied homes, U.S. counties. Source: American Community Survey 5-year "
           "estimates, 2023 release (U.S. Census Bureau). Work in progress for ECON 3916: the prediction model comes next.")

df = load_data()
choice = st.selectbox("Highlight a state", ["(none)"] + sorted(df["state_abbr"].unique()))

fig, ax = plt.subplots(figsize=(7, 4.6))
ax.scatter(df["median_home_value"], df["median_re_tax"], s=7, color="#BBBBBB", label="all counties")
if choice != "(none)":
    sub = df[df["state_abbr"] == choice]
    ax.scatter(sub["median_home_value"], sub["median_re_tax"], s=16, color="#C44E52", label=f"{choice} ({len(sub)} counties)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set(xlabel="median home value ($, log scale)", ylabel="median real estate tax ($ a year, log scale)")
ax.set_title("Where a county sits depends on its state as well as its home values", fontsize=10)
ax.legend(fontsize=8)
st.pyplot(fig)
st.caption("Each dot is a county. Taxes at the very top ($10,000+) and bottom ($200 or less) are limits, not exact values.")
