econ3916-final-project
## Video
https://youtu.be/ao1aeCdH49k?si=7hdo5JPkASzc29Fr

## Live dashboard
https://final-project-ml-prediction-project-9vjpyym4xqpkfnm7mwrozo.streamlit.app/#what-property-tax-will-homeowners-pay-in-a-county

## Results: two numbers for two questions

The model predicts the median real estate tax a homeowner pays in a U.S. county, from four facts (home value, household income, home age, population). I report two results, because the answer depends on whether the user knows the state.

| | State not known (state-blind) | State known (state-aware) |
|---|---|---|
| How it was tested | Whole states held out, so the model had never seen the state | Random counties held out; every state is in the training data |
| Typical miss (median % error) | about 27 to 30% on the 11 held-out test states (about 25% in cross-validation on all counties) | about 11 to 12% in cross-validation |
| Counties within 20% of the truth | about 4 in 10 | about 7 in 10 |
| Likely range (80%) | about 0.6 to 1.6 times the estimate; held the true tax for 82% of the held-out test counties | about 0.79 to 1.26 times the estimate; held the true tax for about 78 to 82% of counties not used to set it |

- A tax advisor or someone moving almost always knows the state, so the state-aware number is the better guide for them. The state-blind number is the cautious one for a place the model has not seen, and it shows how much of the error comes from state tax rules.
- The state-aware test is a random-county split. It shows how well the model does on a new county in a known state, not in a state missing from the data.
- The dashboard has an optional State input. With a state it uses the state-aware model and the narrower range. Without one it uses the state-blind model and the wider range.
- The target is the Census's median tax for a county, so the estimate and range describe the typical home in a county, not one homeowner's bill. Individual homes vary around the median, and this data has no home-level taxes, so I did not measure how much wider the range would be for a single home.
- This is prediction, not causation.

# Data

County-level data for the property-tax prediction project. One row is one U.S. county or county equivalent (3,222 rows).

## Files

| File | What it is |
|---|---|
| `acs_county.csv` | The merged data the notebooks read. Census "no estimate" codes are turned into missing values, and open-ended medians (such as `10,000+` or `1939-`) are turned into their limit and flagged. |
| `ACS_DOWNLOAD.txt` | Provenance: the release, the target table and the tables used. |
| `acs_county_model.csv` | The modelling data written by the EDA notebook: counties with a target, implausible values removed, log columns added. |

## Source

U.S. Census Bureau, downloaded by hand from data.census.gov on December 3, 2026:

- American Community Survey (ACS) 5-year estimates, 2023 release: **B25103** (median real estate taxes paid, the target), **B25077** (median home value), **B19013** (median household income) and **B25035** (median year structure built).
- 2020 Decennial Census table **P1**, used only for total population (`P1_001N`). It is a different survey from the ACS, and the ACS now uses Connecticut planning regions where the 2020 Census used counties, so the nine planning regions have no population.

The tables were merged on the county code with a short Python script.

## Columns

| Column | Source | Meaning |
|---|---|---|
| `median_re_tax` | ACS B25103 | **Target.** Median real estate taxes paid by owner-occupied housing units ($ a year) |
| `median_re_tax_moe` | ACS B25103 | Margin of error of the target (90% confidence) |
| `median_home_value` | ACS B25077 | Median home value, owner-occupied units ($) |
| `median_hh_income` | ACS B19013 | Median household income ($) |
| `median_year_built` | ACS B25035 | Median year the housing structures were built |
| `population` | Census 2020 P1 | Total population |
| `state`, `county`, `geoid` | | State and county FIPS codes; `geoid` is the five-digit county code |
| `*_open_high`, `*_open_low` | | True where the Census shows the median as an open-ended top (for example `10,000+` or `1939-`) or bottom (for example `200-`) category, so the number is a limit, not an estimate |

## Notes

- A missing value means the Census published no estimate for that county. 11 counties have no target value.
- 16 counties have a median tax shown as `10,000+` and 21 as `200-`, so the target is cut off at both ends.
- Estimates for small counties have large margins of error; see the EDA notebook.
