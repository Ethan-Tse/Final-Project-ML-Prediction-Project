# Final-Project-ML-Prediction-Project
# Clustering Economies with K-Means

## Objective
I grouped 209 countries by ten development indicators with K-Means, and checked how many groups the data support and how the groups compare with the World Bank's income groups.

## Methodology
- Loaded ten World Bank development indicators, dropped the World Bank's regional and income-group aggregates, and kept 209 countries; 18.2% of the Gini values had to be filled with the median.
- Standardized the indicators and fitted K-Means with K=4, giving clusters of 53, 11, 51 and 94 countries.
- Compared K from 2 to 10 with the elbow and the silhouette. The silhouette was highest at K=2 (0.2729), against 0.2065 at K=4.
- Drew the clusters on two principal components, which keep 54.8% of the variance.
- Compared the clusters with the World Bank's income groups in a cross-tabulation.
- Wrote my own prompt asking an AI for a function that chooses K by silhouette, went 1 round, and checked it against my numbers.

## Key Findings
- The silhouette is highest at K=2, and even there it is only 0.2729, so the groups are not well separated. Development is a continuum, and the clusters cut it into pieces.
- One cluster matches an income group closely: 50 of its 51 countries are High-income. The 94-country cluster mixes 27 High-income and 50 Upper-Middle-income economies, and 15 of those 27 had at least one value filled with the median, which pulls them toward the middle.
- My function chose the same K as Step 4 (2 for K from 2 to 10, and 4 for K from 3 to 10) and matched every silhouette, 0% apart. Changing one setting, `n_init` from 'auto' to 10, changed the silhouette for every K from 3 to 10 and moved the choice from 4 to 5, so the choice of K depends on where K-Means starts.
