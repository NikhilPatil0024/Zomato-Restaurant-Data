# Zomato Restaurant Data Analysis

Exploratory data analysis (EDA) of the Zomato restaurants dataset (9,551 restaurants across 15 countries and 141 cities) using **Python**, **Pandas**, **NumPy**, **Matplotlib**, and **Seaborn**.

## Project Objectives
- Perform exploratory data analysis on the Zomato dataset using **Pandas** and **NumPy**
- Clean data by handling missing values, duplicates, sentinel zeros, and inconsistent text/currency entries
- Visualize rating distributions, cuisine popularity, and city-wise trends with **Matplotlib** and **Seaborn**
- Derive actionable insights on factors influencing restaurant ratings and online ordering behavior

## Project Structure
```text
zomato-restaurant-analysis/
├── data/
│   ├── raw/
│   │   └── zomato.csv                # Raw Zomato dataset (9,551 rows x 21 cols)
│   └── cleaned/
│       └── zomato_cleaned.csv        # Cleaned, feature-engineered dataset
├── notebooks/
│    zomato_eda.ipynb              # Interactive walkthrough notebook
├── outputs/
│   ├── eda_summary.json              # Programmatic EDA metrics & correlations
│   └── insights_report.md            # Markdown report of verified findings
├── graphs and charts/
│       ├── 01_rating_distribution.png
│       ├── 02_top_cuisines.png
│       ├── 03_city_wise_trends.png
│       ├── 04_online_delivery_and_booking.png
│       └── 05_rating_factors_correlation.png
│   
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py              # Cleaning, deduplication, standardization
│   ├── eda_analysis.py               # Pandas/NumPy aggregations & factor analysis
│   └── visualizations.py             # Matplotlib/Seaborn figure generators
├── tests/
│   └── test_pipeline.py              # Unit tests for cleaning & EDA logic
├── main.py                           # End-to-end pipeline runner
└── requirements.txt
```

## Quick Start
```bash
# Run the full cleaning, EDA, visualization, and reporting pipeline
python main.py

# Run unit tests
python -m unittest discover -s tests -v
```

## Key Data Cleaning Steps
- **Encoding & label normalization**: Fixed mojibake city names (`Brasí_lia` → `Brasília`, `Sí£o Paulo` → `São Paulo`, `ÛÁstanbul` → `Istanbul`), standardized currencies (`Pounds(Œ£)` → `Pounds(£)`, `Emirati Diram(AED)` → `Emirati Dirham(AED)`), and corrected mislabeled Philippines currency (`Botswana Pula(P)` → `Philippine Peso(PHP)` for `Country Code == 162`).
- **Missing values & sentinel zeros**: Filled 9 missing `Cuisines` entries with `'Unknown'`; converted 18 zero-cost rows and 499 zero-coordinate rows to `NaN`.
- **Unrated listings separation**: Flagged 2,148 unrated restaurants (`Aggregate rating == 0.0`, 22.49%) with `is_rated` and `rating_clean` so unrated rows do not distort mean ratings (2.67 raw vs. 3.44 rated).
- **Zero-variance removal & deduplication**: Dropped constant column `Switch to order menu` and checked both exact and business-key (`Restaurant Name`, `City`, `Address`) duplicates.

## Key Insights Derived
- **Rating distribution**: Among the 7,403 rated restaurants, scores center around a mean of **3.44** (median **3.40**, IQR **0.80**), with `Average` (39.1%) and `Good` (22.0%) forming the largest categories.
- **Cuisine popularity vs. quality**: `North Indian` (3,960 listings, 41.5%), `Chinese` (2,733), and `Fast Food` (1,986) dominate volume, while `American` (3.76), `Italian` (3.75), `Continental` (3.71), and `Burger` (3.70) achieve higher mean ratings.
- **City-wise concentration**: Delhi-NCR dominates volume (`New Delhi`: 5,473, `Gurgaon`: 1,118, `Noida`: 1,080), while smaller Indian tier-2 cities in the sample (e.g., `Lucknow`: 4.20, `Guwahati`: 4.19, `Ahmedabad`: 4.16) and `Abu Dhabi` (4.30) show higher average ratings among curated listings.
- **Factors influencing ratings**: Customer engagement (`log(Votes + 1)`, Spearman r = **0.682**) and dining tier (`cost_for_two_inr`, r = **0.430**; `Price range`, r = **0.402**) correlate most strongly with higher ratings—mean ratings climb steadily from **3.24** (Price Range 1) to **3.89** (Price Range 4).
- **Online ordering behavior**: In India, mid-range restaurants adopt online delivery most heavily (**44.8%** in Price Range 2 and **35.8%** in Price Range 3 vs. **16.3%** in budget and **11.1%** in luxury dining). Delivery-enabled restaurants receive nearly 6× higher median votes (**77** vs. **13**) and have far fewer unrated listings (**4.0%** vs. **32.8%**).
