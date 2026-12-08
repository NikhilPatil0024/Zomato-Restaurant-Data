# Zomato Restaurant Data Analysis — Insights Report

## 1. Data Cleaning Summary
- **Raw dataset shape**: 9,551 rows x 21 columns
- **Cleaned dataset shape**: 9,551 rows x 30 columns
- **Duplicates removed**: 0 exact, 0 business-key
- **Missing `Cuisines` filled**: 9 (set to `'Unknown'`)
- **Sentinel zeros converted to `NaN`**: 18 zero costs, 499 zero coordinates
- **Standardized labels**: 54 mojibake city names, 122 currency labels (including Philippines currency fix)
- **Zero-variance columns dropped**: Switch to order menu
- **Unrated listings flagged**: 2,148 (22.49%) with `Aggregate rating == 0.0` separated via `is_rated`

## 2. Rating Distribution & Overview
- **Coverage**: 9,551 restaurants across **15 countries** and **141 cities** (90.59% in India).
- **Rating bias from unrated rows**: Raw mean rating is **2.67**, whereas among the 7,403 rated restaurants, mean rating is **3.44** (median **3.40**, IQR **0.80**).

## 3. Top Cuisines
- **North Indian**: 3,960 restaurants (41.46%), mean rating 3.30, online delivery 28.8%
- **Chinese**: 2,733 restaurants (28.61%), mean rating 3.28, online delivery 32.5%
- **Fast Food**: 1,986 restaurants (20.79%), mean rating 3.26, online delivery 33.2%
- **Mughlai**: 994 restaurants (10.41%), mean rating 3.27, online delivery 40.2%
- **Italian**: 764 restaurants (8.0%), mean rating 3.75, online delivery 36.8%

## 4. City-Wise Trends (Top 5 by Volume)
- **New Delhi** (India): 5,473 restaurants, mean rating 3.30, online delivery 27.2%
- **Gurgaon** (India): 1,118 restaurants, mean rating 3.33, online delivery 38.0%
- **Noida** (India): 1,080 restaurants, mean rating 3.16, online delivery 33.7%
- **Faridabad** (India): 251 restaurants, mean rating 3.10, online delivery 13.9%
- **Ghaziabad** (India): 25 restaurants, mean rating 3.10, online delivery 40.0%

## 5. Factors Influencing Ratings & Online Ordering Behavior
- **Strongest Spearman correlations with `rating_clean`**:
  - `log(Votes + 1)`: **0.682**
  - `Price range`: **0.402**
  - `cost_for_two_inr`: **0.430**
  - `has_table_booking`: **0.126**
  - `cuisine_count`: **0.116**
  - `has_online_delivery`: **-0.039**
- **Price Range Tier Effects**:
- **Price Range 1**: 4,444 restaurants, mean rating 3.24, median votes 8, online delivery 15.8%, table booking 0.0%
- **Price Range 2**: 3,113 restaurants, mean rating 3.38, median votes 51, online delivery 41.3%, table booking 7.7%
- **Price Range 3**: 1,408 restaurants, mean rating 3.78, median votes 199, online delivery 29.2%, table booking 45.7%
- **Price Range 4**: 586 restaurants, mean rating 3.89, median votes 171, online delivery 9.0%, table booking 46.8%
- **Online Ordering Behavior (India)**:
  - Restaurants **with online delivery** (2,423) average **3.37** rating with median **77** votes and only **4.0%** unrated.
  - Restaurants **without online delivery** (6,229) average **3.34** rating with median **13** votes and **32.8%** unrated.
  - Mid-tier restaurants (Price Range 2 & 3) adopt online delivery most heavily, whereas budget (Price Range 1) and luxury dining (Price Range 4) lag behind.
- **Table Booking**:
  - Restaurants offering table booking (1,158) average **3.59** rating and median **152** votes vs. **3.41** rating and **24** votes without table booking.
