"""End-to-end entry point for Zomato Restaurant Data Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data_cleaning import clean_zomato_data, load_raw_data
from src.eda_analysis import run_full_eda
from src.visualizations import generate_all_visualizations


def _build_insights_markdown(cleaning_dict: dict[str, Any], eda: dict[str, Any]) -> str:
    """Render an empirical insights summary markdown report from computed EDA metrics."""
    ov = eda["overview"]
    top_cuisines = eda["top_cuisines"][:5]
    top_cities = eda["top_cities"][:5]
    factors = eda["factors"]
    spearman = factors["spearman_correlation"]["rating_clean"]

    cuisine_lines = "\n".join(
        f"- **{c['cuisine']}**: {c['restaurant_count']:,} restaurants "
        f"({c['share_of_restaurants_pct']}%), mean rating {c['mean_rating']:.2f}, "
        f"online delivery {c['online_delivery_pct']:.1f}%"
        for c in top_cuisines
    )
    city_lines = "\n".join(
        f"- **{c['City']}** ({c['Country']}): {c['restaurant_count']:,} restaurants, "
        f"mean rating {c['mean_rating']:.2f}, online delivery {c['online_delivery_pct']:.1f}%"
        for c in top_cities
    )
    price_lines = "\n".join(
        f"- **Price Range {p['Price range']}**: {p['restaurant_count']:,} restaurants, "
        f"mean rating {p['mean_rating']:.2f}, median votes {int(p['median_votes'])}, "
        f"online delivery {p['online_delivery_pct']:.1f}%, table booking {p['table_booking_pct']:.1f}%"
        for p in factors["price_range_breakdown"]
    )
    india_delivery = {row["Has Online delivery"]: row for row in factors["online_delivery_india"]}
    yes_in = india_delivery.get("Yes", {})
    no_in = india_delivery.get("No", {})

    table_map = {row["Has Table booking"]: row for row in factors["table_booking_impact"]}
    yes_tb = table_map.get("Yes", {})
    no_tb = table_map.get("No", {})

    return f"""# Zomato Restaurant Data Analysis — Insights Report

## 1. Data Cleaning Summary
- **Raw dataset shape**: {cleaning_dict['raw_rows']:,} rows x {cleaning_dict['raw_cols']} columns
- **Cleaned dataset shape**: {cleaning_dict['cleaned_rows']:,} rows x {cleaning_dict['cleaned_cols']} columns
- **Duplicates removed**: {cleaning_dict['exact_duplicates_removed']} exact, {cleaning_dict['business_duplicates_removed']} business-key
- **Missing `Cuisines` filled**: {cleaning_dict['missing_cuisines_filled']} (set to `'Unknown'`)
- **Sentinel zeros converted to `NaN`**: {cleaning_dict['zero_costs_replaced_with_nan']} zero costs, {cleaning_dict['zero_coordinates_replaced_with_nan']} zero coordinates
- **Standardized labels**: {cleaning_dict['cities_standardized']} mojibake city names, {cleaning_dict['currencies_standardized']} currency labels (including Philippines currency fix)
- **Zero-variance columns dropped**: {', '.join(cleaning_dict['constant_columns_dropped']) or 'None'}
- **Unrated listings flagged**: {cleaning_dict['unrated_restaurants']:,} ({ov['unrated_pct']}%) with `Aggregate rating == 0.0` separated via `is_rated`

## 2. Rating Distribution & Overview
- **Coverage**: {ov['total_restaurants']:,} restaurants across **{ov['total_countries']} countries** and **{ov['total_cities']} cities** ({ov['india_share_pct']}% in India).
- **Rating bias from unrated rows**: Raw mean rating is **{ov['raw_mean_rating']:.2f}**, whereas among the {ov['rated_count']:,} rated restaurants, mean rating is **{ov['rated_mean_rating']:.2f}** (median **{ov['rated_median_rating']:.2f}**, IQR **{ov['rated_iqr_rating']:.2f}**).

## 3. Top Cuisines
{cuisine_lines}

## 4. City-Wise Trends (Top 5 by Volume)
{city_lines}

## 5. Factors Influencing Ratings & Online Ordering Behavior
- **Strongest Spearman correlations with `rating_clean`**:
  - `log(Votes + 1)`: **{spearman['log_votes']:.3f}**
  - `Price range`: **{spearman['Price range']:.3f}**
  - `cost_for_two_inr`: **{spearman['cost_for_two_inr']:.3f}**
  - `has_table_booking`: **{spearman['table_booking_int']:.3f}**
  - `cuisine_count`: **{spearman['cuisine_count']:.3f}**
  - `has_online_delivery`: **{spearman['online_delivery_int']:.3f}**
- **Price Range Tier Effects**:
{price_lines}
- **Online Ordering Behavior (India)**:
  - Restaurants **with online delivery** ({yes_in.get('restaurant_count', 0):,}) average **{yes_in.get('mean_rating_rated', 0):.2f}** rating with median **{int(yes_in.get('median_votes_all', 0))}** votes and only **{yes_in.get('unrated_pct', 0):.1f}%** unrated.
  - Restaurants **without online delivery** ({no_in.get('restaurant_count', 0):,}) average **{no_in.get('mean_rating_rated', 0):.2f}** rating with median **{int(no_in.get('median_votes_all', 0))}** votes and **{no_in.get('unrated_pct', 0):.1f}%** unrated.
  - Mid-tier restaurants (Price Range 2 & 3) adopt online delivery most heavily, whereas budget (Price Range 1) and luxury dining (Price Range 4) lag behind.
- **Table Booking**:
  - Restaurants offering table booking ({yes_tb.get('restaurant_count', 0):,}) average **{yes_tb.get('mean_rating_rated', 0):.2f}** rating and median **{int(yes_tb.get('median_votes_all', 0))}** votes vs. **{no_tb.get('mean_rating_rated', 0):.2f}** rating and **{int(no_tb.get('median_votes_all', 0))}** votes without table booking.
"""


def main() -> None:
    """Execute cleaning, EDA, visualization, and report generation."""
    base_dir = Path(__file__).resolve().parent
    raw_path = base_dir / "data" / "raw" / "zomato.csv"
    processed_path = base_dir / "data" / "processed" / "zomato_cleaned.csv"
    figures_dir = base_dir / "outputs" / "figures"
    summary_path = base_dir / "outputs" / "eda_summary.json"
    report_path = base_dir / "outputs" / "insights_report.md"

    raw_df = load_raw_data(raw_path)
    cleaned_df, cleaning_report = clean_zomato_data(raw_df)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_path, index=False, encoding="utf-8")

    eda_results = run_full_eda(cleaned_df)
    cleaning_dict = cleaning_report.to_dict()

    payload = {
        "cleaning_report": cleaning_dict,
        "eda": eda_results,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    saved_charts = generate_all_visualizations(cleaned_df, figures_dir)
    report_path.write_text(_build_insights_markdown(cleaning_dict, eda_results), encoding="utf-8")

    print("Pipeline completed successfully.")
    print(f"Cleaned dataset: {processed_path} ({len(cleaned_df):,} rows)")
    print(f"EDA summary JSON: {summary_path}")
    print(f"Insights report: {report_path}")
    for chart in saved_charts:
        print(f"Saved chart: {chart}")


if __name__ == "__main__":
    main()
