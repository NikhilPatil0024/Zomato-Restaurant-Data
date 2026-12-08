"""Unit tests for Zomato data cleaning and exploratory analysis."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_cleaning import clean_zomato_data
from src.eda_analysis import (
    compute_city_trends,
    compute_cuisine_popularity,
    compute_factor_insights,
    compute_overview_stats,
)


def _sample_raw_df() -> pd.DataFrame:
    """Build a small representative raw Zomato DataFrame with known anomalies."""
    return pd.DataFrame(
        [
            {
                "Restaurant ID": 1,
                "Restaurant Name": "  Spice Garden  ",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "Connaught Place",
                "Locality": "Connaught Place",
                "Locality Verbose": "Connaught Place, New Delhi",
                "Longitude": 77.21,
                "Latitude": 28.63,
                "Cuisines": "North Indian, Chinese, North Indian",
                "Average Cost for two": 800,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "Yes",
                "Has Online delivery": "Yes",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 2,
                "Aggregate rating": 4.2,
                "Rating color": "Green",
                "Rating text": "Very Good",
                "Votes": 320,
            },
            # Exact duplicate of row 1
            {
                "Restaurant ID": 1,
                "Restaurant Name": "  Spice Garden  ",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "Connaught Place",
                "Locality": "Connaught Place",
                "Locality Verbose": "Connaught Place, New Delhi",
                "Longitude": 77.21,
                "Latitude": 28.63,
                "Cuisines": "North Indian, Chinese, North Indian",
                "Average Cost for two": 800,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "Yes",
                "Has Online delivery": "Yes",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 2,
                "Aggregate rating": 4.2,
                "Rating color": "Green",
                "Rating text": "Very Good",
                "Votes": 320,
            },
            # Business-key duplicate with different Restaurant ID
            {
                "Restaurant ID": 2,
                "Restaurant Name": "Spice Garden",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "Connaught Place",
                "Locality": "Connaught Place",
                "Locality Verbose": "Connaught Place, New Delhi",
                "Longitude": 77.21,
                "Latitude": 28.63,
                "Cuisines": "North Indian, Chinese",
                "Average Cost for two": 800,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "Yes",
                "Has Online delivery": "Yes",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 2,
                "Aggregate rating": 4.2,
                "Rating color": "Green",
                "Rating text": "Very Good",
                "Votes": 320,
            },
            # Unrated + zero cost + zero coordinates + missing cuisines + mojibake city
            {
                "Restaurant ID": 3,
                "Restaurant Name": "Rio Bites",
                "Country Code": 30,
                "City": "Brasí_lia",
                "Address": "Rua 1",
                "Locality": "Centro",
                "Locality Verbose": "Centro, Brasí_lia",
                "Longitude": 0.0,
                "Latitude": 0.0,
                "Cuisines": np.nan,
                "Average Cost for two": 0,
                "Currency": "Brazilian Real(R$)",
                "Has Table booking": "No",
                "Has Online delivery": "No",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 1,
                "Aggregate rating": 0.0,
                "Rating color": "White",
                "Rating text": "Not rated",
                "Votes": 1,
            },
            # Philippines currency mislabeling
            {
                "Restaurant ID": 4,
                "Restaurant Name": "Manila Grill",
                "Country Code": 162,
                "City": "Makati City",
                "Address": "Ayala Ave",
                "Locality": "Makati",
                "Locality Verbose": "Makati, Makati City",
                "Longitude": 121.02,
                "Latitude": 14.55,
                "Cuisines": "Filipino, Asian",
                "Average Cost for two": 1200,
                "Currency": "Botswana Pula(P)",
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 3,
                "Aggregate rating": 4.5,
                "Rating color": "Dark Green",
                "Rating text": "Excellent",
                "Votes": 510,
            },
        ]
    )


class TestZomatoPipeline(unittest.TestCase):
    """Test suite covering data cleaning and EDA metrics."""

    def test_cleaning_handles_duplicates_nulls_and_inconsistencies(self) -> None:
        cleaned, report = clean_zomato_data(_sample_raw_df())

        self.assertEqual(report.raw_rows, 5)
        self.assertEqual(report.exact_duplicates_removed, 1)
        self.assertEqual(report.business_duplicates_removed, 1)
        self.assertEqual(len(cleaned), 3)

        self.assertIn("Switch to order menu", report.constant_columns_dropped)
        self.assertNotIn("Switch to order menu", cleaned.columns)

        # Cuisines deduped & missing filled
        self.assertEqual(cleaned.loc[0, "Restaurant Name"], "Spice Garden")
        self.assertEqual(cleaned.loc[0, "Cuisines"], "North Indian, Chinese")
        self.assertEqual(cleaned.loc[1, "Cuisines"], "Unknown")
        self.assertEqual(report.missing_cuisines_filled, 1)

        # Mojibake city & mislabeled Philippines currency fixed
        self.assertEqual(cleaned.loc[1, "City"], "Brasília")
        self.assertEqual(cleaned.loc[2, "Country"], "Philippines")
        self.assertEqual(cleaned.loc[2, "Currency"], "Philippine Peso(PHP)")

        # Sentinel zeros converted to NaN and unrated row flagged
        self.assertTrue(np.isnan(cleaned.loc[1, "avg_cost_for_two"]))
        self.assertTrue(np.isnan(cleaned.loc[1, "Latitude"]))
        self.assertFalse(bool(cleaned.loc[1, "is_rated"]))
        self.assertTrue(np.isnan(cleaned.loc[1, "rating_clean"]))

    def test_eda_aggregations_on_cleaned_sample(self) -> None:
        cleaned, _ = clean_zomato_data(_sample_raw_df())
        overview = compute_overview_stats(cleaned)
        self.assertEqual(overview["total_restaurants"], 3)
        self.assertEqual(overview["rated_count"], 2)
        self.assertEqual(overview["unrated_count"], 1)

        cuisines = compute_cuisine_popularity(cleaned, top_n=5)
        self.assertTrue({"North Indian", "Chinese", "Filipino", "Asian"}.issubset(set(cuisines["cuisine"])))

        cities = compute_city_trends(cleaned, top_n=5)
        self.assertEqual(len(cities), 3)

        factors = compute_factor_insights(cleaned)
        self.assertIn("spearman_correlation", factors)
        self.assertIn("online_delivery_india", factors)

    def test_processed_dataset_exists_and_is_clean(self) -> None:
        processed_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "zomato_cleaned.csv"
        if processed_path.exists():
            df = pd.read_csv(processed_path)
            self.assertEqual(len(df), 9551)
            self.assertEqual(int(df["Cuisines"].isna().sum()), 0)
            self.assertNotIn("Brasí_lia", set(df["City"]))
            self.assertIn("Brasília", set(df["City"]))
            self.assertEqual(int((df["avg_cost_for_two"] == 0).sum()), 0)


if __name__ == "__main__":
    unittest.main()
