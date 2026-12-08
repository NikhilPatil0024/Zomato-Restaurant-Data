"""Exploratory data analysis computations using Pandas and NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_overview_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute high-level dataset summary statistics."""
    rated = df.loc[df["is_rated"], "rating_clean"]
    return {
        "total_restaurants": int(len(df)),
        "total_countries": int(df["Country"].nunique()),
        "total_cities": int(df["City"].nunique()),
        "rated_count": int(df["is_rated"].sum()),
        "unrated_count": int((~df["is_rated"]).sum()),
        "unrated_pct": round(float((~df["is_rated"]).mean() * 100), 2),
        "raw_mean_rating": round(float(df["Aggregate rating"].mean()), 3),
        "rated_mean_rating": round(float(rated.mean()), 3),
        "rated_median_rating": round(float(rated.median()), 3),
        "rated_std_rating": round(float(rated.std()), 3),
        "rated_iqr_rating": round(float(np.percentile(rated, 75) - np.percentile(rated, 25)), 3),
        "online_delivery_pct": round(float(df["has_online_delivery"].mean() * 100), 2),
        "table_booking_pct": round(float(df["has_table_booking"].mean() * 100), 2),
        "median_votes_all": int(df["Votes"].median()),
        "median_votes_rated": int(df.loc[df["is_rated"], "Votes"].median()),
        "india_share_pct": round(float((df["Country"] == "India").mean() * 100), 2),
    }


def compute_rating_distribution(df: pd.DataFrame) -> dict[str, Any]:
    """Compute rating category counts and numerical quantiles."""
    rating_text_counts = (
        df["Rating text"]
        .value_counts(sort=False)
        .rename_axis("rating_text")
        .reset_index(name="count")
    )
    rating_text_counts["percentage"] = (
        rating_text_counts["count"] / len(df) * 100
    ).round(2)

    rated_scores = df.loc[df["is_rated"], "rating_clean"]
    quantiles = {
        "min": float(rated_scores.min()),
        "p25": float(np.percentile(rated_scores, 25)),
        "median": float(np.percentile(rated_scores, 50)),
        "p75": float(np.percentile(rated_scores, 75)),
        "p90": float(np.percentile(rated_scores, 90)),
        "max": float(rated_scores.max()),
    }
    return {
        "rating_text_breakdown": rating_text_counts.to_dict(orient="records"),
        "rated_quantiles": quantiles,
    }


def compute_cuisine_popularity(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    Explode multi-cuisine strings and summarize popularity, ratings, and delivery rates.
    """
    valid = df.loc[df["Cuisines"] != "Unknown", [
        "Restaurant ID",
        "Cuisines",
        "rating_clean",
        "is_rated",
        "Votes",
        "cost_for_two_inr",
        "has_online_delivery",
    ]].copy()

    valid["cuisine"] = valid["Cuisines"].str.split(", ")
    exploded = valid.explode("cuisine")

    summary = (
        exploded.groupby("cuisine", as_index=False)
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            rated_count=("is_rated", "sum"),
            mean_rating=("rating_clean", "mean"),
            median_votes=("Votes", "median"),
            median_cost_inr=("cost_for_two_inr", "median"),
            online_delivery_pct=("has_online_delivery", lambda s: float(s.mean() * 100)),
        )
        .sort_values(["restaurant_count", "mean_rating"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["share_of_restaurants_pct"] = (
        summary["restaurant_count"] / len(df) * 100
    ).round(2)
    summary["mean_rating"] = summary["mean_rating"].round(2)
    summary["online_delivery_pct"] = summary["online_delivery_pct"].round(2)
    return summary


def compute_city_trends(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Summarize city-wise restaurant volume, rating, cost, and ordering behavior."""
    summary = (
        df.groupby(["City", "Country"], as_index=False)
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            rated_count=("is_rated", "sum"),
            mean_rating=("rating_clean", "mean"),
            median_rating=("rating_clean", "median"),
            median_votes=("Votes", "median"),
            median_cost_inr=("cost_for_two_inr", "median"),
            online_delivery_pct=("has_online_delivery", lambda s: float(s.mean() * 100)),
            table_booking_pct=("has_table_booking", lambda s: float(s.mean() * 100)),
        )
        .sort_values("restaurant_count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["unrated_pct"] = (
        (summary["restaurant_count"] - summary["rated_count"]) / summary["restaurant_count"] * 100
    ).round(2)
    for col in ["mean_rating", "median_rating", "online_delivery_pct", "table_booking_pct"]:
        summary[col] = summary[col].round(2)
    return summary


def compute_factor_insights(df: pd.DataFrame) -> dict[str, Any]:
    """
    Analyze factors influencing restaurant ratings and online ordering behavior.
    """
    analysis_df = df.copy()
    analysis_df["log_votes"] = np.log1p(analysis_df["Votes"])
    analysis_df["online_delivery_int"] = analysis_df["has_online_delivery"].astype(int)
    analysis_df["table_booking_int"] = analysis_df["has_table_booking"].astype(int)

    rated_df = analysis_df.loc[analysis_df["is_rated"]].copy()

    corr_cols = [
        "rating_clean",
        "Votes",
        "log_votes",
        "Price range",
        "cost_for_two_inr",
        "cuisine_count",
        "online_delivery_int",
        "table_booking_int",
    ]
    pearson_corr = rated_df[corr_cols].corr(method="pearson").round(3)
    spearman_corr = rated_df[corr_cols].corr(method="spearman").round(3)

    # Price range breakdown
    price_summary = (
        analysis_df.groupby("Price range", as_index=False)
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            rated_count=("is_rated", "sum"),
            mean_rating=("rating_clean", "mean"),
            median_votes=("Votes", "median"),
            median_cost_inr=("cost_for_two_inr", "median"),
            online_delivery_pct=("has_online_delivery", lambda s: float(s.mean() * 100)),
            table_booking_pct=("has_table_booking", lambda s: float(s.mean() * 100)),
        )
    )
    for col in ["mean_rating", "online_delivery_pct", "table_booking_pct"]:
        price_summary[col] = price_summary[col].round(2)

    # Online delivery impact (overall and India-only to avoid geographic confounding)
    def _delivery_group_stats(sub: pd.DataFrame) -> list[dict[str, Any]]:
        grouped = (
            sub.groupby("Has Online delivery", as_index=False)
            .agg(
                restaurant_count=("Restaurant ID", "count"),
                unrated_pct=("is_rated", lambda s: round(float((~s).mean() * 100), 2)),
                mean_rating_rated=("rating_clean", lambda s: round(float(s.mean()), 3)),
                median_rating_rated=("rating_clean", lambda s: round(float(s.median()), 2)),
                median_votes_all=("Votes", "median"),
                mean_price_range=("Price range", lambda s: round(float(s.mean()), 2)),
                median_cost_inr=("cost_for_two_inr", "median"),
            )
        )
        return grouped.to_dict(orient="records")

    india_df = analysis_df.loc[analysis_df["Country"] == "India"]

    # Table booking impact
    table_booking_stats = (
        analysis_df.groupby("Has Table booking", as_index=False)
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            unrated_pct=("is_rated", lambda s: round(float((~s).mean() * 100), 2)),
            mean_rating_rated=("rating_clean", lambda s: round(float(s.mean()), 3)),
            median_votes_all=("Votes", "median"),
            mean_price_range=("Price range", lambda s: round(float(s.mean()), 2)),
            median_cost_inr=("cost_for_two_inr", "median"),
        )
        .to_dict(orient="records")
    )

    # Cuisine count (menu breadth) impact
    analysis_df["cuisine_bucket"] = np.where(
        analysis_df["cuisine_count"] >= 4, "4+", analysis_df["cuisine_count"].astype(str)
    )
    cuisine_breadth_stats = (
        analysis_df.loc[analysis_df["cuisine_count"] > 0]
        .groupby("cuisine_bucket", as_index=False)
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            mean_rating_rated=("rating_clean", lambda s: round(float(s.mean()), 3)),
            median_votes=("Votes", "median"),
            online_delivery_pct=("has_online_delivery", lambda s: round(float(s.mean() * 100), 2)),
        )
        .to_dict(orient="records")
    )

    # Country-level online delivery adoption
    country_delivery = (
        analysis_df.groupby("Country", as_index=False)
        .agg(
            restaurant_count=("Restaurant ID", "count"),
            online_delivery_pct=("has_online_delivery", lambda s: round(float(s.mean() * 100), 2)),
            mean_rating_rated=("rating_clean", lambda s: round(float(s.mean()), 2)),
        )
        .sort_values("restaurant_count", ascending=False)
        .to_dict(orient="records")
    )

    return {
        "pearson_correlation": pearson_corr.to_dict(),
        "spearman_correlation": spearman_corr.to_dict(),
        "price_range_breakdown": price_summary.to_dict(orient="records"),
        "online_delivery_overall": _delivery_group_stats(analysis_df),
        "online_delivery_india": _delivery_group_stats(india_df),
        "table_booking_impact": table_booking_stats,
        "cuisine_breadth_impact": cuisine_breadth_stats,
        "country_delivery_adoption": country_delivery,
    }


def run_full_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Run all EDA aggregations and return a structured results dictionary."""
    return {
        "overview": compute_overview_stats(df),
        "rating_distribution": compute_rating_distribution(df),
        "top_cuisines": compute_cuisine_popularity(df, top_n=15).to_dict(orient="records"),
        "top_cities": compute_city_trends(df, top_n=15).to_dict(orient="records"),
        "factors": compute_factor_insights(df),
    }
