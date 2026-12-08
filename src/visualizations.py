"""Matplotlib and Seaborn visualizations for Zomato restaurant EDA."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.eda_analysis import compute_city_trends, compute_cuisine_popularity

PALETTE_PRIMARY = "#E23744"  # Zomato-inspired crimson
PALETTE_SECONDARY = "#2D3748"
PALETTE_ACCENT = "#2B6CB0"
PALETTE_TEAL = "#2F855A"


def _configure_theme() -> None:
    """Apply consistent publication-style Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 200,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_rating_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot numerical rating histogram (rated restaurants) and rating category breakdown."""
    _configure_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    rated = df.loc[df["is_rated"], "rating_clean"]
    sns.histplot(
        rated,
        bins=np.arange(1.75, 5.05, 0.2),
        kde=True,
        color=PALETTE_PRIMARY,
        edgecolor="white",
        ax=axes[0],
    )
    axes[0].axvline(rated.mean(), color=PALETTE_SECONDARY, linestyle="--", linewidth=1.6,
                    label=f"Mean: {rated.mean():.2f}")
    axes[0].axvline(rated.median(), color=PALETTE_ACCENT, linestyle=":", linewidth=1.8,
                    label=f"Median: {rated.median():.2f}")
    axes[0].set_title("Aggregate Rating Distribution (Rated Restaurants)")
    axes[0].set_xlabel("Aggregate Rating")
    axes[0].set_ylabel("Number of Restaurants")
    axes[0].legend(frameon=True)

    order = ["Not rated", "Poor", "Average", "Good", "Very Good", "Excellent"]
    counts = df["Rating text"].value_counts().reindex(order).fillna(0)
    bar_colors = ["#A0AEC0", "#E53E3E", "#DD6B20", "#D69E2E", "#38A169", "#2F855A"]
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=bar_colors,
        legend=False,
        ax=axes[1],
    )
    total = len(df)
    for idx, val in enumerate(counts.values):
        axes[1].text(idx, val + total * 0.012, f"{int(val):,}\n({val / total * 100:.1f}%)",
                     ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, counts.max() * 1.18)
    axes[1].set_title("Restaurant Count by Rating Category (All Entries)")
    axes[1].set_xlabel("Rating Category")
    axes[1].set_ylabel("Number of Restaurants")

    fig.suptitle("Zomato Rating Distributions", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = output_dir / "01_rating_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cuisine_popularity(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot top 15 most popular cuisines alongside their mean rating."""
    _configure_theme()
    top_cuisines = compute_cuisine_popularity(df, top_n=15)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    y_order = top_cuisines["cuisine"].tolist()

    sns.barplot(
        data=top_cuisines,
        y="cuisine",
        x="restaurant_count",
        color=PALETTE_PRIMARY,
        order=y_order,
        ax=axes[0],
    )
    for idx, row in top_cuisines.iterrows():
        axes[0].text(row["restaurant_count"] + 45, idx, f"{int(row['restaurant_count']):,}",
                     va="center", fontsize=8.5)
    axes[0].set_xlim(0, top_cuisines["restaurant_count"].max() * 1.15)
    axes[0].set_title("Top 15 Cuisines by Restaurant Count", pad=12)
    axes[0].set_xlabel("Number of Restaurants")
    axes[0].set_ylabel("Cuisine")

    sns.barplot(
        data=top_cuisines,
        y="cuisine",
        x="mean_rating",
        color=PALETTE_ACCENT,
        order=y_order,
        ax=axes[1],
    )
    overall_mean = float(df.loc[df["is_rated"], "rating_clean"].mean())
    axes[1].axvline(
        overall_mean,
        color=PALETTE_SECONDARY,
        linestyle="--",
        linewidth=1.5,
        label=f"Overall Rated Mean ({overall_mean:.2f})",
    )
    for idx, row in top_cuisines.iterrows():
        axes[1].text(
            row["mean_rating"] - 0.06,
            idx,
            f"{row['mean_rating']:.2f}",
            va="center",
            ha="right",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, 4.35)
    axes[1].set_title("Mean Rating Across Top 15 Cuisines", pad=12)
    axes[1].set_xlabel("Mean Aggregate Rating (Rated Only)")
    axes[1].set_ylabel("")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=True)

    fig.suptitle("Cuisine Popularity and Rating Comparison", fontsize=15, fontweight="bold", y=1.04)
    fig.tight_layout()
    out_path = output_dir / "02_top_cuisines.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_city_wise_trends(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot top cities by restaurant volume, mean rating, and online delivery rate."""
    _configure_theme()
    top_cities = compute_city_trends(df, top_n=12)
    city_order = top_cities["City"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.0), sharey=True)

    sns.barplot(
        data=top_cities,
        y="City",
        x="restaurant_count",
        color=PALETTE_PRIMARY,
        order=city_order,
        ax=axes[0],
    )
    axes[0].set_xscale("log")
    for idx, row in top_cities.iterrows():
        axes[0].text(row["restaurant_count"] * 1.12, idx, f"{int(row['restaurant_count']):,}",
                     va="center", fontsize=8.5)
    axes[0].set_xlim(10, top_cities["restaurant_count"].max() * 2.5)
    axes[0].set_title("Restaurant Count (Log Scale)")
    axes[0].set_xlabel("Restaurants (log scale)")
    axes[0].set_ylabel("City")

    sns.barplot(
        data=top_cities,
        y="City",
        x="mean_rating",
        color=PALETTE_ACCENT,
        order=city_order,
        ax=axes[1],
    )
    for idx, row in top_cities.iterrows():
        axes[1].text(row["mean_rating"] + 0.05, idx, f"{row['mean_rating']:.2f}",
                     va="center", fontsize=8.5)
    axes[1].set_xlim(0, 4.9)
    axes[1].set_title("Mean Rating (Rated Only)")
    axes[1].set_xlabel("Mean Aggregate Rating")
    axes[1].set_ylabel("")

    sns.barplot(
        data=top_cities,
        y="City",
        x="online_delivery_pct",
        color=PALETTE_TEAL,
        order=city_order,
        ax=axes[2],
    )
    for idx, row in top_cities.iterrows():
        axes[2].text(row["online_delivery_pct"] + 1.2, idx, f"{row['online_delivery_pct']:.1f}%",
                     va="center", fontsize=8.5)
    axes[2].set_xlim(0, 75)
    axes[2].set_title("Online Delivery Adoption (%)")
    axes[2].set_xlabel("Share Offering Online Delivery (%)")
    axes[2].set_ylabel("")

    fig.suptitle("City-Wise Restaurant Volume, Ratings, and Online Delivery Trends",
                 fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = output_dir / "03_city_wise_trends.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_online_delivery_and_booking(df: pd.DataFrame, output_dir: Path) -> Path:
    """Visualize how online delivery and table booking relate to ratings and price range."""
    _configure_theme()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    india_rated = df.loc[(df["Country"] == "India") & df["is_rated"]].copy()
    sns.boxplot(
        data=india_rated,
        x="Has Online delivery",
        y="rating_clean",
        hue="Has Online delivery",
        palette={"No": "#A0AEC0", "Yes": PALETTE_PRIMARY},
        legend=False,
        width=0.5,
        ax=axes[0],
    )
    axes[0].set_title("India: Rating by Online Delivery")
    axes[0].set_xlabel("Has Online Delivery")
    axes[0].set_ylabel("Aggregate Rating (Rated)")

    india_all = df.loc[df["Country"] == "India"].copy()
    delivery_by_price = (
        india_all.groupby("Price range", as_index=False)["has_online_delivery"]
        .mean()
        .assign(pct=lambda d: d["has_online_delivery"] * 100)
    )
    sns.barplot(
        data=delivery_by_price,
        x="Price range",
        y="pct",
        color=PALETTE_TEAL,
        ax=axes[1],
    )
    for idx, row in delivery_by_price.iterrows():
        axes[1].text(idx, row["pct"] + 1.2, f"{row['pct']:.1f}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, delivery_by_price["pct"].max() * 1.2)
    axes[1].set_title("India: Online Delivery by Price Range")
    axes[1].set_xlabel("Price Range (1 = Budget, 4 = Fine Dining)")
    axes[1].set_ylabel("Online Delivery Adoption (%)")

    rated_all = df.loc[df["is_rated"]].copy()
    sns.violinplot(
        data=rated_all,
        x="Has Table booking",
        y="rating_clean",
        hue="Has Table booking",
        palette={"No": "#CBD5E0", "Yes": PALETTE_ACCENT},
        legend=False,
        inner="quartile",
        ax=axes[2],
    )
    axes[2].set_title("Global: Rating by Table Booking")
    axes[2].set_xlabel("Has Table Booking")
    axes[2].set_ylabel("Aggregate Rating (Rated)")

    fig.suptitle("Online Ordering Behavior and Table Booking vs. Ratings",
                 fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = output_dir / "04_online_delivery_and_booking.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rating_factors_correlation(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot correlation heatmap and Votes/Price Range relationships with rating."""
    _configure_theme()
    rated = df.loc[df["is_rated"]].copy()
    rated["log_votes"] = np.log1p(rated["Votes"])
    rated["online_delivery"] = rated["has_online_delivery"].astype(int)
    rated["table_booking"] = rated["has_table_booking"].astype(int)

    cols = {
        "rating_clean": "Rating",
        "log_votes": "Log(Votes+1)",
        "Price range": "Price Range",
        "cost_for_two_inr": "Cost (INR)",
        "cuisine_count": "Cuisine Count",
        "online_delivery": "Online Delivery",
        "table_booking": "Table Booking",
    }
    corr = rated[list(cols.keys())].rename(columns=cols).corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Spearman Correlation Matrix (Rated Restaurants)")

    sns.boxplot(
        data=rated,
        x="Price range",
        y="rating_clean",
        hue="Price range",
        palette="YlOrRd",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Aggregate Rating Distribution by Price Range")
    axes[1].set_xlabel("Price Range (1 = Lowest, 4 = Highest)")
    axes[1].set_ylabel("Aggregate Rating")

    fig.suptitle("Key Factors Associated with Restaurant Ratings",
                 fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = output_dir / "05_rating_factors_correlation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_visualizations(df: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Generate and save all EDA charts to the specified directory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_rating_distribution(df, out_dir),
        plot_cuisine_popularity(df, out_dir),
        plot_city_wise_trends(df, out_dir),
        plot_online_delivery_and_booking(df, out_dir),
        plot_rating_factors_correlation(df, out_dir),
    ]
