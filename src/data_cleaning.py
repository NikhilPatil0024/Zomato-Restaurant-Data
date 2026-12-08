"""Data loading, auditing, cleaning, and feature engineering for the Zomato dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COUNTRY_CODE_MAP: dict[int, str] = {
    1: "India",
    14: "Australia",
    30: "Brazil",
    37: "Canada",
    94: "Indonesia",
    148: "New Zealand",
    162: "Philippines",
    166: "Qatar",
    184: "Singapore",
    189: "South Africa",
    191: "Sri Lanka",
    208: "Turkey",
    214: "UAE",
    215: "United Kingdom",
    216: "United States",
}

CITY_FIX_MAP: dict[str, str] = {
    "Brasí_lia": "Brasília",
    "Sí£o Paulo": "São Paulo",
    "ÛÁstanbul": "Istanbul",
}

CURRENCY_FIX_MAP: dict[str, str] = {
    "Pounds(Œ£)": "Pounds(£)",
    "Emirati Diram(AED)": "Emirati Dirham(AED)",
    "NewZealand($)": "New Zealand($)",
}

# Approximate INR conversion multipliers for cross-country cost comparison (Price range 1-4 is preferred).
CURRENCY_TO_INR: dict[str, float] = {
    "Indian Rupees(Rs.)": 1.0,
    "Dollar($)": 83.0,
    "Pounds(£)": 105.0,
    "Brazilian Real(R$)": 16.5,
    "Rand(R)": 4.5,
    "Emirati Dirham(AED)": 22.6,
    "New Zealand($)": 50.0,
    "Turkish Lira(TL)": 2.6,
    "Philippine Peso(PHP)": 1.48,
    "Indonesian Rupiah(IDR)": 0.0052,
    "Qatari Rial(QR)": 22.8,
    "Sri Lankan Rupee(LKR)": 0.27,
}

RATING_ORDER: list[str] = [
    "Not rated",
    "Poor",
    "Average",
    "Good",
    "Very Good",
    "Excellent",
]


@dataclass
class CleaningReport:
    """Summary of transformations applied during data cleaning."""

    raw_rows: int
    raw_cols: int
    cleaned_rows: int
    cleaned_cols: int
    exact_duplicates_removed: int
    business_duplicates_removed: int
    missing_cuisines_filled: int
    zero_costs_replaced_with_nan: int
    zero_coordinates_replaced_with_nan: int
    unrated_restaurants: int
    cities_standardized: int
    currencies_standardized: int
    constant_columns_dropped: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return report fields as a JSON-serializable dictionary."""
        return {
            "raw_rows": int(self.raw_rows),
            "raw_cols": int(self.raw_cols),
            "cleaned_rows": int(self.cleaned_rows),
            "cleaned_cols": int(self.cleaned_cols),
            "exact_duplicates_removed": int(self.exact_duplicates_removed),
            "business_duplicates_removed": int(self.business_duplicates_removed),
            "missing_cuisines_filled": int(self.missing_cuisines_filled),
            "zero_costs_replaced_with_nan": int(self.zero_costs_replaced_with_nan),
            "zero_coordinates_replaced_with_nan": int(self.zero_coordinates_replaced_with_nan),
            "unrated_restaurants": int(self.unrated_restaurants),
            "cities_standardized": int(self.cities_standardized),
            "currencies_standardized": int(self.currencies_standardized),
            "constant_columns_dropped": list(self.constant_columns_dropped),
        }


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw Zomato CSV using ISO-8859-1 encoding with UTF-8 fallback."""
    path = Path(csv_path)
    try:
        return pd.read_csv(path, encoding="ISO-8859-1")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8")


def _clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip surrounding whitespace and collapse internal multi-spaces in text columns."""
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        mask = df[col].notna()
        df.loc[mask, col] = (
            df.loc[mask, col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
    return df


def _standardize_cuisines(series: pd.Series) -> pd.Series:
    """Normalize comma-separated cuisine lists (strip items, drop empty tokens)."""
    def _normalize_entry(val: Any) -> str:
        if pd.isna(val) or not str(val).strip():
            return "Unknown"
        tokens = [item.strip() for item in str(val).split(",") if item.strip()]
        # Preserve original order while removing accidental duplicate cuisines per restaurant
        deduped = list(dict.fromkeys(tokens))
        return ", ".join(deduped) if deduped else "Unknown"

    return series.apply(_normalize_entry)


def clean_zomato_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Clean raw Zomato restaurant data and engineer analysis-ready columns.

    Steps performed:
    1. Trim whitespace and normalize inconsistent encodings/labels in City & Currency.
    2. Fix mislabeled Philippines currency (`Botswana Pula(P)` -> `Philippine Peso(PHP)`).
    3. Drop zero-variance constant columns (e.g., `Switch to order menu`).
    4. Remove exact duplicate rows and duplicate Restaurant IDs / name+address records.
    5. Fill missing `Cuisines` with `'Unknown'` and normalize comma-separated lists.
    6. Convert sentinel zeros in `Average Cost for two` and `Latitude`/`Longitude` to `NaN`.
    7. Separate unrated entries (`Aggregate rating == 0.0`) via `is_rated` and `rating_clean`.
    8. Map `Country Code` -> `Country` and add boolean delivery/booking flags & cost features.
    """
    df = raw_df.copy()
    raw_rows, raw_cols = df.shape

    df = _clean_text_columns(df)

    # 1. Exact and business-key deduplication
    before_exact = len(df)
    df = df.drop_duplicates()
    exact_duplicates_removed = before_exact - len(df)

    before_biz = len(df)
    if "Restaurant ID" in df.columns:
        df = df.drop_duplicates(subset=["Restaurant ID"], keep="first")
    dedup_keys = [c for c in ["Restaurant Name", "City", "Address"] if c in df.columns]
    if len(dedup_keys) == 3:
        df = df.drop_duplicates(subset=dedup_keys, keep="first")
    business_duplicates_removed = before_biz - len(df)

    # 2. Drop constant (zero-variance) columns
    constant_cols = [
        col for col in df.columns
        if df[col].nunique(dropna=False) <= 1
    ]
    if constant_cols:
        df = df.drop(columns=constant_cols)

    # 3. Standardize mojibake / inconsistent city and currency labels
    cities_standardized = int(df["City"].isin(CITY_FIX_MAP).sum())
    df["City"] = df["City"].replace(CITY_FIX_MAP)

    currencies_standardized = int(df["Currency"].isin(CURRENCY_FIX_MAP).sum())
    df["Currency"] = df["Currency"].replace(CURRENCY_FIX_MAP)

    # Country Code 162 is Philippines; raw CSV mistakenly tags it as Botswana Pula(P)
    philippines_mask = (df["Country Code"] == 162) & (df["Currency"] == "Botswana Pula(P)")
    if philippines_mask.any():
        currencies_standardized += int(philippines_mask.sum())
        df.loc[philippines_mask, "Currency"] = "Philippine Peso(PHP)"

    # 4. Country mapping
    df["Country"] = df["Country Code"].map(COUNTRY_CODE_MAP).fillna("Other")

    # 5. Missing & inconsistent Cuisines
    missing_cuisines_filled = int(df["Cuisines"].isna().sum())
    df["Cuisines"] = _standardize_cuisines(df["Cuisines"])
    df["cuisine_count"] = np.where(
        df["Cuisines"] == "Unknown",
        0,
        df["Cuisines"].str.split(", ").str.len(),
    )
    df["primary_cuisine"] = df["Cuisines"].str.split(", ").str[0]

    # 6. Sentinel zeros -> NaN for cost & coordinates
    zero_cost_mask = df["Average Cost for two"] <= 0
    zero_costs_replaced = int(zero_cost_mask.sum())
    df["avg_cost_for_two"] = df["Average Cost for two"].astype(float)
    df.loc[zero_cost_mask, "avg_cost_for_two"] = np.nan

    zero_coord_mask = (df["Latitude"] == 0) | (df["Longitude"] == 0)
    zero_coords_replaced = int(zero_coord_mask.sum())
    df.loc[df["Latitude"] == 0, "Latitude"] = np.nan
    df.loc[df["Longitude"] == 0, "Longitude"] = np.nan

    # Approximate INR equivalent for cross-country comparison
    fx_rates = df["Currency"].map(CURRENCY_TO_INR)
    df["cost_for_two_inr"] = (df["avg_cost_for_two"] * fx_rates).round(2)

    # 7. Ratings & Votes
    df["is_rated"] = (df["Aggregate rating"] > 0) & (df["Rating text"] != "Not rated")
    unrated_restaurants = int((~df["is_rated"]).sum())
    df["rating_clean"] = np.where(df["is_rated"], df["Aggregate rating"], np.nan)
    df["Rating text"] = pd.Categorical(df["Rating text"], categories=RATING_ORDER, ordered=True)

    # 8. Boolean operational flags
    for raw_col, clean_col in [
        ("Has Online delivery", "has_online_delivery"),
        ("Has Table booking", "has_table_booking"),
        ("Is delivering now", "is_delivering_now"),
    ]:
        if raw_col in df.columns:
            df[clean_col] = df[raw_col].str.lower().eq("yes")

    df = df.reset_index(drop=True)

    report = CleaningReport(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        cleaned_rows=len(df),
        cleaned_cols=df.shape[1],
        exact_duplicates_removed=exact_duplicates_removed,
        business_duplicates_removed=business_duplicates_removed,
        missing_cuisines_filled=missing_cuisines_filled,
        zero_costs_replaced_with_nan=zero_costs_replaced,
        zero_coordinates_replaced_with_nan=zero_coords_replaced,
        unrated_restaurants=unrated_restaurants,
        cities_standardized=cities_standardized,
        currencies_standardized=currencies_standardized,
        constant_columns_dropped=constant_cols,
    )
    return df, report
