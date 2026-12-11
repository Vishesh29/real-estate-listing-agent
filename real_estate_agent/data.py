from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd


def _parse_location(location: object) -> tuple[str, str]:
    if pd.isna(location):
        return "", ""

    parts = [part.strip() for part in str(location).split(",") if part.strip()]
    if not parts:
        return "", ""

    city = parts[-2] if len(parts) > 2 else parts[0]
    return city, parts[-1]


def load_listings(path: str | Path) -> pd.DataFrame:
    listings = pd.read_csv(path)
    listings.columns = [str(column).strip().lower() for column in listings.columns]

    if "location" not in listings.columns:
        raise ValueError("Listings CSV must include a 'location' column.")

    locations = listings["location"].map(_parse_location)
    return listings.assign(
        city=locations.map(lambda location: location[0]),
        region=locations.map(lambda location: location[1]),
    )


def filter_listings(
    listings: pd.DataFrame,
    region: str | None,
    city: str | None,
    top_k: int = 10,
    requirements: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not region or not region.strip() or not city or not city.strip():
        return listings.iloc[0:0].copy()

    region_matches = listings["region"].str.contains(
        region.strip(), case=False, na=False, regex=False
    )
    city_matches = listings["city"].str.contains(
        city.strip(), case=False, na=False, regex=False
    )
    matches = listings.loc[region_matches & city_matches].copy()
    criteria = requirements or {}

    for field in ("bedrooms", "bathrooms"):
        value = criteria.get(field)
        if value is not None:
            if field not in matches.columns:
                return matches.iloc[0:0].copy()
            numeric_values = pd.to_numeric(matches[field], errors="coerce")
            matches = matches.loc[numeric_values.eq(value)]

    min_price = criteria.get("min_price")
    max_price = criteria.get("max_price")
    if min_price is not None or max_price is not None:
        if "price" not in matches.columns:
            return matches.iloc[0:0].copy()
        prices = _numeric_values(matches["price"])
        if min_price is not None:
            matches = matches.loc[prices.ge(min_price)]
            prices = prices.loc[matches.index]
        if max_price is not None:
            matches = matches.loc[prices.le(max_price)]

    property_type = criteria.get("property_type")
    if property_type:
        if "type" not in matches.columns:
            return matches.iloc[0:0].copy()
        type_matches = matches["type"].astype(str).str.contains(
            str(property_type).strip(), case=False, na=False, regex=False
        )
        matches = matches.loc[type_matches]

    required_terms = criteria.get("required_terms", [])
    if required_terms:
        text_columns = [
            column
            for column in ("location", "type", "description")
            if column in matches.columns
        ]
        if not text_columns:
            return matches.iloc[0:0].copy()
        property_text = matches[text_columns].fillna("").astype(str).agg(" ".join, axis=1)
        for term in required_terms:
            term_matches = property_text.str.contains(
                str(term).strip(), case=False, na=False, regex=False
            )
            matches = matches.loc[term_matches]
            property_text = property_text.loc[matches.index]

    return matches.head(top_k).copy()


def _numeric_values(values: pd.Series) -> pd.Series:
    normalized = values.astype(str).str.replace(",", "", regex=False)
    numeric_text = normalized.str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(numeric_text, errors="coerce")


def get_regions(listings: pd.DataFrame) -> list[str]:
    return _unique_nonempty_values(listings["region"])


def get_cities(listings: pd.DataFrame, region: str | None) -> list[str]:
    if not region or not region.strip():
        return []

    normalized_regions = listings["region"].fillna("").str.strip()
    matches = normalized_regions.str.casefold() == region.strip().casefold()
    return _unique_nonempty_values(listings.loc[matches, "city"])


def _unique_nonempty_values(values: pd.Series) -> list[str]:
    cleaned = values.dropna().map(lambda value: str(value).strip())
    return cleaned.loc[cleaned.ne("")].drop_duplicates().tolist()