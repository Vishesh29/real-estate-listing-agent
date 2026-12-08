from pathlib import Path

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
    return listings.loc[region_matches & city_matches].head(top_k).copy()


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