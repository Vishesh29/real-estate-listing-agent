import pandas as pd
import pytest

from real_estate_agent.data import (
    filter_listings,
    get_cities,
    get_regions,
    load_listings,
)


@pytest.fixture
def listings_csv(tmp_path):
    path = tmp_path / "listings.csv"
    pd.DataFrame(
        [
            {"location": "Palm Hills, 6th of October, Giza", "price": 100},
            {"location": "New Cairo, Cairo", "price": 200},
            {"location": "Palm Hills, 6th of October, Giza", "price": 300},
            {"location": None, "price": 400},
            {"location": "Single location", "price": 500},
            {"location": "Hacienda Waters, Qesm Ad Dabaah, North Coast", "price": 600},
        ]
    ).to_csv(path, index=False)
    return path


def test_load_listings_normalizes_location_and_derives_city_region(
    listings_csv,
):
    listings = load_listings(listings_csv)

    assert listings.loc[0, "city"] == "6th of October"
    assert listings.loc[0, "region"] == "Giza"
    assert listings.loc[1, "city"] == "New Cairo"
    assert listings.loc[1, "region"] == "Cairo"
    assert listings.loc[3, "city"] == ""
    assert listings.loc[3, "region"] == ""
    assert listings.loc[4, "city"] == "Single location"
    assert listings.loc[4, "region"] == "Single location"
    assert listings.loc[5, "city"] == "Qesm Ad Dabaah"
    assert listings.loc[5, "region"] == "North Coast"


def test_filter_listings_is_case_insensitive_and_handles_empty_filters(
    listings_csv,
):
    listings = load_listings(listings_csv)

    matches = filter_listings(listings, "gIzA", "6TH OF OCTOBER", top_k=1)

    assert len(matches) == 1
    assert matches.iloc[0]["price"] == 100
    assert filter_listings(listings, "", "6th of October").empty
    assert filter_listings(listings, "Giza", " ").empty
    assert filter_listings(listings, "Giza", "Unknown City").empty


def test_dropdown_catalogs_are_unique_and_exclude_missing_locations(
    listings_csv,
):
    listings = load_listings(listings_csv)

    assert get_regions(listings) == ["Giza", "Cairo", "Single location", "North Coast"]
    assert get_cities(listings, "gIzA") == ["6th of October"]
    assert get_cities(listings, "Unknown") == []