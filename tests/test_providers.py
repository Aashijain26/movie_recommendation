"""Unit tests for src/providers.py."""

from src.providers import get_watch_providers, parse_region_providers


def test_parse_region_providers_extracts_flatrate_and_rent():
    payload = {
        "results": {
            "IN": {
                "link": "https://www.themoviedb.org/movie/157336/watch?locale=IN",
                "flatrate": [
                    {"provider_name": "Netflix"},
                    {"provider_name": "Amazon Prime Video"},
                    {"provider_name": "Netflix"},
                ],
                "rent": [{"provider_name": "Apple TV"}],
            }
        }
    }
    parsed = parse_region_providers(payload, region="IN")
    assert parsed["flatrate"] == ["Netflix", "Amazon Prime Video"]
    assert parsed["rent"] == ["Apple TV"]
    assert "themoviedb.org" in parsed["link"]


def test_parse_region_providers_missing_region():
    assert parse_region_providers({"results": {}}, region="IN") == {
        "flatrate": [],
        "rent": [],
        "link": None,
    }


def test_get_watch_providers_without_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("TMDB_API_KEY", "")
    monkeypatch.setattr("src.providers.PROVIDER_CACHE_PATH", tmp_path / "cache.json")
    res = get_watch_providers(157336, region="IN")
    assert res == {"flatrate": [], "rent": [], "link": None}
