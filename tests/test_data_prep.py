"""Unit tests for src/data_prep.py."""

import pandas as pd

from src.data_prep import (
    build_combined_text,
    extract_director,
    extract_year,
    parse_json_list,
    prepare_movies_dataframe,
)


def test_parse_json_list_valid():
    raw = '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
    assert parse_json_list(raw, "name") == ["Action", "Adventure"]
    assert parse_json_list(raw, "name", limit=1) == ["Action"]


def test_parse_json_list_invalid_or_empty():
    assert parse_json_list("") == []
    assert parse_json_list(None) == []
    assert parse_json_list("not-json") == []


def test_extract_director():
    crew = '[{"job": "Producer", "name": "Jane"}, {"job": "Director", "name": "Christopher Nolan"}]'
    assert extract_director(crew) == "Christopher Nolan"
    assert extract_director("[]") == ""


def test_extract_year():
    assert extract_year("2014-11-05") == 2014
    assert extract_year("") == 0
    assert extract_year(None) == 0


def test_prepare_movies_dataframe_dedup_and_drop_missing_overview():
    movies = pd.DataFrame(
        [
            {
                "id": 1,
                "title": "Inception",
                "original_title": "Inception",
                "original_language": "en",
                "overview": "A thief steals secrets through dreams.",
                "tagline": "Your mind is the scene of the crime.",
                "release_date": "2010-07-16",
                "runtime": 148,
                "vote_average": 8.4,
                "vote_count": 30000,
                "popularity": 90.0,
                "genres": '[{"name": "Sci-Fi"}, {"name": "Action"}]',
                "keywords": '[{"name": "dream"}, {"name": "heist"}]',
            },
            {
                "id": 1,  # duplicate id
                "title": "Inception",
                "original_title": "Inception",
                "original_language": "en",
                "overview": "A thief steals secrets through dreams.",
                "tagline": "",
                "release_date": "2010-07-16",
                "runtime": 148,
                "vote_average": 8.4,
                "vote_count": 30000,
                "popularity": 90.0,
                "genres": "[]",
                "keywords": "[]",
            },
            {
                "id": 2,
                "title": "No Overview Movie",
                "original_title": "No Overview Movie",
                "original_language": "en",
                "overview": "",
                "tagline": "",
                "release_date": "2020-01-01",
                "runtime": 90,
                "vote_average": 5.0,
                "vote_count": 10,
                "popularity": 1.0,
                "genres": "[]",
                "keywords": "[]",
            },
        ]
    )
    credits = pd.DataFrame(
        [
            {
                "movie_id": 1,
                "title": "Inception",
                "cast": '[{"name": "Leonardo DiCaprio"}, {"name": "Joseph Gordon-Levitt"}, {"name": "Elliot Page"}, {"name": "Tom Hardy"}]',
                "crew": '[{"job": "Director", "name": "Christopher Nolan"}]',
            }
        ]
    )

    cleaned = prepare_movies_dataframe(movies, credits)
    assert len(cleaned) == 1
    row = cleaned.iloc[0]
    assert row["title"] == "Inception"
    assert row["release_year"] == 2010
    assert row["director"] == "Christopher Nolan"
    assert row["cast"] == "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page"
    assert "Christopher Nolan" in row["combined_text"]
    assert "Sci-Fi, Action" in row["combined_text"]
