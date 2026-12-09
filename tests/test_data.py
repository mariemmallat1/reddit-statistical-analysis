"""Tests simples du chargement des données. Lancer avec : pytest"""
import pandas as pd

from src.data import add_features, add_target, clean_data, load_clean_data


def test_load_clean_data_has_expected_columns():
    df = load_clean_data()
    for col in ["Score", "Media_Type", "year", "title_length", "log_score"]:
        assert col in df.columns
    assert len(df) > 5000


def test_clean_data_removes_duplicates():
    df = pd.DataFrame({"Score": [1, 1, None], "Text": ["a", "a", "b"]})
    assert len(clean_data(df)) == 1


def test_add_target_is_balanced_around_median():
    df = load_clean_data()
    df, threshold = add_target(df)
    assert threshold == df["Score"].median()
    assert 0.45 < df["top_half"].mean() < 0.55


def test_add_features_title_length():
    df = pd.DataFrame({
        "Text": ["Hello world"], "Score": [100], "URL": ["https://i.redd.it/x.jpg"],
        "Timestamp": [pd.Timestamp("2020-05-02 14:00")], "Day_of_Week": ["Saturday"],
    })
    out = add_features(df)
    assert out.loc[0, "title_length"] == 11
    assert out.loc[0, "title_words"] == 2
    assert out.loc[0, "is_weekend"] == 1
    assert out.loc[0, "domain"] == "i.redd.it"
