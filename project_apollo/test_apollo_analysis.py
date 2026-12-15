from pathlib import Path

import pandas as pd

from apollo_analysis import (
    SAMPLE,
    create_mock_pdf_report,
    extract_funding_announcements,
    extract_pdf_manifest,
    funding_launch_analysis,
    parse_money,
    payload_regression,
    regulatory_forecast,
    score_sentiment,
)


def test_money_normalization():
    assert parse_money("raises $18 million") == 18_000_000
    assert parse_money("secures $1.5B") == 1_500_000_000


def test_html_extraction():
    frame = extract_funding_announcements(SAMPLE / "newspace_news_sample.html")
    assert len(frame) == 8
    assert frame["funding_amount_usd"].sum() == 402_000_000
    assert frame["company"].is_unique


def test_sentiment_direction():
    assert score_sentiment("strong successful progress") > 0
    assert score_sentiment("failed costly delay") < 0


def test_pdf_table_extraction(tmp_path):
    path = tmp_path / "industry_report.pdf"
    create_mock_pdf_report(path)
    frame = extract_pdf_manifest(path)
    assert len(frame) == 4
    assert frame["payload_kg"].sum() == 2160
    assert set(frame["page"]) == {1}
    assert set(frame["source_file"]) == {"industry_report.pdf"}


def test_models_return_finite_metrics(tmp_path, monkeypatch):
    import apollo_analysis

    monkeypatch.setattr(apollo_analysis, "OUTPUT", tmp_path)
    regulatory = pd.read_csv(SAMPLE / "regulatory_mentions_quarterly.csv")
    manifest = pd.read_csv(SAMPLE / "lunar_launch_manifest_2023.csv")
    funding = extract_funding_announcements(SAMPLE / "newspace_news_sample.html")
    forecast = regulatory_forecast(regulatory)
    payload = payload_regression(manifest)
    sentiment = funding_launch_analysis(funding, manifest)
    assert forecast["linear_mae"] >= 0
    assert 0 <= payload["r2"] <= 1
    assert -1 <= sentiment["spearman_correlation"] <= 1


def test_forecasts_do_not_use_holdout_observations(tmp_path, monkeypatch):
    import apollo_analysis

    monkeypatch.setattr(apollo_analysis, "OUTPUT", tmp_path)
    data = pd.read_csv(SAMPLE / "regulatory_mentions_quarterly.csv")
    original = regulatory_forecast(data)["data"]
    data.loc[data.index[-4:], "lunar_propellant_mentions"] += 1000
    changed = regulatory_forecast(data)["data"]
    for column in ["linear_prediction", "naive_prediction"]:
        pd.testing.assert_series_equal(original[column], changed[column])
    assert original["naive_prediction"].tolist() == [14] * 4
