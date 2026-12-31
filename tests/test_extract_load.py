"""Unit and idempotency tests for the Commodities EL pipeline."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from src.extract_load import (
    fetch_all_commodities,
    fetch_commodity_history,
    load_raw_data_to_postgres,
)


def _sample_market_df(symbol: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-10-10", "2024-10-11"]),
            "Open": [75.0, 76.0],
            "High": [77.0, 78.0],
            "Low": [74.0, 75.5],
            "Close": [76.5, 77.25],
            "Volume": [100000, 120000],
            "symbol": [symbol, symbol],
        }
    )


def test_fetch_commodity_history_attaches_symbol() -> None:
    raw = _sample_market_df("CL=F").drop(columns=["symbol"]).set_index("Date")
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = raw

    with patch("src.extract_load.yf.Ticker", return_value=mock_ticker):
        df = fetch_commodity_history("CL=F", period="5d", interval="1d")

    assert len(df) == 2
    assert list(df["symbol"].unique()) == ["CL=F"]
    assert "Date" in df.columns


def test_fetch_commodity_history_handles_empty_response() -> None:
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = pd.DataFrame()

    with patch("src.extract_load.yf.Ticker", return_value=mock_ticker):
        df = fetch_commodity_history("INVALID", period="5d", interval="1d")

    assert df.empty


def test_fetch_all_commodities_concatenates_multiple_symbols() -> None:
    with patch(
        "src.extract_load.fetch_commodity_history",
        side_effect=lambda sym, **_: _sample_market_df(sym),
    ):
        df = fetch_all_commodities(["CL=F", "GC=F", "SI=F"])

    assert len(df) == 6
    assert set(df["symbol"].unique()) == {"CL=F", "GC=F", "SI=F"}


def test_fetch_all_commodities_raises_when_all_fail() -> None:
    with patch(
        "src.extract_load.fetch_commodity_history",
        side_effect=RuntimeError("Upstream unavailable"),
    ):
        with pytest.raises(ValueError, match="Failed to retrieve market data"):
            fetch_all_commodities(["CL=F"])


def test_load_raw_data_is_idempotent() -> None:
    db_url = os.getenv("TEST_DATABASE_URL", "sqlite:///:memory:")
    engine = create_engine(db_url)
    schema = "public" if db_url.startswith("postgresql") else None

    df = pd.concat([_sample_market_df("CL=F"), _sample_market_df("GC=F")], ignore_index=True)

    # Running load twice must replace cleanly without duplicating rows
    load_raw_data_to_postgres(df, table_name="commodities_test", schema=schema, engine=engine)
    load_raw_data_to_postgres(df, table_name="commodities_test", schema=schema, engine=engine)

    table_ref = f"{schema}.commodities_test" if schema else "commodities_test"
    with engine.connect() as conn:
        count = conn.execute(text(f"SELECT COUNT(*) FROM {table_ref}")).scalar()

    assert count == len(df)
