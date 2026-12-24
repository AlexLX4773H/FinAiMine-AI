import pytest
from pydantic import BaseModel, ValidationError

from api import schemas
from api.schemas import MarketOverview, Me, StockRow

STOCK_ROW_NULLABLE = [
    "date",
    "close",
    "change",
    "ret_1d_pct",
    "ret_1w_pct",
    "ret_1m_pct",
    "ret_1y_pct",
    "excess_1d_pts",
    "excess_1m_pts",
    "rsi_14",
    "delivery_pct",
    "delivery_avg_20_pct",
    "pe",
    "market_cap",
    "volatility_20d_pct",
    "pos_52w",
    "above_sma_200",
]


def _stock_row_payload() -> dict:
    payload = {
        "symbol": "RELIANCE",
        "ticker": "RELIANCE.NS",
        "name": "Reliance Industries",
        "delivery_spike": False,
        "sentiment_7d": {"bullish": 0, "bearish": 0, "neutral": 0, "avg": None},
        "model": None,
        "spark_30": [],
    }
    payload.update({field: None for field in STOCK_ROW_NULLABLE})
    return payload


def test_stock_row_rejects_unknown_field():
    with pytest.raises(ValidationError):
        StockRow(**_stock_row_payload(), surprise=1)


def test_stock_row_allows_nulls_everywhere_contract_allows():
    row = StockRow(**_stock_row_payload())
    assert all(getattr(row, field) is None for field in STOCK_ROW_NULLABLE)
    assert row.model is None
    assert row.sentiment_7d.avg is None


def test_stock_row_spark_allows_null_entries():
    payload = _stock_row_payload() | {"spark_30": [1.0, None, 3.0]}
    assert StockRow(**payload).spark_30 == [1.0, None, 3.0]


def test_stock_row_requires_non_nullable_fields():
    payload = _stock_row_payload()
    del payload["symbol"]
    with pytest.raises(ValidationError):
        StockRow(**payload)


def test_me_role_is_restricted():
    assert Me(username="a@b.c", role="viewer", predictions=False).role == "viewer"
    assert Me(username="a@b.c", role="writer", predictions=True).role == "writer"
    with pytest.raises(ValidationError):
        Me(username="a@b.c", role="owner", predictions=True)
    with pytest.raises(ValidationError):
        Me(username="a@b.c", role="viewer")


def test_market_overview_allows_null_model():
    ov = MarketOverview(
        as_of=None,
        source="gold_stock_features,gold_sentiment_agg,silver_fundamentals",
        nifty={"close": None, "change": None, "change_pct": None, "date": None, "bars_1y": []},
        breadth={"up": 0, "down": 0, "unchanged": 0, "missing": 0, "delivery_spikes": 0},
        movers={"gainers": [], "losers": [], "delivery_spikes": [], "most_news": []},
        map=[],
        sentiment={
            "last_session": {"bullish": 0, "bearish": 0, "neutral": 0},
            "daily_14": [],
            "most_covered": [],
        },
        model=None,
    )
    assert ov.model is None


def test_every_contract_model_forbids_extra_fields():
    models = [
        obj
        for obj in vars(schemas).values()
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == schemas.__name__
    ]
    assert models
    assert all(m.model_config.get("extra") == "forbid" for m in models)
