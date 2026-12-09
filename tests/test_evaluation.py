"""src/models/evaluation.py: splits, price errors, common-row comparison."""
import numpy as np
import pandas as pd
import pytest

from src.models import evaluation as ev
from src.pricing import black76

DAY = 86_400_000


def ms(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def test_monthly_splits_expanding_with_embargo():
    t = pd.Series([ms("2026-01-05"), ms("2026-01-31 12:00"), ms("2026-02-01"), ms("2026-02-20"),
                   ms("2026-03-01 00:00:01")])
    splits = list(ev.monthly_splits(t))
    assert [m for m, _, _ in splits] == ["2026-02", "2026-03"]           # first month never tested
    _, tr, te = splits[0]
    assert te.tolist() == [False, False, True, True, False]
    assert tr.tolist() == [True, False, False, False, False]             # 31 Jan 12:00 in the embargo
    _, tr, te = splits[1]
    assert tr.tolist() == [True, True, True, True, False] and te.tolist() == [False] * 4 + [True]
    for _, tr, te in splits:                                              # train always before test
        assert t[tr].max() < t[te].min() - DAY


def test_price_errors_match_black76():
    df = pd.DataFrame({"F": [100.0, 100.0], "K": [110.0, 90.0], "T": [0.1, 0.1],
                       "is_call": [True, False], "price": [0.01, 0.02]})
    sig = np.array([0.6, np.nan])
    coin, usd = ev.price_errors(df, sig)
    want = black76.price(100.0, 110.0, 0.1, 0.6, True) / 100.0 - 0.01
    assert coin[0] == pytest.approx(want) and usd[0] == pytest.approx(want * 100.0)
    assert np.isnan(coin[1]) and np.isnan(usd[1])


def test_models_compared_only_on_common_rows():
    n = 6
    t = [ms("2026-01-10")] * 2 + [ms("2026-02-10")] * 4
    df = pd.DataFrame({"trade_id": range(n), "currency": "BTC", "t": t, "K": 100.0, "is_call": True,
                       "price": 0.05, "F": 100.0, "T": 0.1, "k": 0.0, "iv": 0.5,
                       "a": [0.5, 0.5, 0.51, np.nan, 0.52, 0.53],
                       "b": [0.5, 0.5, 0.55, 0.55, np.nan, 0.45]})
    err, cov = ev.run(df, [ev.ColumnModel("A", "a"), ev.ColumnModel("B", "b")])
    assert set(err["month"]) == {"2026-02"}
    assert (err.groupby("model").size() == 2).all()                      # rows 2 and 5 only
    c = cov.iloc[0]
    assert c["test_rows"] == 4 and c["common_rows"] == 2
    assert c["coverage_A"] == 0.75 and c["coverage_B"] == 0.75 and c["coverage_common"] == 0.5
    s = ev.summarize(err, ["currency"]).set_index("model")
    assert s.loc["A", "mae_vp"] == pytest.approx((1 + 3) / 2)
    assert s.loc["B", "bias_vp"] == pytest.approx((5 - 5) / 2)
