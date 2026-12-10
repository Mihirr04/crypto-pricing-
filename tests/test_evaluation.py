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
    err, cov = ev.run(df, [ev.ColumnModel("A", "a"), ev.ColumnModel("B", "b")], log=lambda m: None)
    assert list(err["month"].astype(str).unique()) == ["2026-02"]
    assert len(err) == 2                                                  # rows 2 and 5 only
    np.testing.assert_allclose(err["vp__A"], [1.0, 3.0], rtol=1e-6)
    c = cov.iloc[0]
    assert c["test_rows"] == 4 and c["common_rows"] == 2
    assert c["coverage_A"] == 0.75 and c["coverage_B"] == 0.75 and c["coverage_common"] == 0.5
    s = ev.summarize(err, ["currency"]).set_index("model")
    assert s.loc["A", "mae_vp"] == pytest.approx((1 + 3) / 2)
    assert s.loc["B", "bias_vp"] == pytest.approx((5 - 5) / 2)
    o = ev.summarize(err, [])
    assert list(o["model"]) == ["A", "B"] and (o["n"] == 2).all()


def test_seed_aggregation_and_gain_criterion():
    tab = pd.DataFrame({"model": ["ridge", "mlp_s0", "mlp_s1", "mlp_s2"],
                        "mae_vp": [1.0, 0.90, 0.92, 0.91], "n": 10})
    for c in ("medae_vp", "bias_vp", "mae_coin", "medae_coin", "mae_usd", "medae_usd"):
        tab[c] = 0.0
    tab["all"] = "all"
    a = ev.aggregate_seeds(tab, ["all"]).set_index("model")
    assert a.loc["mlp", "mae_vp"] == pytest.approx(0.91) and a.loc["mlp", "seeds"] == 3
    assert a.loc["mlp", "mae_vp_seed_std"] == pytest.approx(0.01)
    assert a.loc["ridge", "mae_vp_seed_std"] == 0.0
    g = ev.gain_vs(tab, [], "mlp", "ridge").iloc[0]
    assert g["gain_mean"] == pytest.approx(0.09) and bool(g["exceeds_seed_noise"])
    tab.loc[tab["model"] == "mlp_s2", "mae_vp"] = 1.05                   # one seed loses
    assert not bool(ev.gain_vs(tab, [], "mlp", "ridge").iloc[0]["exceeds_seed_noise"])
    assert ev.seed_family("smile_mlp_s12") == "smile_mlp" and ev.seed_family("flat_atm") == "flat_atm"


def test_gain_criterion_with_seeded_reference():
    # ref with 3 seeds: every better seed must beat every ref seed; noise = hypot of seed stds.
    tab = pd.DataFrame({"model": ["lin_s0", "lin_s1", "lin_s2", "mlp_s0", "mlp_s1", "mlp_s2"],
                        "mae_vp": [1.00, 1.02, 1.01, 0.90, 0.92, 0.91]})
    g = ev.gain_vs(tab, [], "mlp", "lin").iloc[0]
    assert g["ref_mae_vp"] == pytest.approx(1.01) and g["gain_mean"] == pytest.approx(0.10)
    assert g["gain_min"] == pytest.approx(1.00 - 0.92)
    assert g["ref_seed_std"] == pytest.approx(0.01) and bool(g["exceeds_seed_noise"])
    tab.loc[tab["model"] == "lin_s0", "mae_vp"] = 0.915                 # one ref seed beats one mlp seed
    assert not bool(ev.gain_vs(tab, [], "mlp", "lin").iloc[0]["exceeds_seed_noise"])
    # Large ref seed spread: all pairs positive but mean gain < 2 * hypot(sd_b, sd_r).
    tab = pd.DataFrame({"model": ["lin_s0", "lin_s1", "lin_s2", "mlp_s0", "mlp_s1", "mlp_s2"],
                        "mae_vp": [0.93, 1.03, 1.13, 0.90, 0.91, 0.92]})
    g = ev.gain_vs(tab, [], "mlp", "lin").iloc[0]
    assert g["gain_min"] > 0 and not bool(g["exceeds_seed_noise"])


def test_checkpoint_resume_gives_identical_results(tmp_path):
    t = [ms("2026-01-10")] * 2 + [ms("2026-02-10")] * 2 + [ms("2026-03-10")] * 2
    df = pd.DataFrame({"trade_id": range(6), "currency": ["BTC", "ETH"] * 3, "t": t, "K": 100.0,
                       "is_call": True, "price": 0.05, "F": 100.0, "T": 0.1, "k": [0.0, 0.3] * 3,
                       "iv": 0.5, "a": [0.5, 0.51, 0.52, 0.53, 0.54, 0.55]})
    models = [ev.ColumnModel("A", "a")]
    fresh, cov1 = ev.run(df, models, log=lambda m: None, checkpoint_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "2026-02_cov.csv", "2026-02_err.parquet", "2026-03_cov.csv", "2026-03_err.parquet"]
    (tmp_path / "2026-03_err.parquet").unlink()                       # simulate a stop mid-run
    msgs = []
    resumed, cov2 = ev.run(df, models, log=msgs.append, checkpoint_dir=tmp_path)
    assert any("2026-02: loaded" in m for m in msgs)
    pd.testing.assert_frame_equal(fresh, resumed)
    pd.testing.assert_frame_equal(cov1, cov2, check_dtype=False)
