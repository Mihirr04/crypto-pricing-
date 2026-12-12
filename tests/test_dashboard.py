"""Dashboard pages render from saved files only (synthetic results in a temp folder)."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.dashboard import app as dash
from src.dashboard.export import full_snapshots


@pytest.fixture
def client(tmp_path, monkeypatch):
    res = tmp_path / "results"
    res.mkdir()
    # One BTC snapshot: two expiries, OTM puts and calls.
    rows = []
    for e, T in (("2026-12-18", 7 / 365), ("2027-01-29", 49 / 365)):
        for k in np.linspace(-0.3, 0.3, 13):
            call = k >= 0
            rows.append({"currency": "BTC", "run_id": 7, "snapshot_ts": pd.Timestamp("2026-12-09 01:00", tz="UTC"),
                         "expiry": pd.Timestamp(e, tz="UTC"), "T": T, "log_moneyness": k,
                         "mid_iv": 0.5 + 0.3 * k ** 2 - 0.1 * k,
                         "delta": (0.5 - k) if call else (-0.5 - k), "option_type": "call" if call else "put"})
    snaps = tmp_path / "snap.parquet"
    pd.DataFrame(rows).to_parquet(snaps)
    pd.DataFrame({"all": ["all"] * 2, "model": ["trailing_smile", "smile_mlp"], "mae_vp": [1.57, 1.45],
                  "mae_vp_seed_std": [0, 0.02], "medae_vp": [0.76, 0.70], "bias_vp": [-0.19, -0.09],
                  "mae_coin": [5.8e-4, 5.5e-4], "mae_usd": [32.0, 29.3], "n": [10, 10], "seeds": [1, 3]}
                 ).to_csv(res / "phase2_eval_overall_seedagg.csv", index=False)
    grid = pd.DataFrame({"name": ["g_a", "g_b"], "strategy": ["mark", "mark"], "overlay": ["none"] * 2,
                         "h_vp": [4.0, 4.0], "fee": ["std", "vip1"], "fills": [10, 10], "total": [-5.0, 7.0],
                         "quoting": [1.0, 2.0], "spread": [3.0, 3.0], "adverse": [-1.0, -1.0], "fees": [-1.0, 0.0],
                         "hedging": [-1.0, -1.0], "funding": [0.0, 0.0], "residual": [-4.0, 5.0],
                         "total_dec_sep": [-5.0, 6.0], "total_oct": [0.0, 1.0], "eligible": [True, True],
                         "selected": [False, True]})
    grid.to_csv(res / "phase4_iter2_grid.csv", index=False)
    monkeypatch.setattr(dash, "RESULTS", res)
    monkeypatch.setattr(dash, "SNAPSHOTS", snaps)
    return TestClient(dash.app)


def test_pages_render(client):
    for url in ("/", "/surface", "/surface?ccy=BTC&run_id=7", "/surface?ccy=BTC&run_id=", "/phase2", "/phase4",
                "/phase4?run=iteration_2_grid:g_a"):
        r = client.get(url)
        assert r.status_code == 200, url
        assert "<html>" in r.text


def test_phase4_defaults_to_frozen_run_and_highlights_it(client):
    r = client.get("/phase4")
    assert "iteration_2_grid:g_b" in r.text            # default run = the selected (frozen) cell
    assert r.text.count('class="sel"') == 1


def test_unknown_inputs_are_404(client):
    assert client.get("/surface?ccy=BTC&run_id=99").status_code == 404
    assert client.get("/surface?ccy=XRP").status_code == 404
    assert client.get("/phase4?run=nope").status_code == 404


def test_missing_saved_result_is_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(dash, "RESULTS", tmp_path / "empty")
    assert client.get("/phase2").status_code == 404


def test_full_snapshots_drops_partial_runs():
    df = pd.DataFrame({"currency": ["BTC"] * 25, "run_id": [1] * 10 + [2] * 10 + [3] * 5})
    assert sorted(full_snapshots(df)["run_id"].unique()) == [1, 2]
