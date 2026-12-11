"""scripts/toxic_economics.py skip table and src/models/toxic_pnl.py Huber setup (no data files)."""
import numpy as np
import pandas as pd
import pytest

from scripts import toxic_economics as te
from src.features import toxic_folds as tf
from src.models import toxic_pnl as tp


def frame(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    ae, afee, am = rng.normal(1, 1, n), np.full(n, 2.0), rng.normal(0.3, 2, n)
    d = pd.DataFrame({"fold": "f", "currency": np.where(rng.random(n) < 0.5, "BTC", "ETH"),
                      "y": (am > 1).astype(float), "ae": ae, "afee": afee, "am": am})
    d["pnl"] = d["ae"] - d["afee"] - d["am"]
    for k in ("ae", "afee", "am", "pnl"):
        d[f"{k}_usd"] = d[k]
    d["risk_random"] = rng.random(n)
    d["risk_oracle"] = -d["pnl"]
    return d


def test_maker_pnl():
    # a (e - fee - m): 2 x (0.001 - 0.0003 - 0.0002) = 0.001; capped fee at price 0.0016 is 0.0002.
    np.testing.assert_allclose(te.maker_pnl([2, 1], [0.001, 0.0005], [0.02, 0.0016], [0.0002, 0.0]),
                               [0.001, 0.0003])
    np.testing.assert_allclose(te.maker_pnl([1], [0.001], [0.02], [0.0], tf.VIP1), [0.00075])


def test_skip_table_random_vs_oracle_and_decomposition():
    t = te.skip_table(frame(), {"random": "risk_random", "oracle": "risk_oracle"}).set_index(["model", "q"])
    tot = frame()["pnl"].sum()
    assert t.loc[("random", 0.1), "usd_change_random"] == pytest.approx(-0.1 * tot)
    assert abs(t.loc[("random", 0.1), "usd_beyond_random"]) < 0.05 * abs(tot)       # random: about 0
    assert t.loc[("oracle", 0.1), "usd_beyond_random"] > 0.5 * abs(tot) * 0.1
    r = t.loc[("oracle", 0.2)]
    parts = r["usd_markout_avoided_beyond"] + r["usd_edge_kept_beyond"] + r["usd_fee_saved_beyond"]
    assert parts == pytest.approx(r["usd_beyond_random"])                           # parts add up


def test_huber_delta_is_90th_percentile():
    y = np.arange(1, 101, dtype=float) * np.where(np.arange(100) % 2, 1, -1)
    task = tp.huber_task(y)
    assert task["objective"] == "huber" and task["alpha"] == pytest.approx(np.quantile(np.abs(y), 0.9))
