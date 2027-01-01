"""Проверка расчётов на маленьких примерах с известным ответом."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import funnel as fn


def raw(*rows):
    e = pd.DataFrame(rows, columns=["event", "user_id", "time", "group"])
    e["timestamp"] = (pd.to_datetime(e.pop("time")) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    return e[["event", "user_id", "timestamp", "group"]]


@pytest.fixture
def events():
    return fn.full_days(fn.prepare(raw(
        (fn.MAIN, 1, "2019-08-01 10:00", 246), (fn.OFFERS, 1, "2019-08-01 10:01", 246),
        (fn.CART, 1, "2019-08-02 10:00", 246), (fn.PAYMENT, 1, "2019-08-02 10:00", 246),
        (fn.PAYMENT, 1, "2019-08-02 10:00", 246),  # полный дубль
        (fn.MAIN, 2, "2019-08-01 10:00", 247), (fn.MAIN, 2, "2019-08-03 10:00", 247),
        (fn.MAIN, 3, "2019-08-01 10:00", 248), (fn.OFFERS, 3, "2019-08-01 10:00", 248),
    )))


def test_moscow_midnight_is_the_border():
    e = fn.prepare(raw((fn.MAIN, 1, "2019-07-31 20:59:59", 246), (fn.MAIN, 2, "2019-07-31 21:00:00", 246),
                       (fn.MAIN, 3, "2019-08-07 20:59:59", 246), (fn.MAIN, 4, "2019-08-07 21:00:00", 246)))
    assert fn.full_days(e)["user_id"].tolist() == [2, 3]


def test_user_table(events):
    u = fn.user_table(events)
    assert u[fn.PAYMENT].tolist() == [1, 0, 0]  # дубль не посчитан
    assert u["days"].tolist() == [2, 2, 1]
    assert u["group"].tolist() == [246, 247, 248]


def test_funnel(events):
    f = fn.funnel(fn.user_table(events))
    assert f["пользователей"].tolist() == [3, 2, 1, 1]
    assert f["от предыдущего шага"].iloc[1:].tolist() == pytest.approx([2 / 3, 1 / 2, 1])
    assert f["от всех"].iloc[-1] == pytest.approx(1 / 3)


def test_srm_finds_broken_split():
    def split(*sizes):
        return pd.DataFrame({"group": np.repeat([246, 247, 248], sizes)})
    assert fn.srm(split(1000, 1000, 1000)) == pytest.approx(1)
    assert fn.srm(split(1000, 1000, 1200)) < 0.001


def test_payments_are_capped():
    u = pd.DataFrame({s: [1] * 100 for s in fn.STEPS})
    u.loc[0, fn.PAYMENT] = 1000
    assert fn.metrics(u)["оплат на пользователя"].max() < 1000


def test_compare_matches_hand_calculation():
    r = fn.compare([1] * 50 + [0] * 50, [1] * 40 + [0] * 60)
    assert r["diff"] == pytest.approx(0.1)
    assert (r["high"] - r["low"]) / 2 == pytest.approx(0.1379, abs=1e-3)
    assert r["p"] == pytest.approx(0.155, abs=2e-3)


def test_holm():
    assert fn.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sample_size_agrees_with_min_effect():
    n = fn.users_needed(0.47, 0.02)
    assert fn.min_effect(0.47, n, 2 * n) == pytest.approx(0.02, rel=1e-3)
    assert fn.users_needed(0.5, 0.05, ratio=1) == pytest.approx(1570, abs=2)
