"""Regression tests for the household / rolling / adjust bugs found in review.

Each test reproduces one reported bug on a small hand-built path; it failed before
the corresponding fix and passes after.  All numbers are fictional.
"""

from __future__ import annotations

import math

import pytest

from tw_pledge_sim import (
    BrokerProfile,
    HouseholdProfile,
    StockInputs,
    run_household_overlay,
    solve_breakeven_rate,
    solve_min_buffer,
)
from tw_pledge_sim.adjust import detect_splits
from tw_pledge_sim.household import (
    _asof_price,
    mortgage_monthly_payment,
    run_overlay_matrix_cell,
)
from tw_pledge_sim.synthetic import make_inputs, weekdays

DATES = weekdays("2010-01-04", "2014-12-31")


def test_household_full_term_sale_returns_surplus():
    dates = _hh_dates()
    flat = StockInputs(dates, {d: 100.0 for d in dates}, set(), {}, [])
    r = _overlay(
        flat,
        flat,
        pledge_rate=0.70,
        broker=BrokerProfile(annual_rate=0.0),
        profile=HouseholdProfile(dca_monthly=0.0),
    )
    # Flat, zero rate: nothing is lost by a forced sale, so wealth is conserved.
    assert r.term_forced_sale
    assert r.invest_position_final == pytest.approx(1_000_000.0)


def test_solve_min_buffer_rejects_non_positive_tol():
    inputs = make_inputs(1)
    with pytest.raises(ValueError):
        solve_min_buffer(inputs, inputs, 0.5, "X", 1, tol=0.0)


# ---- rolling ---------------------------------------------------------------


def test_breakeven_rate_is_nan_without_a_valid_window():
    assert math.isnan(solve_breakeven_rate(make_inputs(1), 0.30))  # 10y > 5y sample


def test_breakeven_rate_rejects_unknown_metric():
    with pytest.raises(ValueError):
        solve_breakeven_rate(make_inputs(1), 0.30, 1, metric="mean")


# ---- adjust ----------------------------------------------------------------


def test_weekend_gap_is_not_a_trading_halt():
    ev = detect_splits({"2020-01-03": 100.0, "2020-01-06": 50.0})  # Fri -> Mon
    assert ev[0]["is_split"] is False


def test_missing_weekday_gap_still_detects_split():
    ev = detect_splits({"2020-01-01": 100.0, "2020-01-03": 50.0})  # Wed -> Fri
    assert ev[0]["is_split"] is True


# ---- household ---------------------------------------------------------------


def _d(iso: str):
    from datetime import date

    return date.fromisoformat(iso)


def _hh_dates():
    return [d for d in DATES if d <= "2011-08-31"]


def _overlay(collat, loan, *, end=None, pledge_rate=0.25, broker=None, **kw):
    return run_household_overlay(
        collat,
        loan,
        0,
        end if end is not None else len(collat.dates) - 1,
        pledge_rate,
        "X",
        broker=broker or BrokerProfile(annual_rate=0.0385),
        **kw,
    )


def test_mortgage_payment_with_zero_years():
    assert mortgage_monthly_payment(0.0, 0.025, 0) == 0.0
    with pytest.raises(ValueError):
        mortgage_monthly_payment(1_000_000.0, 0.025, 0)


def test_asof_price_never_looks_ahead():
    series = {"2020-02-03": 10.0}
    with pytest.raises(ValueError):
        _asof_price(["2020-02-03"], series, "2020-01-31")
    with pytest.raises(ValueError):
        _asof_price([], {}, "2020-01-31")
    assert _asof_price(["2020-02-03"], series, "2020-02-04") == 10.0


def test_overlay_matrix_skips_starts_before_loan_target_lists():
    dates = [d for d in DATES if d <= "2012-12-31"]
    collat = StockInputs(dates, {d: 100.0 for d in dates}, set(), {}, [])
    loan_dates = [d for d in dates if d >= "2011-01-01"]
    loan = StockInputs(loan_dates, {d: 100.0 for d in loan_dates}, set(), {}, [])
    out = run_overlay_matrix_cell(collat, loan, 0.25, "Y", 1)
    assert out and all(r.onset_date >= "2011-01-01" for r in out)


def test_household_ignores_dividends_outside_the_holding_window():
    dates = [d for d in DATES if d <= "2010-06-30"]
    prices = {d: 100.0 for d in dates}
    onset, end = dates.index("2010-01-12"), dates.index("2010-03-01")
    ex = {"2010-01-05", "2010-03-20"}  # before onset, after end
    with_div = StockInputs(dates, prices, ex, {d: 5.0 for d in ex}, [])
    no_div = StockInputs(dates, prices, set(), {}, [])
    kw = dict(pledge_rate=0.25)
    a = run_household_overlay(with_div, with_div, onset, end, kw["pledge_rate"], "X")
    b = run_household_overlay(no_div, no_div, onset, end, kw["pledge_rate"], "X")
    assert a.final_net_wealth == pytest.approx(b.final_net_wealth)


def test_household_honours_allow_rollover_false():
    dates = _hh_dates()
    flat = StockInputs(dates, {d: 100.0 for d in dates}, set(), {}, [])
    end = dates.index("2010-07-15")
    r = _overlay(flat, flat, end=end, broker=BrokerProfile(allow_rollover=False))
    assert r.term_forced_sale is True


def test_household_honours_auto_cure_false():
    dates = _hh_dates()
    prices = {d: (100.0 if d < "2010-03-01" else 30.0) for d in dates}
    inp = StockInputs(dates, prices, set(), {}, [])
    kw = dict(initial_buffer=500_000.0, pledge_rate=0.25)
    manual = _overlay(inp, inp, broker=BrokerProfile(auto_cure=False), **kw)
    auto = _overlay(inp, inp, broker=BrokerProfile(auto_cure=True), **kw)
    assert manual.forced_disposal is True
    assert auto.forced_disposal is False


def test_household_rejects_unknown_liquidation_mode():
    dates = _hh_dates()
    flat = StockInputs(dates, {d: 100.0 for d in dates}, set(), {}, [])
    with pytest.raises(ValueError):
        _overlay(flat, flat, broker=BrokerProfile(liquidation_mode="half"))


def test_household_never_sells_more_shares_than_held():
    dates = _hh_dates()
    prices = {d: 100.0 for d in dates}
    ex = {d for d in dates if d[8:] == "15"}
    inp = StockInputs(dates, prices, ex, {d: 1.0 for d in ex}, [])
    profile = HouseholdProfile(
        portfolio_principal=10_000.0,
        salary_monthly=10_000.0,
        living_monthly=50_000.0,
        dca_monthly=0.0,
        mortgage_principal=0.0,
    )
    r = _overlay(inp, inp, end=200, profile=profile)
    assert r.dividends_diverted_to_interest_total >= 0.0
    assert r.collateral_units_sold_value_total <= 10_000.0 + 1e-6


def test_household_rejects_non_positive_price():
    dates = _hh_dates()
    prices = {d: 100.0 for d in dates}
    prices[dates[0]] = 0.0
    inp = StockInputs(dates, prices, set(), {}, [])
    with pytest.raises(ValueError):
        _overlay(inp, inp, end=100)
