"""Regression tests for the engine bugs found in review.

Each test reproduces one reported bug on a small hand-built path; it failed before
the corresponding fix and passes after.  All numbers are fictional.
"""

from __future__ import annotations

from datetime import date

import pytest

from tw_pledge_sim import PledgeSimulator
from tw_pledge_sim.synthetic import weekdays

DATES = weekdays("2010-01-04", "2014-12-31")


def path(fn, n: int = 400):
    dates = DATES[:n]
    return dates, {d: fn(i) for i, d in enumerate(dates)}


def sim(dates, prices, **kw):
    kw.setdefault("annual_rate", 0.0)
    return PledgeSimulator(dates=dates, prices=prices, **kw)


# ---- full disposal returns the surplus proceeds ---------------------------


def test_full_disposal_returns_surplus_proceeds():
    dates, prices = path(lambda i: 100.0 if i < 3 else 77.0, 30)
    r = sim(dates, prices, auto_cure=False).run(0, 29, 0.60)
    assert r.liquidated
    # 770k sale repays 600k; 170k surplus + 462k loan leg stay with the borrower.
    assert r.final_equity == pytest.approx(632_000.0)


# ---- term deadline is not truncated at end_idx ----------------------------


def test_short_path_without_rollover_is_not_a_term_expiry():
    dates, prices = path(lambda i: 100.0, 20)
    r = sim(dates, prices, allow_rollover=False).run(0, 19, 0.30)
    assert r.term_expired_forced_sale is False


def test_eighteen_month_check_not_pulled_forward_by_end_idx():
    dates, prices = path(lambda i: 100.0 if i < 10 else 90.0)
    r = sim(dates, prices).run(0, 260, 0.60)  # ratio 150% < 166.67% but > 130%
    assert r.term_expired_forced_sale is False


# ---- posted cash is not phantom equity ------------------------------------


def test_proactive_posted_cash_does_not_create_equity():
    dates, prices = path(lambda i: 100.0, 30)
    r = sim(dates, prices).run(0, 29, 0.20, proactive_cure_ratio=10.0)
    assert r.final_equity == pytest.approx(1_000_000.0)
    assert r.max_drawdown_equity == pytest.approx(0.0)
    assert r.proactive_topup_peak > 0.0


# ---- unlevered baseline after a term-expiry sale --------------------------


def test_unlevered_baseline_runs_to_end_after_term_expiry():
    def px(i):
        if i < 378:
            return 100.0
        return 85.0 if i < 380 else 300.0

    dates, prices = path(px, 1000)
    r = sim(dates, prices).run(0, 999, 0.60)
    assert r.term_expired_forced_sale
    assert r.final_equity == pytest.approx(760_000.0)  # sold at 85, cash afterwards
    assert r.final_equity_unlevered == pytest.approx(3_000_000.0)


def test_term_expiry_sale_accrues_interest_up_to_sale_day():
    dates, prices = path(lambda i: 100.0 if i < 378 else 85.0, 400)
    r = sim(dates, prices, annual_rate=0.05).run(0, 399, 0.60)
    sale = dates[379]
    days = (date.fromisoformat(sale) - date.fromisoformat(dates[0])).days
    assert r.total_interest_paid == pytest.approx(600_000 * 0.05 * days / 365.0)


# ---- Art. 21 haircut window -----------------------------------------------


def test_haircut_sums_every_ex_dividend_in_window():
    dates, prices = path(lambda i: 100.0, 30)
    s = sim(
        dates,
        prices,
        ex_dividend_dates={dates[8], dates[10]},
        ex_dividend_value={dates[8]: 6.0, dates[10]: 5.0},
    )
    assert s._haircut_per_share(5) == pytest.approx(11.0)
    assert s._haircut_per_share(8) == pytest.approx(11.0)
    assert s._haircut_per_share(10) == pytest.approx(5.0)
    assert s._haircut_per_share(11) == 0.0


# ---- max drawdown includes interest and dividends -------------------------


def test_levered_drawdown_includes_accrued_interest():
    dates, prices = path(lambda i: 100.0, 1000)
    r = sim(dates, prices, annual_rate=0.10).run(0, 999, 0.60)
    assert not r.term_expired_forced_sale
    assert r.max_drawdown_equity == pytest.approx(
        r.total_interest_paid / 1_000_000.0, rel=1e-6
    )


def test_unlevered_drawdown_counts_dividend_cash():
    dates, prices = path(lambda i: 100.0 if i < 5 else 99.0, 30)
    r = sim(
        dates,
        prices,
        ex_dividend_dates={dates[5]},
        ex_dividend_value={dates[5]: 1.0},
    ).run(0, 29, 0.0)
    assert r.max_drawdown_equity == pytest.approx(0.0)


# ---- rollover / winddown ---------------------------------------------------


def test_no_term_expiry_after_loan_already_repaid():
    dates, prices = path(lambda i: 100.0, 200)
    r = sim(dates, prices, allow_rollover=False).run(0, 199, 0.20, hard_unwind_idx=50)
    assert r.hard_unwound
    assert r.term_expired_forced_sale is False


def test_winddown_shortfall_is_repaid_from_collateral():
    dates, prices = path(lambda i: 100.0, 100)
    loan_px = {d: (100.0 if i == 0 else 50.0) for i, d in enumerate(dates)}
    r = sim(dates, prices, annual_rate=0.10, loan_prices=loan_px).run(
        0, 99, 0.20, winddown_start_idx=5, winddown_end_idx=10
    )
    assert r.hard_unwound
    assert r.collateral_sold_to_cover_exit == pytest.approx(100_000.0)
    assert r.total_interest_paid < 1_000.0  # no interest on a repaid loan


def test_hard_unwind_cannot_sell_more_collateral_than_held():
    dates, prices = path(lambda i: 100.0 if i < 1 else 20.0, 30)
    loan_px = {d: (100.0 if i == 0 else 1.0) for i, d in enumerate(dates)}
    r = sim(dates, prices, loan_prices=loan_px).run(0, 29, 0.60, hard_unwind_idx=1)
    assert r.collateral_sold_to_cover_exit == pytest.approx(200_000.0)


# ---- dividends on the onset day / same-day injections ---------------------


@pytest.mark.parametrize("pledge_rate", [0.0, 0.30])
def test_no_dividend_on_onset_day(pledge_rate):
    dates, prices = path(lambda i: 95.0, 30)
    r = sim(
        dates, prices, ex_dividend_dates={dates[0]}, ex_dividend_value={dates[0]: 5.0}
    ).run(0, 29, pledge_rate)
    assert r.final_equity == pytest.approx(1_000_000.0)
    assert r.final_equity_unlevered == pytest.approx(1_000_000.0)


@pytest.mark.parametrize("pledge_rate", [0.0, 0.30])
def test_injection_on_ex_day_earns_no_dividend(pledge_rate):
    dates, prices = path(lambda i: 95.0, 30)
    r = sim(
        dates, prices, ex_dividend_dates={dates[3]}, ex_dividend_value={dates[3]: 1.0}
    ).run(0, 29, pledge_rate, principal_injections=[(3, 100_000.0)])
    base = 1_000_000.0 / 95.0
    expected = (1_000_000.0 + 100_000.0) + base * 1.0  # small: under the NHI floor
    assert r.final_equity_unlevered == pytest.approx(expected)


# ---- _loan_price as-of lookup ----------------------------------------------


def test_loan_price_uses_last_prior_close_on_halt_day():
    dates, prices = path(lambda i: 100.0, 20)
    loan_px = {d: 50.0 for i, d in enumerate(dates) if i != 5}
    r = sim(dates, prices, loan_prices=loan_px).run(0, 19, 0.30)
    assert r.final_equity == pytest.approx(1_000_000.0)


def test_loan_price_before_listing_raises():
    dates, prices = path(lambda i: 100.0, 20)
    loan_px = {d: 50.0 for i, d in enumerate(dates) if i >= 3}
    with pytest.raises(ValueError):
        sim(dates, prices, loan_prices=loan_px).run(0, 19, 0.30)


# ---- input validation -------------------------------------------------------


def test_non_positive_price_is_rejected():
    dates, prices = path(lambda i: 0.0 if i == 0 else 100.0, 20)
    with pytest.raises(ValueError):
        sim(dates, prices).run(0, 19, 0.30)
