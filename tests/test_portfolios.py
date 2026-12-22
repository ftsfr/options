"""Rules of the portfolio step (CJS 2013, section 1.3), checked on synthetic quotes."""

from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest

import calc_portfolios as cp
from bsm_pricer import bsm_elasticity
from conftest import DIVIDEND_YIELD, RATE, VOLATILITY, make_quotes, weekdays


def daily_returns(filtered, unfiltered):
    return cp.compute_daily_returns(filtered.lazy(), unfiltered.lazy())


def without(quotes, *conditions):
    """Drop the quotes that meet all conditions."""
    return quotes.filter(~pl.all_horizontal(*conditions))


def make_day(day, next_day, close, prices, is_month_end=False, filtered=None):
    """A `MarketDay` quoting the given {contract_id: price}."""
    ids = np.array(sorted(prices), dtype=np.int64)
    return cp.MarketDay(
        date=np.datetime64(day),
        next_date=np.datetime64(next_day),
        is_month_end=is_month_end,
        index_close=close,
        prices=cp.OptionPrices(ids, np.array([prices[i] for i in ids], dtype=float)),
        filtered=filtered,
    )


def contract(expiration, strike):
    days = (expiration - date(1970, 1, 1)).days
    return days * cp.STRIKE_DIGITS + int(strike * 1000)


def hold(contracts, entry_day, entry_price, option_value, cash_rate=0.0):
    """Portfolios that all hold the same contracts, with the given option shares."""
    n = len(contracts)
    option = np.tile(np.array(option_value, dtype=float), (len(cp.TARGETS), 1))
    return cp.Positions(
        contract_id=np.array(contracts, dtype=np.int64),
        entry_date=np.full(n, np.datetime64(entry_day)),
        entry_price=np.array(entry_price, dtype=float),
        cash_rate=np.full(n, cash_rate),
        option_value=option,
        cash_value=1.0 / n - option,
        is_missing=np.zeros(n, dtype=bool),
    )


# === Weights ===


def test_kernel_matches_hand_calculation():
    moneyness = np.array([0.95, 0.9625, 1.0])
    maturity = np.array([30.0, 40.0, 30.0])
    row = cp.TARGETS.index((0.95, 30))
    heights = np.array([1.0, np.exp(-0.5 * (1 + 1)), np.exp(-0.5 * 4**2)])
    np.testing.assert_allclose(
        cp.kernel_weights(moneyness, maturity)[row], heights / heights.sum(), rtol=1e-12
    )


def test_one_option_belongs_to_neighboring_portfolios():
    """No bins: an option between two targets has the same weight in both."""
    moneyness = np.array([0.95, 0.9625, 0.975])
    weights = cp.trim_relative_to_largest(cp.kernel_weights(moneyness, np.full(3, 30.0)))
    lower = weights[cp.TARGETS.index((0.95, 30)), 1]
    upper = weights[cp.TARGETS.index((0.975, 30)), 1]
    assert lower > 0.2
    assert lower == pytest.approx(upper)


def test_trimming_drops_small_weights_and_renormalizes():
    trimmed = cp.trim_relative_to_largest(np.array([[0.60, 0.397, 0.003]]))
    np.testing.assert_allclose(trimmed, [[0.60 / 0.997, 0.397 / 0.997, 0.0]])


def test_trimming_never_empties_a_dense_portfolio():
    """A thousand equal weights are each below 1% and must all survive."""
    np.testing.assert_allclose(cp.trim_relative_to_largest(np.full((1, 1000), 0.001)).sum(), 1.0)


# === Timing ===


def test_weights_use_only_information_from_the_day_before(chain):
    """Changing day t's prices, index and filtered set cannot change what was held into t."""
    days = chain["date"].unique().sort()
    t = days[20]
    on_or_after = pl.col("date") >= t
    changed = chain.with_columns(
        mid_price=pl.when(on_or_after).then(pl.col("mid_price") * 1.5).otherwise("mid_price"),
        close=pl.when(on_or_after).then(pl.col("close") * 0.9).otherwise("close"),
        moneyness=pl.when(on_or_after).then(pl.col("moneyness") / 0.9).otherwise("moneyness"),
        iv=pl.when(on_or_after).then(pl.col("iv") * 2).otherwise("iv"),
    )

    def positions_into_t(quotes):
        portfolios = cp.OptionTypePortfolios(is_call=False)
        for _, put_day in cp.market_days(quotes.lazy(), quotes.lazy(), "parity_rate"):
            if put_day.date >= np.datetime64(t):
                return portfolios.positions
            portfolios.sell(put_day)
            portfolios.buy(put_day)

    before, after = positions_into_t(chain), positions_into_t(changed)
    np.testing.assert_array_equal(before.contract_id, after.contract_id)
    np.testing.assert_array_equal(before.option_value, after.option_value)
    np.testing.assert_array_equal(before.cash_value, after.cash_value)

    original = daily_returns(chain, chain)
    perturbed = daily_returns(changed, changed)
    earlier = original.index < pd.Timestamp(t)
    pd.testing.assert_frame_equal(original[earlier], perturbed[earlier])


# === Sale prices ===


def test_contract_filtered_out_on_the_sale_day_is_sold_at_its_raw_quote(chain):
    """Removing a contract from day t's filtered set must not change day t's return."""
    t = chain["date"].unique().sort()[10]
    near_target = [pl.col("date") == t, pl.col("moneyness").is_between(0.93, 0.97)]
    filtered = without(chain, *near_target)
    assert len(filtered) < len(chain)

    expected = daily_returns(chain, chain).loc[pd.Timestamp(t)]
    actual = daily_returns(filtered, chain).loc[pd.Timestamp(t)]
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize("is_call, payoff", [(True, 50.0), (False, 0.0)])
def test_unquoted_contract_is_settled_at_its_payoff(is_call, payoff):
    """Expiration on Saturday: Friday is the last chance to trade."""
    friday, saturday, monday = date(2001, 2, 16), date(2001, 2, 17), date(2001, 2, 19)
    ids = np.array([contract(saturday, 950)])
    price, expired = cp.sale_prices(ids, make_day(friday, monday, 1000.0, {}), is_call)
    assert price[0] == payoff
    assert expired[0]


def test_unquoted_contract_that_has_not_expired_is_not_sold():
    day, next_day = date(2001, 2, 15), date(2001, 2, 16)
    ids = np.array([contract(date(2001, 2, 17), 950)])
    price, expired = cp.sale_prices(ids, make_day(day, next_day, 1000.0, {}), True)
    assert np.isnan(price[0])
    assert not expired[0]


def test_expired_contract_leaves_only_cash():
    friday, saturday, monday = date(2001, 2, 16), date(2001, 2, 17), date(2001, 2, 19)
    portfolios = cp.OptionTypePortfolios(is_call=True)
    portfolios.positions = hold([contract(saturday, 950)], date(2001, 2, 15), [40.0], [0.10])
    returns = portfolios.sell(make_day(friday, monday, 1000.0, {}))
    np.testing.assert_allclose(returns, 0.10 * (50.0 / 40.0 - 1))
    np.testing.assert_allclose(portfolios.positions.option_value, 0.0)
    np.testing.assert_allclose(portfolios.positions.cash_value, 1.0)


def test_missing_contract_is_held_and_booked_once():
    """The return since purchase appears on the day the quote returns, and only then."""
    days = [date(2001, 3, d) for d in (5, 6, 7, 8, 9)]
    ids = [contract(date(2001, 4, 21), 1000), contract(date(2001, 4, 21), 1050)]
    portfolios = cp.OptionTypePortfolios(is_call=True)
    portfolios.positions = hold(ids, days[0], [20.0, 10.0], [0.05, 0.05])

    first = portfolios.sell(make_day(days[1], days[2], 1000.0, {ids[0]: 22.0}))
    np.testing.assert_allclose(first, 0.05 * 0.10)  # Only the quoted contract moves.
    np.testing.assert_array_equal(portfolios.positions.is_missing, [False, True])

    second = portfolios.sell(make_day(days[2], days[3], 1000.0, {ids[0]: 22.0}))
    np.testing.assert_allclose(second, 0.0, atol=1e-15)

    third = portfolios.sell(make_day(days[3], days[4], 1000.0, {ids[0]: 22.0, ids[1]: 15.0}))
    # The stake stays at its original size, so the total return is that of the two trades.
    np.testing.assert_allclose((1 + first) * (1 + second) * (1 + third) - 1, 0.05 * 0.1 + 0.05 * 0.5)


def test_missing_contract_earns_interest_when_it_is_sold():
    start, middle, end = date(2001, 3, 5), date(2001, 3, 6), date(2001, 3, 9)
    ids = [contract(date(2001, 4, 21), 1000)]
    portfolios = cp.OptionTypePortfolios(is_call=True)
    portfolios.positions = hold(ids, start, [20.0], [0.0], cash_rate=0.0365)
    assert portfolios.sell(make_day(middle, end, 1000.0, {}))[0] == pytest.approx(0.0)
    sold = portfolios.sell(make_day(end, date(2001, 3, 12), 1000.0, {ids[0]: 20.0}))
    assert sold[0] == pytest.approx(0.0365 * 4 / 365)


def test_new_positions_share_what_missing_contracts_leave(chain):
    """A contract that cannot be sold keeps its stake, and weights still sum to one."""
    days = chain["date"].unique().sort()
    gone = [pl.col("date").is_between(days[5], days[7]), pl.col("strike_price") == 1000.0]
    quotes = without(chain, *gone)
    portfolios = cp.OptionTypePortfolios(is_call=True)
    for call_day, _ in cp.market_days(quotes.lazy(), quotes.lazy(), "parity_rate"):
        portfolios.sell(call_day)
        portfolios.buy(call_day)
        np.testing.assert_allclose(portfolios.positions.weights().sum(axis=1), 1.0)
        if call_day.date == np.datetime64(days[6]):
            assert portfolios.positions.is_missing.any()


def test_month_end_price_comes_from_the_volatility_surface(chain):
    """The surface recovers the BSM price when all quotes share one volatility."""
    month_end = date(2001, 1, 31)
    quotes = chain.filter(pl.col("date") == month_end)
    target = quotes.filter(
        pl.col("cp_flag") == "C", pl.col("strike_price") == 1000.0, pl.col("exdate") == date(2001, 3, 17)
    )
    hidden = quotes.join(target, on=["date", "exdate", "cp_flag", "strike_price"], how="anti")
    call_day, _ = next(cp.market_days(hidden.lazy(), hidden.lazy(), "parity_rate"))
    assert call_day.is_month_end
    price, _ = cp.sale_prices(np.array([contract(date(2001, 3, 17), 1000)]), call_day, True)
    assert price[0] == pytest.approx(target["mid_price"][0], rel=1e-6)


def test_portfolios_are_not_rebalanced_on_a_day_without_filtered_quotes(chain):
    """Two days held without trading earn the return of the original basket."""
    days = chain["date"].unique().sort()
    filtered = without(chain, pl.col("date") == days[11])
    returns = daily_returns(filtered, chain)
    assert returns.notna().all().all()
    unaffected = daily_returns(chain, chain)
    pd.testing.assert_series_equal(
        returns.loc[pd.Timestamp(days[11])], unaffected.loc[pd.Timestamp(days[11])]
    )
    assert not np.allclose(
        returns.loc[pd.Timestamp(days[12])], unaffected.loc[pd.Timestamp(days[12])], atol=1e-9
    )


@pytest.mark.parametrize("thin, other", [("C", "P"), ("P", "C")])
def test_portfolios_are_not_rebalanced_on_a_day_without_quotes_near_the_money(chain, thin, other):
    """Far quotes alone do not reset the portfolios, and each option type is judged by itself."""
    day = chain["date"].unique().sort()[11]
    thin_type = [pl.col("date") == day, pl.col("cp_flag") == thin]
    only_far = without(chain, *thin_type, pl.col("moneyness").is_between(0.95, 1.05))
    assert not only_far.filter(*thin_type).is_empty()

    returns = daily_returns(only_far, chain)
    no_quotes = daily_returns(without(chain, *thin_type), chain)
    pd.testing.assert_frame_equal(returns, no_quotes)
    unaffected = daily_returns(chain, chain)
    pd.testing.assert_frame_equal(returns.filter(like=f"{other}_"), unaffected.filter(like=f"{other}_"))
    assert not np.allclose(returns.filter(like=f"{thin}_"), unaffected.filter(like=f"{thin}_"), atol=1e-9)


@pytest.mark.parametrize("moneyness, expected", [(0.95, True), (1.05, True), (0.94, False), (1.06, False)])
def test_one_quote_near_the_money_is_enough_to_rebalance(moneyness, expected):
    quotes = {"moneyness": np.array([0.85, moneyness, 1.15])}
    assert cp.has_quote_in_range(quotes, cp.REBALANCING_MONEYNESS) == expected


# === Leverage ===


@pytest.mark.parametrize("cp_flag, is_call", [("C", True), ("P", False)])
def test_leverage_adjusted_return_by_hand(cp_flag, is_call):
    """One option: return = (1/e) * option return + (1 - 1/e) * interest."""
    days = weekdays(date(2001, 1, 5), 2)  # A Friday and the Monday after it.
    quotes = make_quotes(days, [1000.0, 1010.0], [date(2001, 2, 17)]).filter(
        pl.col("strike_price") == 1000.0
    )
    friday, monday = quotes.filter(pl.col("cp_flag") == cp_flag).sort("date")["mid_price"]
    elasticity = bsm_elasticity(
        friday, 1000.0, 1000.0, 43 / 365, RATE, DIVIDEND_YIELD, VOLATILITY, is_call
    )
    expected = (monday / friday - 1) / elasticity + (1 - 1 / elasticity) * RATE * 3 / 365

    actual = daily_returns(quotes, quotes).filter(like=f"{cp_flag}_").iloc[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_put_portfolios_are_short_puts(chain):
    """Put portfolios hold negative option positions, and gain when the index rises.

    The sign of the return is checked at 90 days only: close to expiration the
    curvature of an option can outweigh its exposure to the index.
    """
    _, put_day = next(cp.market_days(chain.lazy(), chain.lazy(), "parity_rate"))
    portfolios = cp.OptionTypePortfolios(is_call=False)
    portfolios.buy(put_day)
    assert (portfolios.positions.option_value <= 0).all()
    assert (portfolios.positions.cash_value.sum(axis=1) > 1).all()

    returns = daily_returns(chain, chain).filter(regex="^P_.*_90$")
    closes = chain.select("date", "close").unique("date").sort("date").to_pandas().set_index("date")
    index_return = closes["close"].pct_change().iloc[1:]
    big_moves = index_return.abs().to_numpy() > 0.005
    same_sign = np.sign(returns.to_numpy()) == np.sign(index_return.to_numpy())[:, None]
    assert same_sign[big_moves].all()


# === Months ===


def test_month_starts_at_the_previous_months_last_close():
    index = pd.to_datetime(["2001-01-31", "2001-02-01", "2001-02-28", "2001-03-01"])
    daily = pd.DataFrame({"C_1000_30": [0.05, 0.10, 0.02, 0.03]}, index=index)
    monthly = cp.compound_to_months(daily)
    assert monthly.loc["2001-02-28", "C_1000_30"] == pytest.approx(1.10 * 1.02 - 1)


def test_month_without_returns_is_missing_and_not_zero():
    index = pd.to_datetime(["2001-01-31", "2001-02-01", "2001-02-28", "2001-04-02"])
    daily = pd.DataFrame({"C_1000_30": [0.05, np.nan, np.nan, 0.01]}, index=index)
    monthly = cp.compound_to_months(daily)["C_1000_30"]
    assert monthly.loc["2001-02-28":"2001-02-28"].isna().all()
    assert (monthly.dropna() != 0).all()


def test_hkm_portfolios_average_the_three_maturities():
    names = [cp.portfolio_name(f, m, t) for f in "CP" for m, t in cp.TARGETS]
    monthly = pd.DataFrame([np.arange(54.0)], columns=names, index=pd.to_datetime(["2001-01-31"]))
    averaged = cp.average_over_maturities(monthly)
    assert averaged.shape == (1, 18)
    assert averaged["C_900"].iloc[0] == pytest.approx(1.0)  # The mean of 0, 1 and 2.


def test_hkm_average_is_missing_when_a_maturity_is_missing():
    """A mean of the other two would change the portfolio's maturity for that month."""
    names = [cp.portfolio_name(f, m, t) for f in "CP" for m, t in cp.TARGETS]
    monthly = pd.DataFrame([np.arange(54.0)], columns=names, index=pd.to_datetime(["2001-01-31"]))
    monthly["C_900_60"] = np.nan
    averaged = cp.average_over_maturities(monthly).iloc[0]
    assert np.isnan(averaged["C_900"])
    assert averaged.drop("C_900").notna().all()


def test_output_names_and_layout():
    """Downstream repositories read these names, columns and dates."""
    index = pd.DatetimeIndex(pd.to_datetime(["2001-01-31"]), name="date")
    long = cp.to_long(pd.DataFrame({"C_1000_30": [0.01]}, index=index), "cjs_")
    assert long.index.names == ["ftfsa_id", "date"]
    assert long.columns.tolist() == ["return"]
    assert long.index[0] == ("cjs_C_1000_30", pd.Timestamp("2001-01-31"))


# === Published series ===


def test_load_cjs_names_columns_and_returns_net_returns(tmp_path):
    from validate_against_published import load_cjs

    path = tmp_path / "cjs.txt"
    path.write_text(
        "Gross monthly returns.\t\t\n"
        "type\tcall\tput\n"
        "expiration\t30\t90\n"
        "moneyness\t92.5\t110\n"
        "198604\t1.01\t0.98\n"
    )
    published = load_cjs(path)
    assert list(published.columns) == ["C_925_30", "P_1100_90"]
    assert published.index[0] == pd.Period("1986-04", "M")
    np.testing.assert_allclose(published.iloc[0], [0.01, -0.02])
