"""Pricing, implied rates and filters (CJS 2013, Appendix B), on synthetic quotes."""

import sys
from datetime import date

import numpy as np
import polars as pl
import pytest

import implied_rates
import level_1_filters as f1
import level_2_filters as f2
import level_3_filters as f3
from bsm_pricer import bsm_elasticity, bsm_price, implied_volatility
from conftest import DIVIDEND_YIELD, RATE, VOLATILITY, make_quotes, weekdays
from date_config import PULL_CHUNKS, raw_filename
from option_quotes import load_tbill_rates, standardize_units


@pytest.fixture
def quotes():
    """One day of quotes that has not been filtered yet."""
    days = weekdays(date(2001, 1, 2), 1)
    expirations = [date(2001, 2, 17), date(2001, 3, 17), date(2001, 4, 21)]
    return make_quotes(days, [1000.0], expirations).drop("parity_rate", "iv")


def reprice(quotes, change, *conditions):
    """Multiply the price of the quotes that meet all conditions by `change`."""
    selected = pl.all_horizontal(*conditions)
    return quotes.with_columns(
        mid_price=pl.when(selected).then(pl.col("mid_price") * change).otherwise("mid_price")
    )


def test_implied_volatility_inverts_the_pricing_formula():
    strike = np.array([800.0, 1000.0, 1200.0, 800.0, 1000.0, 1200.0])
    is_call = np.array([True, True, True, False, False, False])
    volatility = np.array([0.45, 0.15, 0.3, 0.6, 0.08, 0.35])
    spot, years = np.full(6, 1000.0), np.full(6, 0.2)
    rate, dividend_yield = np.full(6, 0.03), np.full(6, 0.02)
    price = bsm_price(spot, strike, years, rate, dividend_yield, volatility, is_call)
    recovered = implied_volatility(price, spot, strike, years, rate, dividend_yield, is_call)
    np.testing.assert_allclose(recovered, volatility, rtol=1e-5)


def test_negative_time_value_has_no_implied_volatility():
    inputs = [np.array([x]) for x in (99.0, 1000.0, 900.0, 0.1, 0.0, 0.0)]
    assert np.isnan(implied_volatility(*inputs, np.array([True])))[0]


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("strike", [900.0, 1000.0, 1100.0])
def test_elasticity_is_the_slope_of_the_log_price(is_call, strike):
    """Compare with a numerical derivative. The high dividend yield makes its role visible."""
    spot, step = 1000.0, 0.01
    terms = dict(strike=strike, years=0.5, rate=0.03, dividend_yield=0.06, volatility=0.2)
    up, down = (bsm_price(s, is_call=is_call, **terms) for s in (spot + step, spot - step))
    price = bsm_price(spot, is_call=is_call, **terms)
    numerical = (up - down) / (2 * step) * spot / price
    elasticity = bsm_elasticity(price, spot, is_call=is_call, **terms)
    assert elasticity == pytest.approx(numerical, rel=1e-6)
    assert elasticity > 1 if is_call else elasticity < -1


def test_dividend_yield_and_parity_rate_are_recovered(quotes):
    estimate = implied_rates.daily_dividend_yield(quotes)
    assert estimate["dividend_yield"][0] == pytest.approx(DIVIDEND_YIELD, abs=1e-8)
    pairs = implied_rates.add_parity_rate(implied_rates.pair_calls_and_puts(quotes))
    np.testing.assert_allclose(pairs["pair_rate"], RATE, atol=1e-8)


def test_smoothed_dividend_yield_uses_no_later_day():
    days = weekdays(date(2001, 1, 2), 60)
    first = pl.DataFrame({"date": days, "dividend_yield": np.linspace(0.01, 0.02, 60)})
    smooth = implied_rates.smooth_dividend_yield
    for later_yield in (-0.02, 0.08):  # Lower and higher than every earlier yield.
        later = pl.when(pl.col("date") > days[29]).then(later_yield)
        changed = first.with_columns(dividend_yield=later.otherwise("dividend_yield"))
        assert smooth(first)[:30].equals(smooth(changed)[:30])
        assert not smooth(first)[30:].equals(smooth(changed)[30:])


def test_quotes_get_the_latest_dividend_yield_already_known():
    monday, tuesday, friday = date(2001, 1, 8), date(2001, 1, 9), date(2001, 1, 12)
    yields = pl.DataFrame({"date": [monday, friday], "dividend_yield": [0.01, 0.02]})
    quotes = pl.DataFrame({"date": [tuesday, friday]})
    assert implied_rates.add_dividend_yield(quotes, yields)["dividend_yield"].to_list() == [0.01, 0.02]


def test_rate_is_interpolated_for_a_maturity_without_pairs(quotes):
    middle = date(2001, 3, 17)
    unpaired = quotes.filter((pl.col("exdate") != middle) | (pl.col("cp_flag") == "C"))
    survivors, pairs = f2.negative_rate_filter(unpaired)
    rates = implied_rates.rates_by_maturity(survivors, pairs)
    assert len(rates) == 3
    np.testing.assert_allclose(rates["parity_rate"], RATE, atol=1e-8)


def test_negative_rate_filter_removes_both_legs_and_keeps_unpaired_quotes(quotes):
    at_strike = [pl.col("strike_price") == 1000.0, pl.col("exdate") == date(2001, 2, 17)]
    # A dear put means that borrowing through options would cost less than nothing.
    bad_pair = reprice(quotes, 1.5, *at_strike, pl.col("cp_flag") == "P")
    unpaired = bad_pair.filter((pl.col("strike_price") != 900.0) | (pl.col("cp_flag") == "C"))
    survivors, _ = f2.negative_rate_filter(unpaired)
    assert len(survivors) == len(unpaired) - 2
    assert survivors.filter(*at_strike).is_empty()
    assert len(survivors.filter(pl.col("strike_price") == 900.0)) == 3


def test_iv_range_filter_lets_uncomputable_volatility_pass():
    frame = pl.DataFrame({"iv_tbill": [0.04, 0.05, 0.5, 1.0, 1.01, float("nan")]})
    assert f2.iv_range_filter(frame).height == 4


def test_maturity_filter_keeps_7_to_180_days():
    frame = pl.DataFrame({"days_to_maturity": [6, 7, 180, 181]})
    assert f2.days_to_maturity_filter(frame)["days_to_maturity"].to_list() == [7, 180]


def test_moneyness_filter_keeps_80_to_120_percent():
    frame = pl.DataFrame({"moneyness": [0.79, 0.8, 1.0, 1.2, 1.21]})
    assert f2.moneyness_filter(frame)["moneyness"].to_list() == [0.8, 1.0, 1.2]


def test_zero_bid_filter_removes_only_zero_bids():
    frame = pl.DataFrame({"best_bid": [0.0, 0.05, 1.0]})
    assert f1.zero_bid_filter(frame)["best_bid"].to_list() == [0.05, 1.0]


def with_volatility(quotes):
    return f2.add_implied_volatility(
        quotes.with_columns(parity_rate=pl.lit(RATE)), rate_column="parity_rate", name="iv"
    )


def test_iv_outlier_filter_removes_the_quote_off_the_curve(quotes):
    outlier = [
        pl.col("strike_price") == 1000.0,
        pl.col("cp_flag") == "C",
        pl.col("exdate") == date(2001, 3, 17),
    ]
    distances = f3.add_iv_distance(with_volatility(reprice(quotes, 1.3, *outlier)))
    worst = distances.sort(pl.col("iv_distance").abs(), descending=True).row(0, named=True)
    assert (worst["strike_price"], worst["cp_flag"], worst["exdate"]) == (1000.0, "C", date(2001, 3, 17))
    survivors = f3.iv_outlier_filter(distances)
    assert survivors.filter(*outlier).is_empty()


def test_quotes_on_one_curve_have_no_distance(quotes):
    distance = f3.add_iv_distance(with_volatility(quotes))["iv_distance"]
    np.testing.assert_allclose(distance, 0.0, atol=1e-5)
    np.testing.assert_allclose(with_volatility(quotes)["iv"], VOLATILITY, atol=1e-6)


def test_iv_distance_is_relative_to_the_fitted_volatility():
    """One of four quotes is 10% above a flat curve; the fit takes a known share of that."""
    moneyness = np.array([0.90, 0.95, 1.00, 1.05])
    log_iv = np.log(0.2) + np.array([0.0, np.log(1.1), 0.0, 0.0])
    quotes = pl.DataFrame(
        {
            "date": [date(2001, 1, 2)] * 4,
            "exdate": [date(2001, 2, 17)] * 4,
            "cp_flag": ["C"] * 4,
            "strike_price": moneyness * 1000,
            "moneyness": moneyness,
            "iv": np.exp(log_iv),
        }
    )
    # Four equally spaced points leave a quadratic one degree of freedom, along
    # the third differences (1, -3, 3, -1). The residual is the projection on it.
    contrast = np.array([1.0, -3.0, 3.0, -1.0])
    residual = contrast * (contrast @ log_iv) / (contrast @ contrast)
    np.testing.assert_allclose(f3.add_iv_distance(quotes)["iv_distance"], np.exp(residual) - 1)


def around_two_standard_deviations(distance):
    """A hundred values at +/- 0.01 and two at +/- `distance`.

    Two standard deviations of all 102 are 0.0206 and 0.0208 for the distances
    used below, so 0.0195 lies just inside and 0.0215 just outside.
    """
    values = np.append(np.tile([0.01, -0.01], 50), [distance, -distance])
    assert 0.0205 < 2 * values.std(ddof=1) < 0.0209
    return values


@pytest.mark.parametrize("distance, removed", [(0.0195, 0), (0.0215, 2)])
def test_iv_outlier_cutoff_is_two_standard_deviations_within_a_bin(distance, removed):
    """A second bin with ten times the spread keeps all its quotes either way."""
    tight = around_two_standard_deviations(distance)
    wide = np.tile([0.1, -0.1], 50)
    quotes = pl.DataFrame(
        {
            "iv_distance": np.concatenate([tight, wide]),
            "moneyness_bin": [1.0] * len(tight) + [0.8] * len(wide),
        }
    )
    survivors = f3.iv_outlier_filter(quotes)
    assert len(survivors.filter(pl.col("moneyness_bin") == 1.0)) == len(tight) - removed
    assert len(survivors.filter(pl.col("moneyness_bin") == 0.8)) == len(wide)


@pytest.mark.parametrize("distance, removed", [(0.0195, 0), (0.0215, 2)])
def test_parity_cutoff_is_two_standard_deviations(distance, removed):
    """The day's median rate is `RATE`, and every pair lies at a known distance from it."""
    rates = RATE + around_two_standard_deviations(distance)
    n = len(rates)
    strikes = 800.0 + 4 * np.arange(n)
    pairs = pl.DataFrame(
        {
            "date": [date(2001, 1, 2)] * n,
            "exdate": [date(2001, 2, 17)] * n,
            "strike_price": strikes,
            "close": [1000.0] * n,
            "days_to_maturity": [46] * n,
            "dividend_yield": [0.0] * n,
        }
    )
    call_price = np.full(n, 500.0)
    put_price = call_price - 1000.0 + strikes * np.exp(-rates * 46 / 365)
    quotes = pl.concat(
        [
            pairs.with_columns(pl.lit("C").alias("cp_flag"), pl.Series("mid_price", call_price)),
            pairs.with_columns(pl.lit("P").alias("cp_flag"), pl.Series("mid_price", put_price)),
        ]
    )
    assert len(f3.put_call_parity_filter(quotes)) == 2 * (n - removed)


def test_parity_filter_removes_the_bad_pair_and_keeps_unpaired_quotes(quotes):
    at_strike = [pl.col("strike_price") == 1000.0, pl.col("exdate") == date(2001, 2, 17)]
    bad_pair = reprice(quotes, 0.8, *at_strike, pl.col("cp_flag") == "P")
    unpaired = bad_pair.filter((pl.col("strike_price") != 900.0) | (pl.col("cp_flag") == "C"))
    survivors = f3.put_call_parity_filter(unpaired)
    assert survivors.filter(*at_strike).is_empty()
    assert len(survivors) == len(unpaired) - 2


def test_same_terms_filter_keeps_one_quote_per_contract(quotes):
    evening = quotes.with_columns(pl.col("mid_price") * 1.01)
    both = pl.concat([evening, quotes])
    kept = f1.same_terms_filter(both)
    assert len(kept) == len(quotes)
    assert kept["mid_price"].sum() == pytest.approx(quotes["mid_price"].sum())


def test_tbill_rates_are_decimals_and_filled_forward_in_date_order(tmp_path):
    """WRDS gives percent, and no rate on days when only the bond market is closed."""
    first_chunk, *other_chunks = PULL_CHUNKS
    days = [date(1996, 1, 4), date(1996, 1, 5), date(1996, 1, 8)]
    rows = {"date": [days[2], days[1], days[0]], "tb_m3": [5.10, None, 5.04]}
    pl.DataFrame(rows).write_parquet(tmp_path / raw_filename(*first_chunk))
    empty = pl.DataFrame(rows).clear()
    for chunk in other_chunks:
        empty.write_parquet(tmp_path / raw_filename(*chunk))
    rates = load_tbill_rates(tmp_path)
    assert rates["date"].to_list() == days
    np.testing.assert_allclose(rates["tb_m3"], [0.0504, 0.0504, 0.0510])


def test_units_agree_with_the_pull_module(monkeypatch):
    """Both modules convert WRDS units, so they must convert them the same way."""
    pytest.importorskip("wrds")
    # The pull module reads the username when it is imported. No connection is made.
    monkeypatch.setenv("WRDS_USERNAME", "not_a_user")
    monkeypatch.delitem(sys.modules, "pull_option_data", raising=False)
    import pandas as pd

    from pull_option_data import clean_optm_data

    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2001-01-02"]),
            "exdate": pd.to_datetime(["2001-02-17"]),
            "cp_flag": ["C"],
            "close": [1283.27],
            "tb_m3": [5.87],
            "volume": [10.0],
            "open_interest": [100.0],
            "best_bid": [40.0],
            "best_offer": [42.0],
            "strike_price": [1275000.0],
        }
    )
    ours = standardize_units(pl.from_pandas(raw).lazy()).collect()
    theirs = clean_optm_data(raw)
    assert ours["strike_price"][0] == theirs["strike_price"].iloc[0] == 1275.0
    assert ours["mid_price"][0] == 41.0
    assert ours["days_to_maturity"][0] == 46
