"""
Do the filtered quotes and the returns match the papers and the market? Checks on the built files.

CJS is Constantinides, Jackwerth and Savov (2013), and HKM is He, Kelly and Manela (2017). If
new data fail a limit, look at the data before changing the limit.
"""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import validate_against_published as published
from calc_filters import DIAGNOSTICS_FILENAME
from calc_portfolios import DAILY_FILENAME, average_over_maturities
from date_config import FINAL_FILENAME, YEARS
from option_quotes import UNFILTERED_FILENAME

MONTHS = 12 * len(YEARS)
MONEYNESS = [900, 925, 950, 975, 1000, 1025, 1050, 1075, 1100]


@pytest.fixture(scope="module")
def filtered(data):
    return pl.scan_parquet(data(FINAL_FILENAME))


@pytest.fixture(scope="module")
def daily(data):
    return pd.read_parquet(data(DAILY_FILENAME))


@pytest.fixture(scope="module")
def index_level(data):
    """The close of the S&P 500 on every trading day."""
    quotes = pl.scan_parquet(data(UNFILTERED_FILENAME)).select("date", "close").unique("date")
    frame = quotes.sort("date").collect().to_pandas()
    return frame.set_index(pd.DatetimeIndex(frame["date"]))["close"]


@pytest.fixture(scope="module")
def hkm(data):
    return pd.read_parquet(data("ftsfr_hkm_option_returns.parquet"))


@pytest.fixture(scope="module")
def cjs(data):
    return pd.read_parquet(data("ftsfr_cjs_option_returns.parquet"))


def wide(dataset):
    """One column per portfolio, without the prefix of the dataset."""
    returns = dataset.pivot(index="ds", columns="unique_id", values="y")
    return returns.rename(columns=lambda name: name.split("_", 1)[1])


# ---- the filtered quotes -----------------------------------------------------------------------


def test_filter_counts_match_table_b1(data):
    """CJS, Table B.1: the quotes left after each filter, January 1996 to January 2012."""
    file = published.OUTPUT_DIR / DIAGNOSTICS_FILENAME
    if not file.exists():
        pytest.skip(f"needs {file.name}: run `uv run doit` first")
    gap = published.compare_filter_counts()["difference_pct"].abs()
    # Same data and same rules
    exact = ["raw", "identical", "same_terms", "zero_bid", "days_to_maturity", "moneyness"]
    assert gap[exact].max() < 0.02
    assert gap["iv_range"] < 0.5
    # These depend on the dividend yield, and on standard deviations over our longer sample
    assert gap.max() < 8


def test_filtered_quotes_obey_the_rules(filtered):
    """CJS, Appendix B: the ranges of the filters."""
    facts = filtered.select(
        first_day=pl.col("days_to_maturity").min(),
        last_day=pl.col("days_to_maturity").max(),
        low=pl.col("moneyness").min(),
        high=pl.col("moneyness").max(),
        zero_bids=(pl.col("best_bid") <= 0).sum(),
        low_iv=pl.col("iv_tbill").min(),
        high_iv=pl.col("iv_tbill").max(),
        no_iv=pl.col("iv").is_null().sum() + pl.col("iv").is_nan().sum(),
        wrong_moneyness=(
            (pl.col("strike_price") / pl.col("close") - pl.col("moneyness")).abs() > 1e-9
        ).sum(),
    ).collect().row(0, named=True)
    assert facts["first_day"] == 7 and facts["last_day"] == 180
    assert facts["low"] >= 0.8 and facts["high"] <= 1.2
    assert facts["low_iv"] >= 0.05 and facts["high_iv"] <= 1.0
    assert facts["zero_bids"] == facts["no_iv"] == facts["wrong_moneyness"] == 0


def test_no_contract_twice(filtered):
    keys = ["date", "exdate", "cp_flag", "strike_price"]
    for year in (1996, 2008, 2024):
        quotes = filtered.filter(pl.col("date").dt.year() == year).select(keys).collect()
        assert not quotes.is_duplicated().any()


def test_implied_dividends_and_rates(filtered):
    """The dividend yield of the S&P 500 was between 1% and 3% in these years. The rate in
    option prices is a bit above the T-bill rate, by the most (1.1 points) in 2008, when
    everyone wanted T-bills."""
    by_year = (
        filtered.group_by(pl.col("date").dt.year().alias("year"))
        .agg(
            dividend=pl.col("dividend_yield").median(),
            spread=(pl.col("parity_rate") - pl.col("tb_m3")).median(),
        )
        .collect()
        .to_pandas()
        .set_index("year")
    )
    assert list(sorted(by_year.index)) == YEARS
    assert by_year["dividend"].between(0.009, 0.03).all()
    assert by_year["spread"].between(0.0, 0.012).all()
    assert by_year["spread"].idxmax() == 2008


def test_puts_and_calls_have_the_same_volatility(filtered):
    """Put-call parity: a pair with the same strike and expiration has one volatility."""
    quotes = filtered.filter(pl.col("date").dt.year().is_in([1998, 2008, 2020])).select(
        "date", "exdate", "cp_flag", "strike_price", "iv", "moneyness"
    )
    keys = ["date", "exdate", "strike_price"]
    calls = quotes.filter(cp_flag="C")
    puts = quotes.filter(cp_flag="P")
    gap = (
        calls.join(puts, on=keys)
        .filter(pl.col("moneyness").is_between(0.95, 1.05))
        .select((pl.col("iv") - pl.col("iv_right")).abs())
        .collect()["iv"]
    )
    assert len(gap) > 100_000
    assert gap.median() < 0.003
    assert gap.quantile(0.95) < 0.02


def test_volatility_follows_the_market(filtered):
    """At the money, 2017 was the calmest year and 2008 the wildest. Strikes 10% below the
    index have a higher volatility: the smirk since the crash of 1987."""
    near = filtered.filter(pl.col("days_to_maturity").is_between(20, 45))
    by_year = (
        near.group_by("date")
        .agg(
            level=pl.col("iv").filter(pl.col("moneyness").is_between(0.99, 1.01)).median(),
            low_strike=pl.col("iv").filter(pl.col("moneyness").is_between(0.89, 0.91)).median(),
        )
        .group_by(pl.col("date").dt.year().alias("year"))
        .agg(pl.col("level", "low_strike").mean())
        .collect()
        .to_pandas()
        .set_index("year")
    )
    assert by_year["level"].idxmin() == 2017 and by_year["level"].min() < 0.10
    assert by_year["level"].idxmax() == 2008 and by_year["level"].max() > 0.25
    assert (by_year["low_strike"] > by_year["level"] + 0.03).all()


# ---- the format of the datasets ---------------------------------------------------------------


@pytest.mark.parametrize("name,portfolios", [("hkm", 18), ("cjs", 54)])
def test_layout(name, portfolios, request):
    dataset = request.getfixturevalue(name)
    assert list(dataset.columns) == ["unique_id", "ds", "y"]
    assert not dataset.duplicated(["unique_id", "ds"]).any()
    assert dataset["y"].notna().all()
    returns = wide(dataset)
    assert returns.shape == (MONTHS, portfolios)
    expected = pd.date_range(f"{YEARS[0]}-01-31", periods=MONTHS, freq="ME")
    assert (returns.index == expected).all()
    assert returns.notna().all().all()


def test_hkm_portfolios_are_averages_over_maturities(hkm, cjs):
    """HKM (p. 9). Their portfolios C_900 to P_1100 average 30, 60 and 90 days."""
    pd.testing.assert_frame_equal(
        average_over_maturities(wide(cjs)), wide(hkm), check_like=True, check_names=False
    )


def test_months_compound_every_day(cjs, daily, index_level):
    """The dataset keeps the first day of each month, which the published series leave out."""
    returns = wide(cjs)
    growth = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    assert np.allclose(growth[returns.columns].to_numpy(), returns.to_numpy())
    # The first of the 7,298 days has no return: nothing was held the night before
    assert daily.index.equals(index_level.index[1:].astype(daily.index.dtype))


def test_returns_are_possible(cjs, daily):
    """An empty month must not appear as a zero, and no portfolio can lose everything.
    A leverage near 1/elasticity keeps daily returns in the range of the index's."""
    assert (cjs["y"] != 0).all() and (cjs["y"] > -0.5).all() and (cjs["y"] < 0.5).all()
    assert daily.min().min() > -0.25 and daily.max().max() < 0.20
    # The worst day is February 5, 2018, when the VIX doubled: short puts far below the index
    assert daily.stack().idxmin() == (pd.Timestamp("2018-02-05"), "P_900_30")


# ---- the market ---------------------------------------------------------------------------------


@pytest.mark.parametrize("years", [("1996", "2011"), ("2012", "2024")])
def test_betas_are_near_one(hkm, index_level, years):
    """
    Leverage aims at a beta of one (CJS, p. 236). A short position in puts loses more than
    that in a crash, and calls lose less, so betas fall with moneyness on both sides.
    """
    index = index_level.resample("ME").last().pct_change()
    returns = wide(hkm).loc[years[0] : years[1]].iloc[1:]
    index = index.reindex(returns.index)
    beta = returns.apply(lambda y: y.cov(index) / index.var())
    correlation = returns.corrwith(index)
    calls, puts = [beta[[f"{side}_{m}" for m in MONEYNESS]] for side in "CP"]
    assert 0.9 < calls.iloc[0] < 1.05 and 0.95 < puts.iloc[-1] < 1.15
    assert calls.is_monotonic_decreasing and puts.is_monotonic_decreasing
    assert calls.min() > 0.4 and puts.max() < 1.4
    assert correlation[["C_900", "P_1100"]].min() > 0.98


def test_deep_options_move_with_the_index_each_day(daily, index_level):
    """Low-strike calls are almost the index. A date off by one would break this."""
    index = index_level.pct_change().reindex(daily.index)
    for name in ("C_900_30", "P_1100_30"):
        assert daily[name].corr(index) > 0.97
        for lag in (-1, 1):
            assert abs(daily[name].corr(index.shift(lag))) < 0.2


def test_crashes(hkm):
    """In October 2008 the index fell 16.9%, and in March 2020 12.5%. Short puts lost more."""
    returns = wide(hkm)
    october, march = returns.loc["2008-10-31"], returns.loc["2020-03-31"]
    puts = [f"P_{m}" for m in MONEYNESS]
    assert (october < 0).all()
    assert october[puts].max() < -0.169
    assert march[puts].max() < -0.125
    assert returns["P_900"].idxmin() == pd.Timestamp("2008-10-31")


def test_selling_puts_pays_and_calls_far_out_do_not(hkm):
    """The puzzle of the title of CJS (Table 3): puts with low strikes return the most, and
    returns fall with the strike for both types."""
    mean = wide(hkm).loc[:"2011"].mean() * 100
    calls, puts = [mean[[f"{side}_{m}" for m in MONEYNESS]] for side in "CP"]
    assert puts.is_monotonic_decreasing
    assert calls.iloc[0] > calls.iloc[-1]
    assert puts.min() > calls.max()


# ---- the published returns -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def without_first_day(daily):
    """Our 54 series as the published ones appear to be: without the first day of the month."""
    return published.monthly_by_period(published.drop_first_day_of_month(daily))


def test_matches_the_series_of_hkm(data, without_first_day):
    theirs = published.load_hkm(data(published.MONTHLY))
    table = published.compare(average_over_maturities(without_first_day), theirs)
    assert len(table) == 18
    assert table["correlation"].min() > 0.985 and table["correlation"].mean() > 0.997
    assert (table["mean"] - table["published_mean"]).abs().max() < 0.10
    assert (table["volatility"] / table["published_volatility"] - 1).abs().max() < 0.04
    assert (table["october_2008"] - table["published_october_2008"]).abs().max() < 1.5


def test_matches_the_54_series_of_cjs(data, without_first_day):
    theirs = published.load_cjs(data(published.CJS_PATH.name))
    table = published.compare(without_first_day, theirs)
    assert len(table) == 54
    assert table["correlation"].min() > 0.95 and table["correlation"].mean() > 0.995
    assert (table["mean"] - table["published_mean"]).abs().max() < 0.25
    assert (table["volatility"] / table["published_volatility"] - 1).abs().max() < 0.06


def test_published_series_leave_out_the_first_day(data, daily):
    """The evidence for our one large departure: no other day of the month does this."""
    theirs = published.load_hkm(data(published.MONTHLY))
    fit = published.correlation_without_each_day(daily, theirs, average_over_maturities)
    assert fit.idxmax() == "day 1" and fit["day 1"] > 0.995
    assert fit.drop("day 1").max() < 0.96
    loading = published.first_day_loading(daily, theirs, average_over_maturities)["loading"]
    assert loading.between(0.95, 1.15).all()


@pytest.fixture(scope="module")
def tables(data, daily):
    for name in (published.MONTHLY, published.QUARTERLY):
        data(name)
    return published.compare_hkm_tables(daily)


def test_posted_series_give_tables_4_and_5_of_hkm(tables):
    """Our regressions on their series return the numbers printed in the paper."""
    gap = (tables["posted"] - tables["paper"]).abs()
    prices = ["price of capital risk", "price of market risk"]
    assert gap.drop(prices).max() < 0.0105
    # The posted factors and returns are rounded, and prices of risk magnify that
    assert gap[prices].max() < 0.05


def test_our_series_give_nearly_the_same_tables(tables):
    """1996 to 2011, against the posted series over the same quarters. The market price and
    the intercept are left out: betas on the market are so alike that the two trade off."""
    ours, theirs = tables["ours, first day out"], tables["posted, from 1996"]
    gap = (ours - theirs).abs()
    assert gap["mean excess return"] < 0.06
    assert gap["dispersion of mean excess returns"] < 0.12
    assert gap["mean beta on capital"] < 0.01 and gap["mean beta on the market"] < 0.01
    assert gap["mean R2"] < 0.01 and gap["cross-sectional R2"] < 0.02
    assert gap["price of capital risk"] < 1.5
    assert gap["mean absolute pricing error"] < 0.02
