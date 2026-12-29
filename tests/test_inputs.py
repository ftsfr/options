"""
Do the pulled quotes look like the SPX option market? Checks on the files in _data.

The limits come from how this market works and from public numbers. If a new pull fails one
of them, look at the data before changing the limit.
"""

from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pandas.tseries.holiday import (
    MO,
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

from date_config import RAW_FILENAMES, YEARS
from option_quotes import standardize_units


@pytest.fixture(scope="module")
def raw(data):
    """The files as WRDS returns them: strikes times 1000, T-bill rates in percent."""
    return pl.concat([pl.scan_parquet(data(name)) for name in RAW_FILENAMES])


@pytest.fixture(scope="module")
def days(raw):
    """Facts about each trading day, from one pass over the 44 million quotes."""
    bid, offer, strike = pl.col("best_bid"), pl.col("best_offer"), pl.col("strike_price")
    is_call = pl.col("cp_flag") == "C"
    value_limit = pl.when(is_call).then(pl.col("close")).otherwise(strike / 1000)
    return (
        raw.group_by(pl.col("date").cast(pl.Date))
        .agg(
            quotes=pl.len(),
            calls=is_call.sum(),
            puts=(pl.col("cp_flag") == "P").sum(),
            expirations=pl.col("exdate").n_unique(),
            close=pl.col("close").first(),
            closes=pl.col("close").n_unique(),
            tbill=pl.col("tb_m3").first(),
            other_index=(pl.col("secid") != 108105).sum(),
            other_size=(pl.col("contract_size") != 100).sum(),
            missing=(bid.is_null() | offer.is_null() | pl.col("exdate").is_null()).sum(),
            negative_bid=(bid < 0).sum(),
            crossed=(bid > offer).sum(),
            too_dear=(bid > value_limit).sum(),
            expired=(pl.col("exdate") < pl.col("date")).sum(),
            odd_strike=(strike % 5000 != 0).sum(),
            median_strike=strike.median() / 1000,
        )
        .sort("date")
        .collect()
        .to_pandas()
        .set_index("date")
    )


# ---- the quotes ---------------------------------------------------------------------------


def test_only_standard_spx_options(days):
    assert days[["other_index", "other_size", "missing", "expired"]].sum().sum() == 0
    assert (days["calls"] + days["puts"] == days["quotes"]).all()
    # Every strike has a call and a put
    assert (days["calls"] / days["quotes"]).between(0.45, 0.55).all()


def test_strikes_are_index_points_times_1000(days):
    """SPX strikes are 5 points apart. A strike in other units would not be near the index."""
    assert days["odd_strike"].sum() <= 2  # one call and one put with strike 1562, in 2007
    # In the autumn of 2008 the index fell away from the listed strikes, up to a ratio of 1.4
    ratio = days["median_strike"] / days["close"]
    assert ratio.between(0.8, 1.45).all()
    assert 0.9 < ratio.median() < 1.05


def test_quotes_respect_arbitrage_bounds(days):
    """A call is worth less than the index, and a put less than its strike."""
    assert days["negative_bid"].sum() == 0
    assert days["too_dear"].sum() == 0
    assert days["crossed"].sum() <= 25  # 20 of 44 million, 16 of them on November 1, 2013


def test_prices_are_monotone_in_the_strike(raw):
    """A higher strike makes a call cheaper and a put dearer, up to a tick of noise."""
    sample = (
        standardize_units(raw.filter(pl.col("date").dt.year().is_in([1997, 2008])))
        .filter(pl.col("best_bid") > 0)
        .sort("date", "exdate", "cp_flag", "strike_price")
        .with_columns(
            change=pl.col("mid_price").diff().over("date", "exdate", "cp_flag"),
        )
        .drop_nulls("change")
        .collect()
    )
    sign = pl.when(pl.col("cp_flag") == "C").then(-1).otherwise(1)
    assert sample.select((sign * pl.col("change") < -0.10).mean()).item() < 0.005


# ---- the calendar -------------------------------------------------------------------------


class ExchangeHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        # Martin Luther King's day: the exchange has closed on it since 1998
        Holiday(
            "King", month=1, day=1, offset=pd.DateOffset(weekday=MO(3)), start_date="1998-01-01"
        ),
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def test_every_trading_day_is_there(days):
    """The calendar of the exchange, with its unplanned closings. A lost day would turn
    two daily returns into one, and an extra day would be a stale quote."""
    unplanned = [
        *pd.date_range("2001-09-11", "2001-09-14"),  # the attacks
        pd.Timestamp("2004-06-11"),  # mourning for President Reagan
        pd.Timestamp("2007-01-02"),  # for President Ford
        *pd.date_range("2012-10-29", "2012-10-30"),  # hurricane Sandy
        pd.Timestamp("2018-12-05"),  # for President Bush
    ]
    # OptionMetrics starts on January 4, 1996
    expected = pd.bdate_range("1996-01-04", f"{YEARS[-1]}-12-31")
    expected = expected.difference(ExchangeHolidays().holidays("1996", f"{YEARS[-1] + 1}"))
    expected = expected.difference(unplanned)
    got = pd.DatetimeIndex(days.index)
    assert got.difference(expected).empty and expected.difference(got).empty


def test_the_chain_grows_with_the_market(days):
    """At least 7 expirations each day. Weekly options came in 2005, daily ones by 2022."""
    year = pd.DatetimeIndex(days.index).year
    expirations = days["expirations"].groupby(year).median()
    assert days["expirations"].min() >= 7
    assert expirations[1996] == 8
    assert expirations[2024] > 45
    quotes = days["quotes"].groupby(year).sum()
    assert (quotes.pct_change().dropna() > -0.15).all()


def test_expirations_fall_on_the_right_weekday(raw):
    """
    Monthly options expired on a Saturday until January 2015, and on the Friday since. Some
    long options listed earlier kept their Saturday in December 2015.
    """
    dates = raw.select(pl.col("exdate").cast(pl.Date).unique()).collect()["exdate"]
    dates = pd.DatetimeIndex(dates.to_pandas())
    saturdays = pd.Series(dates[dates.dayofweek == 5]).dt.year.value_counts()
    assert (saturdays.loc[1996:2014] >= 12).all()
    assert saturdays.get(2015, 0) <= 2
    assert saturdays.index.max() <= 2015
    assert (dates.dayofweek != 6).all()
    # Tuesdays and Thursdays were added in April and May 2022, so 2023 has every weekday
    assert len(dates[dates.year == 2023]) == 250


# ---- the index and the T-bill rate ------------------------------------------------------------


@pytest.mark.parametrize(
    "day,close",
    [
        ("2000-03-24", 1527.46),  # the peak of the dot-com boom
        ("2007-10-09", 1565.15),  # the peak before the financial crisis
        ("2009-03-09", 676.53),  # the bottom
        ("2020-03-23", 2237.40),  # the bottom of the pandemic
        ("2024-12-31", 5881.63),
    ],
)
def test_index_on_known_days(days, day, close):
    assert days.loc[day, "close"] == pytest.approx(close, abs=0.01)


def test_largest_moves_of_the_index(days):
    assert (days["closes"] == 1).all()
    change = days["close"].pct_change()
    assert change.idxmin() == pd.Timestamp("2020-03-16")
    assert change.min() == pytest.approx(-0.1198, abs=1e-3)
    assert change.idxmax() == pd.Timestamp("2008-10-13")
    assert change.max() == pytest.approx(0.1158, abs=1e-3)


def test_tbill_rate_is_in_percent(days):
    rate = days["tbill"].groupby(pd.DatetimeIndex(days.index).year).mean()
    assert 5.5 < rate[2000] < 6.2
    assert rate[2011] < 0.10  # near zero, and lower than a decimal of 5% would be in 2000
    assert 4.8 < rate[2023] < 5.4
    # The bond market closes on two days that stocks trade: Columbus Day and Veterans Day
    missing = pd.DatetimeIndex(days.index[days["tbill"].isna()])
    assert missing.year.value_counts().max() <= 3
    assert set(missing[missing.year >= 1998].month) <= {10, 11}


# ---- the volatility index -------------------------------------------------------------------------


def vix_variance(quotes, rate):
    """Years to expiration and the variance of the Cboe's formula, for one expiration."""
    years = quotes["days"].iloc[0] / 365
    growth = np.exp(rate * years)
    quotes = quotes[quotes["best_bid"] > 0].drop_duplicates(["strike_price", "cp_flag"])
    prices = quotes.pivot(index="strike_price", columns="cp_flag", values="mid_price")
    pairs = prices.dropna()
    gap = pairs["C"] - pairs["P"]
    at_the_money = gap.abs().idxmin()
    forward = at_the_money + growth * gap[at_the_money]
    center = pairs.index[pairs.index <= forward].max()
    out_of_the_money = pd.concat(
        [
            prices["P"][prices.index < center].dropna(),
            pairs.loc[[center]].mean(axis=1),
            prices["C"][prices.index > center].dropna(),
        ]
    )
    strike = out_of_the_money.index.to_numpy()
    width = np.gradient(np.arange(len(strike))) * np.gradient(strike, np.arange(len(strike)))
    total = (width / strike**2 * growth * out_of_the_money.to_numpy()).sum()
    return years, 2 / years * total - (forward / center - 1) ** 2 / years


# The close of the Cboe's VIX, which it computes from these same options
VIX = {
    date(1998, 8, 31): 44.28,  # Russia defaults
    date(2000, 3, 24): 23.31,
    date(2002, 7, 23): 44.92,
    date(2005, 7, 20): 10.23,
    date(2008, 10, 27): 80.06,  # the financial crisis
    date(2008, 11, 20): 80.86,
    date(2011, 8, 8): 48.00,  # the US loses its AAA rating
    date(2013, 3, 14): 11.30,
    date(2017, 11, 3): 9.14,  # the lowest close at the time
    date(2020, 2, 19): 14.38,
    date(2020, 3, 16): 82.69,  # the highest close ever
    date(2020, 3, 18): 76.45,
    date(2022, 6, 13): 34.02,
    date(2023, 12, 12): 12.07,
    date(2024, 8, 5): 38.57,
}


def test_quotes_give_the_known_vix(raw):
    """
    Prices, strikes, expirations and dates must all be right for this to work. The Cboe
    uses other quotes of the day and drops far strikes, so the match is not exact.
    """
    sample = standardize_units(raw.filter(pl.col("date").cast(pl.Date).is_in(list(VIX)))).collect()
    rates = dict(
        raw.filter(pl.col("date").cast(pl.Date).is_in(list(VIX)))
        .select(pl.col("date").cast(pl.Date), "tb_m3")
        .unique()
        .collect()
        .iter_rows()
    )
    frame = sample.rename({"days_to_maturity": "days"}).to_pandas()
    ours = {}
    for day, chain in frame.groupby("date"):
        day = pd.Timestamp(day).date()
        sizes = chain.groupby("days").size()
        maturities = sizes.index[(sizes > 30) & (sizes.index >= 8)]
        near = maturities[maturities <= 30].max()
        near = maturities[0] if np.isnan(near) else near
        far = maturities[(maturities > 30) & (maturities != near)].min()
        (t1, v1), (t2, v2) = (
            vix_variance(chain[chain["days"] == m], rates[day] / 100) for m in (near, far)
        )
        month = 30 / 365
        variance = (t1 * v1 * (t2 - month) + t2 * v2 * (month - t1)) / (t2 - t1) / month
        ours[day] = 100 * np.sqrt(variance)
    ratio = pd.Series(ours) / pd.Series(VIX)
    assert len(ratio.dropna()) == len(VIX)
    assert ratio.between(0.90, 1.10).all()
    assert (ratio - 1).abs().median() < 0.04
