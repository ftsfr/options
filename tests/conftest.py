"""Make the pipeline's modules importable, and supply synthetic option quotes."""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "_data"
sys.path.insert(0, str(BASE_DIR / "src"))

from bsm_pricer import bsm_price  # noqa: E402

RATE = 0.04
DIVIDEND_YIELD = 0.02
VOLATILITY = 0.20
STRIKES = np.arange(850.0, 1151.0, 25.0)


@pytest.fixture(scope="session")
def data():
    """Path of a file in _data. The test is skipped if the file has not been built."""

    def path(name):
        file = DATA_DIR / name
        if not file.exists():
            pytest.skip(f"needs _data/{name}: run `uv run doit` first")
        return file

    return path


def weekdays(start, count):
    """The first `count` weekdays from `start` on."""
    days = []
    day = start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def make_quotes(days, closes, expirations, volatility=VOLATILITY):
    """A BSM-priced chain of calls and puts, with the filtered quotes' columns."""
    rows = [
        (day, expiration, cp_flag, strike, close)
        for day, close in zip(days, closes)
        for expiration in expirations
        if expiration > day
        for cp_flag in ("C", "P")
        for strike in STRIKES
    ]
    quotes = pl.DataFrame(
        rows, schema=["date", "exdate", "cp_flag", "strike_price", "close"], orient="row"
    ).with_columns(
        moneyness=pl.col("strike_price") / pl.col("close"),
        days_to_maturity=(pl.col("exdate") - pl.col("date")).dt.total_days().cast(pl.Int32),
        dividend_yield=pl.lit(DIVIDEND_YIELD),
        parity_rate=pl.lit(RATE),
        tb_m3=pl.lit(RATE - 0.005),
        iv=pl.lit(volatility),
    )
    price = bsm_price(
        spot=quotes["close"].to_numpy(),
        strike=quotes["strike_price"].to_numpy(),
        years=quotes["days_to_maturity"].to_numpy() / 365,
        rate=RATE,
        dividend_yield=DIVIDEND_YIELD,
        volatility=volatility,
        is_call=(quotes["cp_flag"] == "C").to_numpy(),
    )
    return quotes.with_columns(pl.Series("mid_price", price))


@pytest.fixture
def chain():
    """Forty trading days of quotes with four expirations and a moving index."""
    days = weekdays(date(2001, 1, 2), 40)
    moves = 0.01 * np.sin(np.arange(40))
    closes = list(1000 * np.cumprod(1 + moves))
    expirations = [date(2001, 2, 17), date(2001, 3, 17), date(2001, 4, 21), date(2001, 6, 16)]
    return make_quotes(days, closes, expirations)
