"""
Level 2 filters: maturity, implied volatility, moneyness and implied interest
rate (CJS 2013, Appendix B, p. 253). They run in the order of Table B.1.
"""

import polars as pl

from bsm_pricer import implied_volatility
from implied_rates import PAIR_TERMS, add_parity_rate, pair_calls_and_puts, rates_by_maturity
from option_quotes import DAYS_PER_YEAR


def add_implied_volatility(quotes, rate_column, name):
    """Add the BSM implied volatility of the midpoint, using `rate_column` as the rate.

    NaN where the quote implies a negative time value.
    """
    volatility = implied_volatility(
        price=quotes["mid_price"].to_numpy(),
        spot=quotes["close"].to_numpy(),
        strike=quotes["strike_price"].to_numpy(),
        years=quotes["days_to_maturity"].to_numpy() / DAYS_PER_YEAR,
        rate=quotes[rate_column].to_numpy(),
        dividend_yield=quotes["dividend_yield"].to_numpy(),
        is_call=(quotes["cp_flag"] == "C").to_numpy(),
    )
    return quotes.with_columns(pl.Series(name, volatility))


def days_to_maturity_filter(quotes, min_days=7, max_days=180):
    """Remove options with fewer than 7 or more than 180 calendar days to run."""
    return quotes.filter(pl.col("days_to_maturity").is_between(min_days, max_days))


def iv_range_filter(quotes, min_iv=0.05, max_iv=1.00):
    """Remove quotes whose T-bill implied volatility is below 5% or above 100%.

    A quote whose volatility cannot be computed passes. The paper removes those
    later, once the parity-implied rate is known.
    """
    in_range = pl.col("iv_tbill").is_between(min_iv, max_iv)
    return quotes.filter(in_range | pl.col("iv_tbill").is_nan())


def moneyness_filter(quotes, min_moneyness=0.8, max_moneyness=1.2):
    """Remove options with strike / index below 0.8 or above 1.2."""
    return quotes.filter(pl.col("moneyness").is_between(min_moneyness, max_moneyness))


def negative_rate_filter(quotes):
    """Remove both legs of every pair whose parity-implied rate is negative.

    Returns the surviving quotes and the surviving pairs. A quote without a
    matching put or call has no implied rate and passes.
    """
    pairs = add_parity_rate(pair_calls_and_puts(quotes))
    keep = (pl.col("pair_rate") >= 0) & pl.col("pair_rate").is_not_nan()
    rejected = pairs.filter(~keep)
    return quotes.join(rejected, on=PAIR_TERMS, how="anti"), pairs.filter(keep)


def add_rate_and_volatility(quotes, pairs):
    """Attach the parity-implied rate and the implied volatility based on it.

    From here on these are the only rate and volatility used (p. 253-254).
    """
    quotes = quotes.join(rates_by_maturity(quotes, pairs), on=["date", "exdate"], how="left")
    return add_implied_volatility(quotes, rate_column="parity_rate", name="iv")


def unable_to_compute_iv_filter(quotes):
    """Remove quotes that imply a negative time value."""
    return quotes.filter(pl.col("iv").is_not_nan())
