"""
Interest rates and dividend yields implied by put-call parity.

CJS (2013, p. 253) replace the T-bill rate with the rate implied by put-call
parity, since T-bill rates leave put and call implied volatilities misaligned.
For a European index option with dividend yield q and maturity T,

    C - P = S exp(-q T) - K exp(-r T).

The paper takes q from OptionMetrics. This pipeline does not pull that field, so
q is estimated from the same quotes: across strikes of one maturity, C - P is
linear in K with slope -exp(-r T) and intercept S exp(-q T).
"""

import polars as pl

from option_quotes import DAYS_PER_YEAR

PAIR_TERMS = ["date", "exdate", "strike_price"]

# Dividend yield estimation. Short maturities are left out because a small
# pricing error divided by a short maturity becomes a large error in q.
MIN_DAYS, MAX_DAYS = 60, 365
MIN_PAIRS = 5
PLAUSIBLE_YIELD = (-0.02, 0.08)
SMOOTHING_DAYS = 21

# Moneyness range of the pairs that set the rate for a maturity (p. 253).
RATE_MONEYNESS = (0.95, 1.05)


def pair_calls_and_puts(quotes):
    """One row per date, expiration and strike quoted as both a call and a put."""
    calls = quotes.filter(pl.col("cp_flag") == "C").rename({"mid_price": "call_price"})
    puts = quotes.filter(pl.col("cp_flag") == "P").select(
        *PAIR_TERMS, put_price=pl.col("mid_price")
    )
    return calls.join(puts, on=PAIR_TERMS)


def daily_dividend_yield(quotes):
    """Median dividend yield implied by each day's quotes, before smoothing.

    Fits the line described in the module docstring to every maturity with at
    least `MIN_PAIRS` pairs within 10% of the money.
    """
    usable = quotes.filter(
        pl.col("days_to_maturity").is_between(MIN_DAYS, MAX_DAYS),
        pl.col("moneyness").is_between(0.9, 1.1),
    )
    pairs = pair_calls_and_puts(usable).with_columns(
        difference=pl.col("call_price") - pl.col("put_price")
    )
    lines = (
        pairs.group_by("date", "exdate", "days_to_maturity", "close")
        .agg(
            pl.len().alias("pairs"),
            slope=pl.cov("strike_price", "difference") / pl.col("strike_price").var(),
            mean_difference=pl.col("difference").mean(),
            mean_strike=pl.col("strike_price").mean(),
        )
        .filter(pl.col("pairs") >= MIN_PAIRS, pl.col("slope") < 0)
        .with_columns(
            intercept=pl.col("mean_difference") - pl.col("slope") * pl.col("mean_strike")
        )
    )
    return (
        lines.with_columns(
            dividend_yield=-(pl.col("intercept") / pl.col("close")).log()
            * DAYS_PER_YEAR
            / pl.col("days_to_maturity")
        )
        .filter(pl.col("dividend_yield").is_between(*PLAUSIBLE_YIELD))
        .group_by("date")
        .agg(pl.col("dividend_yield").median())
    )


def smooth_dividend_yield(daily_yield):
    """Trailing median of the daily yields, which uses no later information."""
    return daily_yield.sort("date").with_columns(
        pl.col("dividend_yield").rolling_median(SMOOTHING_DAYS, min_samples=1)
    )


def add_dividend_yield(quotes, dividend_yields):
    """Attach the latest dividend yield known on each quote date."""
    return quotes.sort("date").join_asof(dividend_yields, on="date", strategy="backward")


def add_parity_rate(pairs):
    """Interest rate at which each put-call pair satisfies parity at midpoints."""
    maturity = pl.col("days_to_maturity") / DAYS_PER_YEAR
    discounted_spot = pl.col("close") * (-pl.col("dividend_yield") * maturity).exp()
    discounted_strike = discounted_spot - pl.col("call_price") + pl.col("put_price")
    return pairs.with_columns(
        pair_rate=-(discounted_strike / pl.col("strike_price")).log() / maturity
    )


def rates_by_maturity(quotes, pairs):
    """Parity-implied rate for every date and expiration in `quotes` (p. 253).

    The rate is the median over pairs with moneyness between 0.95 and 1.05.
    Expirations without such a pair are interpolated across the day's other
    maturities, flat beyond the first and last. A day with no pair at all takes
    its T-bill rate plus the most recent day's median gap over T-bills. The
    paper says it interpolates across maturities, then days, and gives no formula.
    """
    near_the_money = pairs.filter(pl.col("moneyness").is_between(*RATE_MONEYNESS))
    medians = near_the_money.group_by("date", "exdate").agg(parity_rate=pl.col("pair_rate").median())

    grid = (
        quotes.select("date", "exdate", "days_to_maturity", "tb_m3")
        .unique()
        .join(medians, on=["date", "exdate"], how="left")
        .sort("date", "days_to_maturity")
        .with_columns(pl.col("parity_rate").interpolate_by("days_to_maturity").over("date"))
        .with_columns(pl.col("parity_rate").forward_fill().backward_fill().over("date"))
    )
    last_gap = (
        grid.group_by("date")
        .agg(gap=(pl.col("parity_rate") - pl.col("tb_m3")).median())
        .sort("date")
        .with_columns(pl.col("gap").forward_fill().fill_null(0.0))
    )
    return (
        grid.join(last_gap, on="date")
        .with_columns(pl.coalesce("parity_rate", pl.col("tb_m3") + pl.col("gap")).alias("parity_rate"))
        .select("date", "exdate", "parity_rate")
    )
