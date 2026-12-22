"""
Level 3 filters: outliers in implied volatility and in the parity-implied rate
(CJS 2013, Appendix B, p. 254).

Both compare a quote's distance from a reference with the standard deviation of
that distance over the whole sample. The published paper does not state the
cutoff. The authors' November 2009 working paper (p. 24) uses two standard
deviations for both, and that is used here.

A whole-sample standard deviation uses later data to filter earlier quotes. The
paper does this too, so it is kept, but it is a mild look-ahead, and extending
the sample changes the thresholds for earlier years.
"""

import numpy as np
import polars as pl

from implied_rates import PAIR_TERMS, add_parity_rate, pair_calls_and_puts

CUTOFF_IN_STANDARD_DEVIATIONS = 2.0
MONEYNESS_BIN_WIDTH = 0.05


def fit_log_iv_curve(moneyness, log_iv):
    """Fitted values of a quadratic in moneyness through one curve's log IVs.

    With three quotes a quadratic would fit exactly and could never flag an
    outlier, so a line is fitted, as in the 2009 working paper. Fewer than three
    quotes are their own fit.
    """
    if len(moneyness) < 3:
        return log_iv
    degree = 2 if len(moneyness) > 3 else 1
    design = np.vander(moneyness - 1, degree + 1)
    coefficients = np.linalg.lstsq(design, log_iv, rcond=None)[0]
    return design @ coefficients


def add_iv_distance(quotes):
    """Add each IV's relative distance from its fitted curve, and its moneyness bin.

    One curve is fitted for each date, expiration and option type. Bins are
    centered on 0.80, 0.85, ..., 1.20.
    """
    curve = ["date", "exdate", "cp_flag"]
    quotes = quotes.sort(*curve, "strike_price")
    curve_id = quotes.select(pl.struct(curve).rle_id()).to_series().to_numpy()
    starts = np.flatnonzero(np.diff(curve_id, prepend=-1))

    moneyness = quotes["moneyness"].to_numpy()
    log_iv = np.log(quotes["iv"].to_numpy())
    fitted = np.empty(len(quotes))
    for start, end in zip(starts, np.append(starts[1:], len(quotes))):
        fitted[start:end] = fit_log_iv_curve(moneyness[start:end], log_iv[start:end])

    return quotes.with_columns(
        pl.Series("iv_distance", np.exp(log_iv - fitted) - 1),
        moneyness_bin=(pl.col("moneyness") / MONEYNESS_BIN_WIDTH).round(0) * MONEYNESS_BIN_WIDTH,
    )


def iv_outlier_filter(quotes):
    """Remove quotes more than two standard deviations from their fitted IV curve.

    The standard deviation is taken within a moneyness bin, over all dates and
    maturities. Expects the columns added by `add_iv_distance`.
    """
    threshold = CUTOFF_IN_STANDARD_DEVIATIONS * pl.col("iv_distance").std().over("moneyness_bin")
    return quotes.filter((pl.col("iv_distance").abs() <= threshold).fill_null(True))


def put_call_parity_filter(quotes):
    """Remove both legs of pairs whose implied rate is far from the day's median.

    The distance is measured from the median over all pairs on the date, and its
    standard deviation is pooled over the sample. Quotes without a matching put
    or call are kept: in Table B.1 the surviving calls and puts differ in
    number, so the paper kept them too.
    """
    pairs = add_parity_rate(pair_calls_and_puts(quotes)).select(
        *PAIR_TERMS, distance=pl.col("pair_rate") - pl.col("pair_rate").median().over("date")
    )
    threshold = CUTOFF_IN_STANDARD_DEVIATIONS * pairs["distance"].std()
    outliers = pairs.filter(pl.col("distance").abs() > threshold)
    return quotes.join(outliers, on=PAIR_TERMS, how="anti")
