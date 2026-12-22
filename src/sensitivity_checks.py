"""
Measure how much three choices in the portfolio step matter.

- Cash rate: the baseline lends and borrows at the parity-implied rate, the
  alternative at the three-month T-bill rate.
- Weight cutoff: the baseline drops options below 1% of the portfolio's largest
  weight, the alternative those below 1% of the portfolio, as the paper states.
- Thin days: the baseline does not rebalance when no filtered quote of the type
  is near the money, the alternative only when there is no filtered quote at all.

It also lists the days on which the portfolios are not rebalanced.

See docs_src/replication_notes.md for why each baseline was chosen.
"""

import sys

sys.path.insert(0, "./src")

import numpy as np
import pandas as pd
import polars as pl

import chartbook
from calc_portfolios import (
    DAILY_FILENAME,
    MONEYNESS_TARGETS,
    REBALANCING_MONEYNESS,
    WEIGHT_CUTOFF,
    average_over_maturities,
    compound_to_months,
    compute_daily_returns,
    portfolio_name,
)
from date_config import FINAL_FILENAME
from option_quotes import UNFILTERED_FILENAME

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
OUTPUT_DIR = BASE_DIR / "_output"

PERIODS = {"1996-01 to 2012-01": ("1996-01", "2012-01"), "2012-02 to end": ("2012-02", None)}


def trim_relative_to_portfolio(weights):
    """The paper's rule: drop options with a portfolio weight below 1% (p. 236).

    A portfolio in which every option falls below 1% holds nothing.
    """
    kept = np.where(weights >= WEIGHT_CUTOFF, weights, 0.0)
    total = kept.sum(axis=1, keepdims=True)
    return np.divide(kept, total, out=np.zeros_like(kept), where=total > 0)


def days_not_rebalanced(filtered, unfiltered):
    """Trading days without a filtered quote near the money, by option type.

    `quotes` counts the filtered quotes of the type on that day, and `nearest`
    is the moneyness of the one closest to the money.
    """
    trading_days = unfiltered.select("date").unique()
    types = pl.LazyFrame({"cp_flag": ["C", "P"]})
    by_day = filtered.group_by("date", "cp_flag").agg(
        quotes=pl.len(),
        nearest=pl.col("moneyness").sort_by((pl.col("moneyness") - 1).abs()).first(),
        near_the_money=pl.col("moneyness").is_between(*REBALANCING_MONEYNESS).any(),
    )
    return (
        trading_days.join(types, how="cross")
        .join(by_day, on=["date", "cp_flag"], how="left")
        .with_columns(pl.col("quotes").fill_null(0), pl.col("near_the_money").fill_null(False))
        .filter(~pl.col("near_the_money"))
        .drop("near_the_money")
        .sort("date", "cp_flag")
        .collect()
    )


def summarize(baseline, alternative):
    """Compare two sets of daily returns, by type of option and period.

    Monthly figures use only the months in which both have a full set of returns.
    """
    rows = []
    for label, (start, end) in PERIODS.items():
        days_without_position = alternative.loc[start:end].isna()
        months = compound_to_months(alternative).loc[start:end]
        first = average_over_maturities(compound_to_months(baseline)).loc[start:end]
        second = average_over_maturities(months)
        first = first.where(second.notna())
        for cp_flag in ("C", "P"):
            names = [portfolio_name(cp_flag, m) for m in MONEYNESS_TARGETS]
            of_type = f"^{cp_flag}_"
            rows.append(
                {
                    "period": label,
                    "type": cp_flag,
                    "baseline_mean_pct": first[names].mean().mean() * 100,
                    "alternative_mean_pct": second[names].mean().mean() * 100,
                    "mean_abs_difference_pct": (second - first)[names].abs().mean().mean() * 100,
                    "largest_difference_pct": (second - first)[names].abs().max().max() * 100,
                    "lowest_correlation": second[names].corrwith(first[names]).min(),
                    "share_of_days_without_position": days_without_position.filter(regex=of_type)
                    .to_numpy()
                    .mean(),
                    "share_of_months_lost": months.filter(regex=of_type).isna().to_numpy().mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    baseline = pd.read_parquet(DATA_DIR / DAILY_FILENAME)
    quotes = {
        "filtered": pl.scan_parquet(DATA_DIR / FINAL_FILENAME),
        "unfiltered": pl.scan_parquet(DATA_DIR / UNFILTERED_FILENAME),
    }
    alternatives = {
        "cash earns the T-bill rate": {"cash_rate_column": "tb_m3"},
        "1% cutoff on the portfolio weight": {"trim_weights": trim_relative_to_portfolio},
        "rebalanced on thin days": {"rebalancing_moneyness": (0, np.inf)},
    }
    tables = []
    for label, arguments in alternatives.items():
        table = summarize(baseline, compute_daily_returns(**quotes, **arguments))
        table.insert(0, "alternative", label)
        tables.append(table)

    result = pd.concat(tables, ignore_index=True)
    result.to_csv(OUTPUT_DIR / "sensitivity_checks.csv", index=False)
    print(result.round(4).to_string(index=False))

    held = days_not_rebalanced(**quotes)
    held.write_csv(OUTPUT_DIR / "days_not_rebalanced.csv")
    print(f"\n=== Days on which portfolios are not rebalanced ===\n{held}")


if __name__ == "__main__":
    main()
