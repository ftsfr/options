"""
Load the raw OptionMetrics quotes in the units the rest of the pipeline uses.

`pull_option_data.py` caches the quotes as WRDS returns them, in chunks. This
module reads those chunks one calendar year at a time, which bounds memory: the
sample has 44 million rows.
"""

from datetime import date
from typing import NamedTuple

import polars as pl

from date_config import DATE_RANGE, PULL_CHUNKS, raw_filename

# Every quote left after duplicates are resolved, before any other filter. The
# portfolio step looks here for sale prices, because the paper applies its
# filters only when an option is bought (CJS 2013, pp. 236 and 252).
UNFILTERED_FILENAME = f"unfiltered_quotes_{DATE_RANGE}.parquet"

# The terms that identify one option contract on one day.
QUOTE_TERMS = ["date", "exdate", "cp_flag", "strike_price"]

DAYS_PER_YEAR = 365


class Partition(NamedTuple):
    """One calendar year within one raw chunk.

    January 2012 ends the paper's sample and also the first chunk, so the
    partitions of the first chunk are exactly the paper's OptionMetrics sample.
    """

    chunk_start: date
    chunk_end: date
    year: int


def list_partitions():
    """All partitions in date order."""
    return [
        Partition(start, end, year)
        for start, end in PULL_CHUNKS
        for year in range(start.year, end.year + 1)
    ]


def load_tbill_rates(data_dir):
    """Three-month T-bill rate by date, as an annual decimal.

    The rate is missing on days when the bond market is closed and options
    trade (Columbus Day, for example). Those days take the last observed rate,
    in date order.
    """
    chunks = [
        pl.scan_parquet(data_dir / raw_filename(start, end)).select("date", "tb_m3")
        for start, end in PULL_CHUNKS
    ]
    return (
        pl.concat(chunks)
        .group_by(pl.col("date").cast(pl.Date))
        .agg(pl.col("tb_m3").max() / 100)
        .sort("date")
        .with_columns(pl.col("tb_m3").forward_fill())
        .collect()
    )


def standardize_units(raw):
    """Convert WRDS units and add the columns every later step needs.

    WRDS quotes the strike at 1000 times its value. Prices are bid-ask
    midpoints (CJS 2013, p. 236) and moneyness is strike over index (p. 235).
    The vendor's implied volatility is left out: the paper computes its own.
    """
    return raw.select(
        pl.col("date").cast(pl.Date),
        pl.col("exdate").cast(pl.Date),
        "cp_flag",
        strike_price=pl.col("strike_price") / 1000,
        close="close",
        best_bid="best_bid",
        best_offer="best_offer",
        volume="volume",
        open_interest="open_interest",
    ).with_columns(
        mid_price=(pl.col("best_bid") + pl.col("best_offer")) / 2,
        moneyness=pl.col("strike_price") / pl.col("close"),
        days_to_maturity=(pl.col("exdate") - pl.col("date")).dt.total_days().cast(pl.Int32),
    )


def load_partition(data_dir, partition, tbill_rates):
    """Raw quotes for one partition, in pipeline units, with the T-bill rate."""
    path = data_dir / raw_filename(partition.chunk_start, partition.chunk_end)
    raw = pl.scan_parquet(path).filter(pl.col("date").dt.year() == partition.year)
    return standardize_units(raw).collect().join(tbill_rates, on="date", how="left")
