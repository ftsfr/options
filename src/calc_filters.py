"""
Apply the filters of CJS (2013), Appendix B, to the SPX option quotes.

The sample is about 44 million raw rows, so the work runs in three stages:

1. Year by year: resolve duplicates, save the unfiltered quotes that later
   supply sale prices, remove zero bids, and estimate the dividend yield.
2. Year by year: the Level 2 filters, which only compare quotes within a day.
3. All years together: the Level 3 filters, whose thresholds are standard
   deviations over the whole sample.

A count of quotes after every filter is written to _output, so that it can be
set beside the paper's Table B.1.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, "./src")

import polars as pl
import pyarrow.parquet as pq

import chartbook
import implied_rates
import level_1_filters as f1
import level_2_filters as f2
import level_3_filters as f3
from date_config import (
    DATE_RANGE,
    FINAL_FILENAME,
    L1_FILENAME,
    L2_FILENAME,
    L3_FILENAME,
    L3_IV_ONLY_FILENAME,
)
from option_quotes import (
    QUOTE_TERMS,
    UNFILTERED_FILENAME,
    list_partitions,
    load_partition,
    load_tbill_rates,
)

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
OUTPUT_DIR = BASE_DIR / "_output"

DIAGNOSTICS_FILENAME = f"filter_diagnostics_{DATE_RANGE}.csv"


class IncrementalParquet:
    """Append row groups to one parquet file without holding the whole frame."""

    def __init__(self, path):
        self.path = path
        self._writer = None

    def write(self, frame):
        table = frame.to_arrow()
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.path, table.schema)
        self._writer.write_table(table)

    def close(self):
        if self._writer is not None:
            self._writer.close()


def count_by_partition(quotes):
    """Number of quotes in each partition, as {(chunk_start, year): count}."""
    counts = quotes.group_by("chunk_start", pl.col("date").dt.year()).len()
    return {(chunk, year): n for chunk, year, n in counts.iter_rows()}


def run_level_1():
    """Stage 1. Returns the dividend yields and the quote counts by partition."""
    tbill_rates = load_tbill_rates(DATA_DIR)
    unfiltered_file = IncrementalParquet(DATA_DIR / UNFILTERED_FILENAME)
    l1_file = IncrementalParquet(DATA_DIR / L1_FILENAME)
    daily_yields, counts = [], []

    for partition in list_partitions():
        quotes = load_partition(DATA_DIR, partition, tbill_rates)
        count = {"chunk_start": partition.chunk_start, "year": partition.year, "raw": len(quotes)}
        quotes = f1.identical_filter(quotes)
        count["identical"] = len(quotes)
        quotes = f1.same_terms_filter(quotes)
        count["same_terms"] = len(quotes)
        unfiltered_file.write(quotes.select(*QUOTE_TERMS, "close", "mid_price"))

        quotes = f1.zero_bid_filter(quotes)
        count["zero_bid"] = len(quotes)
        l1_file.write(quotes.with_columns(chunk_start=pl.lit(partition.chunk_start)))

        daily_yields.append(implied_rates.daily_dividend_yield(quotes))
        counts.append(count)
        print(f"   {partition.year}: raw {count['raw']:>9,} -> Level 1 {len(quotes):>9,}")

    unfiltered_file.close()
    l1_file.close()
    return implied_rates.smooth_dividend_yield(pl.concat(daily_yields)), counts


def run_level_2(quotes, count):
    """Stage 2 for one partition. Records the count after each filter in `count`."""
    quotes = f2.days_to_maturity_filter(quotes)
    count["days_to_maturity"] = len(quotes)
    quotes = f2.add_implied_volatility(quotes, rate_column="tb_m3", name="iv_tbill")
    quotes = f2.iv_range_filter(quotes)
    count["iv_range"] = len(quotes)
    quotes = f2.moneyness_filter(quotes)
    count["moneyness"] = len(quotes)
    quotes, pairs = f2.negative_rate_filter(quotes)
    count["negative_rate"] = len(quotes)
    quotes = f2.add_rate_and_volatility(quotes, pairs)
    quotes = f2.unable_to_compute_iv_filter(quotes)
    count["no_iv"] = len(quotes)
    return quotes


def run_level_3(quotes, counts):
    """Stage 3. Saves the result of each filter and records its counts."""
    quotes = f3.iv_outlier_filter(quotes)
    after_iv = count_by_partition(quotes)
    quotes.write_parquet(DATA_DIR / L3_IV_ONLY_FILENAME)

    quotes = f3.put_call_parity_filter(quotes).sort(QUOTE_TERMS)
    after_parity = count_by_partition(quotes)
    quotes.write_parquet(DATA_DIR / L3_FILENAME)
    shutil.copyfile(DATA_DIR / L3_FILENAME, DATA_DIR / FINAL_FILENAME)

    for count in counts:
        key = (count["chunk_start"], count["year"])
        count["iv_outlier"] = after_iv.get(key, 0)
        count["parity_outlier"] = after_parity.get(key, 0)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Stage 1: Level 1 filters and dividend yields ===")
    dividend_yields, counts = run_level_1()

    print("\n=== Stage 2: Level 2 filters ===")
    level_1 = pl.scan_parquet(DATA_DIR / L1_FILENAME)
    parts = []
    for count in counts:
        in_partition = (pl.col("chunk_start") == count["chunk_start"]) & (
            pl.col("date").dt.year() == count["year"]
        )
        quotes = level_1.filter(in_partition).collect()
        quotes = implied_rates.add_dividend_yield(quotes, dividend_yields)
        quotes = f3.add_iv_distance(run_level_2(quotes, count))
        parts.append(quotes)
        print(f"   {count['year']}: Level 2 {len(quotes):>9,}")

    quotes = pl.concat(parts)
    del parts
    quotes.write_parquet(DATA_DIR / L2_FILENAME)

    print("\n=== Stage 3: Level 3 filters ===")
    run_level_3(quotes, counts)

    diagnostics = pl.DataFrame(counts)
    diagnostics.write_csv(OUTPUT_DIR / DIAGNOSTICS_FILENAME)
    print(diagnostics.select(pl.exclude("chunk_start", "year").sum()).unpivot())
    print(f">> Saved the filtered quotes to {FINAL_FILENAME}")


if __name__ == "__main__":
    main()
