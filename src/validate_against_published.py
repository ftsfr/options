"""
Compare the portfolios with the published ones.

Three public sources are used:

- The 54 monthly series that Alexi Savov posts for CJS (2013), as the text file
  `DataThePuzzleOfOptionReturns.txt`, April 1986 to January 2012. Put it in
  `_data` to run this comparison. Without it, the comparison is skipped.
- HKM (2017): their file of factors and test assets, which `pull_he_kelly_manela.py`
  downloads.
  Columns Options_01 to Options_09 are the calls and Options_10 to Options_18 the
  puts, each from moneyness 0.90 to 1.10. This order follows from the means and
  volatilities in CJS (2013), Table 3. The options column of their Tables 4 and 5
  is computed from their series and from ours.
- CJS (2013), Table B.1: the number of quotes left after each filter.

The published monthly returns appear to leave out each month's first daily return
(see docs_src/replication_notes.md). The comparison therefore leaves it out of
our series too. The dataset this pipeline produces keeps it.
"""

import sys
from pathlib import Path

sys.path.insert(0, "./src")

import numpy as np
import pandas as pd

import chartbook
from calc_filters import DIAGNOSTICS_FILENAME
from calc_portfolios import (
    DAILY_FILENAME,
    MONEYNESS_TARGETS,
    average_over_maturities,
    compound_to_months,
    portfolio_name,
)
from date_config import PULL_CHUNKS
from pull_he_kelly_manela import MONTHLY, QUARTERLY

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
OUTPUT_DIR = BASE_DIR / "_output"

HKM_PATH = DATA_DIR / MONTHLY
HKM_QUARTERLY_PATH = DATA_DIR / QUARTERLY

# Gross monthly returns, tab-separated. The first line describes the file, and the
# next three give the type, days to expiration and moneyness of every column.
CJS_PATH = DATA_DIR / "DataThePuzzleOfOptionReturns.txt"

# The OptionMetrics part of the paper's sample.
START, END = "1996-01", "2012-01"

# CJS (2013), Table B.1, OptionMetrics: quotes left after each filter. The rows
# for the maturity, volatility, moneyness and rate filters are computed from the
# number of quotes that the table says each one deletes.
TABLE_B1 = {
    "raw": 3_410_396,
    "identical": 3_410_395,
    "same_terms": 3_410_384,
    "zero_bid": 3_138_336,
    "days_to_maturity": 1_840_702,
    "iv_range": 1_828_026,
    "moneyness": 1_274_079,
    "negative_rate": 1_096_833,
    "no_iv": 1_076_774,
    "iv_outlier": 1_008_924,
    "parity_outlier": 962_784,
}


# HKM (2017), the options column of Tables 4 and 5: 103 quarters, 1986Q2 to 2011Q4.
# Returns and prices of risk are in percent a quarter.
HKM_TABLES = {
    "mean excess return": 1.11,
    "dispersion of mean excess returns": 1.47,
    "mean beta on capital": -0.01,
    "dispersion of betas on capital": 0.05,
    "mean beta on the market": 0.83,
    "dispersion of betas on the market": 0.11,
    "mean R2": 0.79,
    "price of capital risk": 22.41,
    "price of market risk": 2.82,
    "intercept": -1.11,
    "cross-sectional R2": 0.99,
    "mean absolute pricing error": 0.14,
}
HKM_QUARTERS = slice("1986Q2", "2011Q4")
OUR_QUARTERS = slice("1996Q1", "2011Q4")


def load_hkm(path=HKM_PATH):
    """HKM's 18 option portfolios as monthly decimal returns."""
    published = pd.read_csv(path)
    month = pd.to_datetime(published["yyyymm"].astype(int).astype(str), format="%Y%m")
    returns = published[[f"Options_{i:02d}" for i in range(1, 19)]]
    returns.columns = [portfolio_name(cp_flag, m) for cp_flag in "CP" for m in MONEYNESS_TARGETS]
    return returns.set_index(pd.PeriodIndex(month, freq="M")).dropna(how="all")


def load_cjs(path=CJS_PATH):
    """The authors' 54 option portfolios as monthly decimal returns."""
    published = pd.read_csv(path, sep="\t", skiprows=1, header=[0, 1, 2], index_col=0)
    published = published.dropna(how="all", axis=1).dropna(how="all")
    published.columns = [
        portfolio_name(kind[0].upper(), float(moneyness) / 100, int(maturity))
        for kind, maturity, moneyness in published.columns
    ]
    month = pd.to_datetime(published.index.astype(int).astype(str), format="%Y%m")
    return published.set_index(pd.PeriodIndex(month, freq="M")) - 1


def load_hkm_factors(monthly_path=HKM_PATH, quarterly_path=HKM_QUARTERLY_PATH):
    """The riskless rate by month, and the two factors of HKM by quarter."""
    monthly = pd.read_csv(monthly_path)
    month = pd.to_datetime(monthly["yyyymm"].astype(int).astype(str), format="%Y%m")
    riskless = monthly["rf"].set_axis(pd.PeriodIndex(month, freq="M"))
    factors = pd.read_csv(quarterly_path)
    quarter = factors["yyyyq"].astype(int).astype(str)
    factors.index = pd.PeriodIndex(quarter.str[:4] + "Q" + quarter.str[4:], freq="Q")
    return riskless, factors[["intermediary_capital_risk_factor", "mkt_rf"]]


def _regress(y, x):
    """Coefficients with the intercept first, R2, and residuals."""
    x = np.column_stack([np.ones(len(x)), x])
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ coefficients
    return coefficients, 1 - residuals.var() / np.var(y), residuals


def hkm_tables(returns, riskless, factors, quarters):
    """The options column of HKM's Tables 4 and 5, for 18 monthly raw returns.

    Betas come from a time-series regression of quarterly excess returns on shocks to
    intermediary capital and the market, and prices of risk from a cross-sectional
    regression of mean excess returns on the betas.
    """
    by_quarter = returns.index.asfreq("Q")
    rate = (1 + riskless.reindex(returns.index)).groupby(by_quarter).prod()
    excess = (1 + returns).groupby(by_quarter).prod().sub(rate, axis=0).loc[quarters]
    x = factors.loc[excess.index].to_numpy()
    fits = [_regress(excess[name].to_numpy(), x) for name in excess]
    betas = np.array([coefficients[1:] for coefficients, _, _ in fits])
    means = excess.mean().to_numpy() * 100
    prices, r2, errors = _regress(means, betas)
    values = [
        means.mean(),
        means.std(ddof=1),
        betas[:, 0].mean(),
        betas[:, 0].std(ddof=1),
        betas[:, 1].mean(),
        betas[:, 1].std(ddof=1),
        np.mean([fit[1] for fit in fits]),
        prices[1],
        prices[2],
        prices[0],
        r2,
        np.abs(errors).mean(),
    ]
    return pd.Series(values, index=list(HKM_TABLES))


def compare_hkm_tables(daily_returns):
    """Tables 4 and 5 of HKM, from their posted series and from ours."""
    riskless, factors = load_hkm_factors()
    posted = load_hkm()
    all_days = average_over_maturities(monthly_by_period(daily_returns))
    first_day_out = average_over_maturities(
        monthly_by_period(drop_first_day_of_month(daily_returns))
    )
    return pd.DataFrame(
        {
            "paper": pd.Series(HKM_TABLES),
            "posted": hkm_tables(posted, riskless, factors, HKM_QUARTERS),
            "posted, from 1996": hkm_tables(posted, riskless, factors, OUR_QUARTERS),
            "ours, first day out": hkm_tables(first_day_out, riskless, factors, OUR_QUARTERS),
            "ours, all days": hkm_tables(all_days, riskless, factors, OUR_QUARTERS),
        }
    ).rename_axis("statistic")


def drop_first_day_of_month(daily_returns):
    """Leave out each month's first daily return, as the published series appear to do."""
    month = daily_returns.index.to_period("M")
    return daily_returns[month.duplicated()]


def monthly_by_period(daily_returns):
    """Monthly returns indexed by month, to align with the published files."""
    monthly = compound_to_months(daily_returns)
    return monthly.set_index(monthly.index.to_period("M"))


def compare(ours, published):
    """Correlation, mean, volatility and mean absolute error, in percent a month."""
    ours, published = ours.loc[START:END], published.loc[START:END, ours.columns]
    return pd.DataFrame(
        {
            "correlation": ours.corrwith(published),
            "mean": ours.mean() * 100,
            "published_mean": published.mean() * 100,
            "volatility": ours.std() * 100,
            "published_volatility": published.std() * 100,
            "mean_absolute_error": (ours - published).abs().mean() * 100,
            "october_2008": ours.loc["2008-10"] * 100,
            "published_october_2008": published.loc["2008-10"] * 100,
        }
    ).rename_axis("portfolio")


def correlation_without_each_day(daily_returns, published, combine=lambda x: x, days=4):
    """Average correlation with the published series after dropping one day a month.

    If the published returns simply contained noise, no particular day would
    matter. Negative positions count from the end of the month. `combine` turns our
    54 monthly series into the published ones (HKM average over maturities).
    """
    month = pd.Series(daily_returns.index.to_period("M"), index=daily_returns.index)
    from_start = month.groupby(month).cumcount()
    from_end = -1 - month.groupby(month).cumcount(ascending=False)

    def average_correlation(returns):
        monthly = combine(monthly_by_period(returns)).loc[START:END]
        return monthly.corrwith(published.loc[START:END]).mean()

    result = {"none": average_correlation(daily_returns)}
    for day in range(days):
        result[f"day {day + 1}"] = average_correlation(daily_returns[from_start != day])
    for day in range(1, days + 1):
        result[f"day -{day}"] = average_correlation(daily_returns[from_end != -day])
    return pd.Series(result, name="average_correlation").rename_axis("day_left_out")


def first_day_loading(daily_returns, published, combine=lambda x: x):
    """Regress our full monthly return less the published one on the month's first day.

    A loading of one is what a published return without that day would give. Returns
    the loading and its standard error for every portfolio.
    """
    gap = combine(monthly_by_period(daily_returns)) - published
    first_day = daily_returns[~daily_returns.index.to_period("M").duplicated()]
    first_day = combine(first_day.set_index(first_day.index.to_period("M")))
    results = {}
    for name in published.columns:
        data = pd.DataFrame({"gap": gap[name], "first": first_day[name]}).loc[START:END].dropna()
        x = data["first"] - data["first"].mean()
        y = data["gap"] - data["gap"].mean()
        slope = (x * y).sum() / (x**2).sum()
        variance = ((y - slope * x) ** 2).sum() / (len(x) - 2) / (x**2).sum()
        results[name] = {"loading": slope, "standard_error": np.sqrt(variance)}
    return pd.DataFrame(results).T.rename_axis("portfolio")


def compare_filter_counts():
    """Quotes left after each filter in the paper's sample, beside Table B.1."""
    counts = pd.read_csv(OUTPUT_DIR / DIAGNOSTICS_FILENAME)
    in_sample = counts["chunk_start"] == str(PULL_CHUNKS[0][0])
    table = pd.DataFrame(
        {"ours": counts.loc[in_sample, list(TABLE_B1)].sum(), "table_b1": pd.Series(TABLE_B1)}
    )
    table["difference_pct"] = (table["ours"] / table["table_b1"] - 1) * 100
    return table.loc[list(TABLE_B1)].rename_axis("filter")


def save(table, filename):
    """Write a table to _output and print it."""
    table.to_csv(OUTPUT_DIR / filename)
    print(f"\n=== {filename} ===\n{table.round(3).to_string()}")


def compare_with(published, name, combine=lambda x: x):
    """Save the three comparisons with one set of published series."""
    daily = pd.read_parquet(DATA_DIR / DAILY_FILENAME)
    ex_first_day = combine(monthly_by_period(drop_first_day_of_month(daily)))
    save(compare(ex_first_day, published), f"validation_{name}.csv")
    save(
        correlation_without_each_day(daily, published, combine),
        f"validation_{name}_day_left_out.csv",
    )
    save(
        first_day_loading(daily, published, combine),
        f"validation_{name}_first_day_loading.csv",
    )


def main():
    save(compare_filter_counts(), "validation_filter_counts.csv")

    if CJS_PATH.exists():
        compare_with(load_cjs(), "cjs")
    else:
        print(f">> Skipped the comparison with CJS: {CJS_PATH} not found")

    compare_with(load_hkm(), "hkm", combine=average_over_maturities)
    daily = pd.read_parquet(DATA_DIR / DAILY_FILENAME)
    save(compare_hkm_tables(daily), "hkm_tables_4_and_5.csv")


if __name__ == "__main__":
    main()
