"""
Build the 54 leverage-adjusted option portfolios of CJS (2013) and the 18 of
HKM (2017) from the filtered quotes.

The portfolios follow CJS (2013), section 1.3 (pp. 235-237). On every trading
day, in this order:

1. Sell. Yesterday's positions are valued at today's prices. A sale price does
   not have to pass the filters.
2. Buy. New positions are formed from today's filtered quotes and are held to
   the next trading day. On a day without filtered quotes near the money,
   yesterday's positions are held instead.

Weights, elasticities and interest rates are therefore always fixed one day
before the return they are applied to.

Within a day, an option with portfolio weight w and elasticity e gets w / e in
the option and w - w / e in cash, which targets an index beta of one. The
elasticity of a put is below -1, so its option position is negative: the put
portfolios are short puts.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, "./src")

import numpy as np
import pandas as pd
import polars as pl

import chartbook
from bsm_pricer import bsm_elasticity, bsm_price
from date_config import CJS_FILENAME, DATE_RANGE, FINAL_FILENAME, HKM_FILENAME
from implied_rates import RATE_MONEYNESS
from option_quotes import DAYS_PER_YEAR, UNFILTERED_FILENAME

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"

DAILY_FILENAME = f"cjs_daily_returns_{DATE_RANGE}.parquet"

MONEYNESS_TARGETS = [0.900, 0.925, 0.950, 0.975, 1.000, 1.025, 1.050, 1.075, 1.100]
MATURITY_TARGETS = [30, 60, 90]
TARGETS = [(m, t) for m in MONEYNESS_TARGETS for t in MATURITY_TARGETS]
TARGET_MONEYNESS = np.array([m for m, _ in TARGETS])
TARGET_MATURITY = np.array([t for _, t in TARGETS], dtype=float)

MONEYNESS_BANDWIDTH = 0.0125
MATURITY_BANDWIDTH = 10.0
WEIGHT_CUTOFF = 0.01

# New positions are formed only if a filtered quote lies in this range, the one
# the paper uses to set interest rates (p. 253).
REBALANCING_MONEYNESS = RATE_MONEYNESS

# Quotes needed to fit the five-parameter implied volatility surface.
MIN_SURFACE_QUOTES = 8

# A contract is identified by one integer: the expiration as days since 1970,
# followed by the strike in thousandths of an index point.
STRIKE_DIGITS = 10**8


# === Portfolio weights ===


def kernel_weights(moneyness, days_to_maturity):
    """Weight of every option in each of the 27 portfolios of one option type.

    A bivariate Gaussian kernel centered on each portfolio's target, with
    bandwidths of 0.0125 in moneyness and 10 days in maturity (p. 236). Every
    option enters every portfolio, so neighboring portfolios overlap.

    Returns an array of 27 portfolios by n options whose rows sum to one.
    """
    x = (moneyness - TARGET_MONEYNESS[:, None]) / MONEYNESS_BANDWIDTH
    y = (days_to_maturity - TARGET_MATURITY[:, None]) / MATURITY_BANDWIDTH
    exponent = -0.5 * (x**2 + y**2)
    # Scaling by the largest weight avoids underflow when all options are far away.
    weights = np.exp(exponent - exponent.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def trim_relative_to_largest(weights):
    """Drop options weighing less than 1% of the portfolio's largest weight.

    This departs from the paper, which drops options with a portfolio weight
    below 1% (p. 236). With today's dense strikes and daily expirations every
    option can fall below 1%, and the paper's rule would then empty the
    portfolio. Within the paper's sample the two rules give nearly the same
    returns; see docs_src/replication_notes.md.
    """
    kept = np.where(weights >= WEIGHT_CUTOFF * weights.max(axis=1, keepdims=True), weights, 0.0)
    return kept / kept.sum(axis=1, keepdims=True)


# === Market data, one day at a time ===


@dataclass
class OptionPrices:
    """Unfiltered midpoints of one option type on one day, sorted by contract."""

    contract_id: np.ndarray
    price: np.ndarray

    def lookup(self, contract_id):
        """Price of each contract, NaN where it has no quote."""
        if len(self.contract_id) == 0:
            return np.full(len(contract_id), np.nan)
        position = np.searchsorted(self.contract_id, contract_id)
        position = np.minimum(position, len(self.contract_id) - 1)
        found = self.contract_id[position] == contract_id
        return np.where(found, self.price[position], np.nan)


@dataclass
class MarketDay:
    """What one option type's portfolios need to know about one trading day.

    `filtered` holds the quotes that may be bought, as numpy arrays by column
    name, or None when no quote passed the filters. `next_date` is the following
    trading day, or None on the last day of the sample.
    """

    date: np.datetime64
    next_date: np.datetime64 | None
    is_month_end: bool
    index_close: float
    prices: OptionPrices
    filtered: dict | None


def contract_id_expression():
    """Polars expression for the integer that identifies a contract."""
    expiration = pl.col("exdate").cast(pl.Int32).cast(pl.Int64)
    strike = (pl.col("strike_price") * 1000).round().cast(pl.Int64)
    return expiration * STRIKE_DIGITS + strike


def split_contract_id(contract_id):
    """Expiration dates and strikes of the given contracts."""
    expiration = (contract_id // STRIKE_DIGITS).astype("datetime64[D]")
    return expiration, (contract_id % STRIKE_DIGITS) / 1000


def by_day_and_type(quotes):
    """Split quotes into {(date, cp_flag): frame}."""
    return quotes.partition_by("date", "cp_flag", as_dict=True, include_key=False)


def to_arrays(quotes):
    """A quotes frame as a dictionary of numpy arrays, or None if there is none."""
    if quotes is None or len(quotes) == 0:
        return None
    return {name: quotes[name].to_numpy() for name in quotes.columns}


def market_days(filtered, unfiltered, cash_rate_column):
    """Yield (call_day, put_day) for every trading day in date order.

    Both arguments are LazyFrames and are read one calendar year at a time.
    """
    calendar = unfiltered.select("date", "close").unique("date").sort("date").collect()
    dates = calendar["date"].to_list()
    closes = calendar["close"].to_list()

    loaded_year = None
    for i, day in enumerate(dates):
        if day.year != loaded_year:
            in_year = pl.col("date").dt.year() == day.year
            prices = by_day_and_type(
                unfiltered.filter(in_year)
                .select("date", "cp_flag", "mid_price", contract_id=contract_id_expression())
                .collect()
                .sort("contract_id")
            )
            buyable = by_day_and_type(
                filtered.filter(in_year)
                .select(
                    "date",
                    "cp_flag",
                    "close",
                    "strike_price",
                    "mid_price",
                    "moneyness",
                    "iv",
                    "parity_rate",
                    "dividend_yield",
                    pl.col("days_to_maturity").cast(pl.Float64),
                    cash_rate=pl.col(cash_rate_column),
                    contract_id=contract_id_expression(),
                )
                .collect()
            )
            loaded_year = day.year

        next_day = dates[i + 1] if i + 1 < len(dates) else None
        yield tuple(
            MarketDay(
                date=np.datetime64(day),
                next_date=None if next_day is None else np.datetime64(next_day),
                is_month_end=next_day is None or next_day.month != day.month,
                index_close=closes[i],
                prices=option_prices(prices.get((day, cp_flag))),
                filtered=to_arrays(buyable.get((day, cp_flag))),
            )
            for cp_flag in ("C", "P")
        )


def option_prices(quotes):
    """Build `OptionPrices` from one day's unfiltered quotes."""
    if quotes is None:
        return OptionPrices(np.array([], dtype=np.int64), np.array([]))
    return OptionPrices(quotes["contract_id"].to_numpy(), quotes["mid_price"].to_numpy())


# === Holding and valuing positions ===


@dataclass
class Positions:
    """Contracts held overnight by the 27 portfolios of one option type.

    `option_value` and `cash_value` have one row per portfolio and one column
    per contract. They are shares of the portfolio's value, so each row of
    their sum adds up to one.
    """

    contract_id: np.ndarray
    entry_date: np.ndarray
    entry_price: np.ndarray
    cash_rate: np.ndarray
    option_value: np.ndarray
    cash_value: np.ndarray
    is_missing: np.ndarray

    def select(self, contracts):
        """The positions in a subset of contracts."""
        return Positions(
            self.contract_id[contracts],
            self.entry_date[contracts],
            self.entry_price[contracts],
            self.cash_rate[contracts],
            self.option_value[:, contracts],
            self.cash_value[:, contracts],
            self.is_missing[contracts],
        )

    def weights(self):
        """Share of each portfolio's value tied to each contract, cash included."""
        return self.option_value + self.cash_value


def combine(first, second):
    """Positions in both sets of contracts."""
    fields = [
        np.concatenate([getattr(first, name), getattr(second, name)], axis=-1)
        for name in Positions.__dataclass_fields__
    ]
    return Positions(*fields)


def has_quote_in_range(quotes, moneyness_range):
    """Whether a day's filtered quotes include one with moneyness in the range."""
    if quotes is None:
        return False
    low, high = moneyness_range
    return bool(((quotes["moneyness"] >= low) & (quotes["moneyness"] <= high)).any())


def form_positions(day, trim_weights=trim_relative_to_largest):
    """Buy the 27 portfolios from the day's filtered quotes (p. 236)."""
    quotes = day.filtered
    weights = trim_weights(kernel_weights(quotes["moneyness"], quotes["days_to_maturity"]))
    elasticity = bsm_elasticity(
        price=quotes["mid_price"],
        spot=quotes["close"],
        strike=quotes["strike_price"],
        years=quotes["days_to_maturity"] / DAYS_PER_YEAR,
        rate=quotes["parity_rate"],
        dividend_yield=quotes["dividend_yield"],
        volatility=quotes["iv"],
        is_call=quotes["is_call"],
    )
    option_value = weights / elasticity
    positions = Positions(
        contract_id=quotes["contract_id"],
        entry_date=np.full(len(elasticity), day.date),
        entry_price=quotes["mid_price"],
        cash_rate=quotes["cash_rate"],
        option_value=option_value,
        cash_value=weights - option_value,
        is_missing=np.zeros(len(elasticity), dtype=bool),
    )
    return positions.select(weights.any(axis=0))


def expiration_payoff(contract_id, index_close, is_call):
    """Payoff of each contract at the given index level."""
    _, strike = split_contract_id(contract_id)
    intrinsic = index_close - strike if is_call else strike - index_close
    return np.maximum(intrinsic, 0.0)


def surface_prices(contract_id, day, is_call):
    """Price unquoted contracts from a surface fitted to the day's filtered quotes.

    Log implied volatility is linear in maturity, quadratic in moneyness and
    linear in their product (p. 236). NaN if there are too few quotes to fit.
    """
    quotes = day.filtered
    if quotes is None or len(quotes["iv"]) < MIN_SURFACE_QUOTES:
        return np.full(len(contract_id), np.nan)

    def design(moneyness, years):
        x = moneyness - 1
        return np.column_stack([np.ones_like(x), years, x, x**2, x * years])

    quoted_years = quotes["days_to_maturity"] / DAYS_PER_YEAR
    coefficients = np.linalg.lstsq(
        design(quotes["moneyness"], quoted_years), np.log(quotes["iv"]), rcond=None
    )[0]

    expiration, strike = split_contract_id(contract_id)
    years = (expiration - day.date).astype(float) / DAYS_PER_YEAR
    by_maturity = np.argsort(quoted_years)
    return bsm_price(
        spot=day.index_close,
        strike=strike,
        years=years,
        rate=np.interp(years, quoted_years[by_maturity], quotes["parity_rate"][by_maturity]),
        dividend_yield=quotes["dividend_yield"][0],
        volatility=np.exp(design(strike / day.index_close, years) @ coefficients),
        is_call=is_call,
    )


def sale_prices(contract_id, day, is_call):
    """Price at which each held contract is sold today (pp. 236-237).

    1. Today's midpoint, whether or not the quote passes the filters. (Filtered
       quotes are a subset of the unfiltered ones, with the same midpoint.)
    2. The expiration payoff, if the contract expires before trading resumes.
    3. On the last trading day of a month, a price from a fitted volatility
       surface.

    NaN means that no sale is possible and the contract stays in the portfolio.
    Also returns which contracts were settled at expiration.
    """
    price = day.prices.lookup(contract_id)

    expiration, _ = split_contract_id(contract_id)
    last_chance = day.date if day.next_date is None else day.next_date - 1
    expired = np.isnan(price) & (expiration <= last_chance)
    price = np.where(expired, expiration_payoff(contract_id, day.index_close, is_call), price)

    unpriced = np.isnan(price)
    if day.is_month_end and unpriced.any():
        price[unpriced] = surface_prices(contract_id[unpriced], day, is_call)
    return price, expired


class OptionTypePortfolios:
    """The 27 call portfolios or the 27 put portfolios, carried through time."""

    def __init__(
        self,
        is_call,
        trim_weights=trim_relative_to_largest,
        rebalancing_moneyness=REBALANCING_MONEYNESS,
    ):
        self.is_call = is_call
        self.trim_weights = trim_weights
        self.rebalancing_moneyness = rebalancing_moneyness
        self.positions = None

    def sell(self, day):
        """Value the positions at today's prices and return the 27 daily returns.

        A contract without a sale price stays on the books at its purchase
        value, and its cash earns nothing until the option is sold. When a price
        appears, the whole return since purchase is booked at once (p. 236-237).
        """
        if self.positions is None:
            return np.full(len(TARGETS), np.nan)

        held = self.positions
        price, expired = sale_prices(held.contract_id, day, self.is_call)
        sold = ~np.isnan(price)
        years = (day.date - held.entry_date).astype(float) / DAYS_PER_YEAR
        price_ratio = np.where(sold, price / held.entry_price, 1.0)
        cash_growth = np.where(sold, 1 + held.cash_rate * years, 1.0)

        option_value = held.option_value * price_ratio
        cash_value = held.cash_value * cash_growth
        growth = (option_value + cash_value).sum(axis=1)
        has_positions = held.weights().any(axis=1)

        self.positions = self._revalue(held, option_value, cash_value, growth, price, expired, day)
        return np.where(has_positions, growth - 1, np.nan)

    @staticmethod
    def _revalue(held, option_value, cash_value, growth, price, expired, day):
        """Restate the positions as shares of today's portfolio value.

        Dividing by the portfolio's growth keeps the amount invested in a missing
        option fixed, as in the paper's footnote 1 (p. 237). The restated
        positions matter only for missing contracts and on days without
        rebalancing, because `buy` replaces everything else.
        """
        sold = ~np.isnan(price)
        # The proceeds of an expired or worthless option remain as cash.
        to_cash = expired | (sold & (price == 0))
        scale = np.where(growth > 0, growth, 1.0)[:, None]
        return Positions(
            contract_id=held.contract_id,
            entry_date=np.where(sold, day.date, held.entry_date),
            entry_price=np.where(to_cash, 1.0, np.where(sold, price, held.entry_price)),
            cash_rate=held.cash_rate,
            option_value=np.where(to_cash, 0.0, option_value) / scale,
            cash_value=np.where(to_cash, option_value + cash_value, cash_value) / scale,
            is_missing=~sold,
        )

    def buy(self, day):
        """Replace the positions with new ones formed from today's filtered quotes.

        Contracts that could not be sold are kept, and the new positions share
        the rest of the portfolio's value.

        The portfolios are not rebalanced on a day when no quote passes the
        filters (p. 254). This pipeline extends that rule to days when no
        filtered quote of the type is near the money. The kernel would otherwise
        put all 27 portfolios into whatever few options are left, however far
        from the targets; see docs_src/replication_notes.md.
        """
        if not has_quote_in_range(day.filtered, self.rebalancing_moneyness):
            return
        day.filtered["is_call"] = np.full(len(day.filtered["iv"]), self.is_call)
        new = form_positions(day, self.trim_weights)
        if self.positions is not None and self.positions.is_missing.any():
            missing = self.positions.select(self.positions.is_missing)
            available = 1 - missing.weights().sum(axis=1, keepdims=True)
            new.option_value = new.option_value * available
            new.cash_value = new.cash_value * available
            new = combine(missing, new)
        self.positions = new


# === Returns ===


def portfolio_name(cp_flag, moneyness, maturity=None):
    """Portfolio identifier, such as C_1000_30, or C_1000 without a maturity."""
    name = f"{cp_flag}_{round(moneyness * 1000)}"
    return name if maturity is None else f"{name}_{maturity}"


def compute_daily_returns(
    filtered,
    unfiltered,
    cash_rate_column="parity_rate",
    trim_weights=trim_relative_to_largest,
    rebalancing_moneyness=REBALANCING_MONEYNESS,
):
    """Daily returns of the 54 portfolios, one column each, from two LazyFrames.

    The cash part of each position earns the parity-implied rate at the
    option's maturity, which the paper calls its interest rate for everything
    after the filters (p. 253). `sensitivity_checks.py` uses the optional
    arguments to measure how much this and two other choices matter.
    """
    calls = OptionTypePortfolios(True, trim_weights, rebalancing_moneyness)
    puts = OptionTypePortfolios(False, trim_weights, rebalancing_moneyness)
    dates, rows = [], []
    for call_day, put_day in market_days(filtered, unfiltered, cash_rate_column):
        rows.append(np.concatenate([calls.sell(call_day), puts.sell(put_day)]))
        dates.append(call_day.date)
        calls.buy(call_day)
        puts.buy(put_day)

    names = [portfolio_name(cp_flag, m, t) for cp_flag in ("C", "P") for m, t in TARGETS]
    index = pd.DatetimeIndex(np.array(dates, dtype="datetime64[ns]"), name="date")
    # The first day has no return: nothing was held the night before.
    return pd.DataFrame(rows, index=index, columns=names).iloc[1:]


def compound_to_months(daily_returns):
    """Compound daily returns into calendar months, dated at the month's last day.

    A month runs from the last close of the previous month to its own last
    close. If a portfolio lacks a return on any trading day, its return for the
    month is missing. It is never set to zero.
    """
    growth = (1 + daily_returns).resample("ME").agg(lambda x: x.prod(skipna=False, min_count=1))
    return growth - 1


def average_over_maturities(monthly_returns):
    """HKM (2017, p. 9): average the three maturities at each moneyness and type.

    The average is missing if any maturity is missing. An average over the
    others would change the portfolio's maturity from month to month.
    """
    return pd.DataFrame(
        {
            portfolio_name(cp_flag, m): monthly_returns[
                [portfolio_name(cp_flag, m, t) for t in MATURITY_TARGETS]
            ].mean(axis=1, skipna=False)
            for cp_flag in ("C", "P")
            for m in MONEYNESS_TARGETS
        }
    )


def to_long(monthly_returns, prefix):
    """Reshape to one row per portfolio and month, indexed by (ftfsa_id, date)."""
    wide = monthly_returns.add_prefix(prefix).sort_index(axis=1)
    long = wide.reset_index().melt(id_vars="date", var_name="ftfsa_id", value_name="return")
    return long[["ftfsa_id", "date", "return"]].set_index(["ftfsa_id", "date"])


def main():
    print(">> Building the 54 CJS portfolios day by day...")
    daily = compute_daily_returns(
        filtered=pl.scan_parquet(DATA_DIR / FINAL_FILENAME),
        unfiltered=pl.scan_parquet(DATA_DIR / UNFILTERED_FILENAME),
    )
    daily.to_parquet(DATA_DIR / DAILY_FILENAME)

    cjs = compound_to_months(daily)
    to_long(cjs, "cjs_").to_parquet(DATA_DIR / CJS_FILENAME)
    print(f">> Saved {cjs.shape[1]} CJS portfolios, {len(cjs)} months, to {CJS_FILENAME}")

    hkm = average_over_maturities(cjs)
    to_long(hkm, "hkm_").to_parquet(DATA_DIR / HKM_FILENAME)
    print(f">> Saved {hkm.shape[1]} HKM portfolios, {len(hkm)} months, to {HKM_FILENAME}")


if __name__ == "__main__":
    main()
