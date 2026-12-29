Monthly returns of 54 portfolios of S&P 500 index (SPX) options, January 1996 to December 2024: calls and puts, nine levels of moneyness, three maturities. They follow Constantinides, Jackwerth, and Savov (2013) and are computed from option quotes in WRDS.

## Columns

| Column | Description |
|---|---|
| `unique_id` | Portfolio, as `cjs_{type}_{moneyness}_{maturity}`. `cjs_C_1000_30` holds calls, moneyness 1.00, 30 days |
| `ds` | Last day of the month |
| `y` | Return over the month, as a decimal |

## Before you use it

- **Returns are raw,** not in excess of the risk-free rate.
- **Put portfolios are short puts.** Every portfolio targets an index beta of one, with the rest in cash.
- **Averages are about 0.3 percentage points a month higher than the published ones** in 1996-2012. We include every trading day, and the published returns appear to leave out the first day of each month.

## How it is built

**Data.** Daily SPX option quotes and index closes from OptionMetrics. The price of an option is the midpoint of its bid and ask. Moneyness is the strike over the index.

**Filters.** We leave out:

- duplicate quotes and quotes with a bid of zero
- options with less than 7 or more than 180 days to expiration
- moneyness outside 0.8 to 1.2, and implied volatility outside 5% to 100%
- quotes that imply a negative interest rate or a negative time value
- outliers in implied volatility and in the interest rate implied by put-call parity

**Weights.** Each day, a portfolio holds the options that are close to its target moneyness $m^*$ and target maturity $D^*$. The closer the option, the larger its weight:

$$
w_i \propto \exp\left[ -\frac{1}{2} \left( \frac{m_i - m^*}{0.0125} \right)^2 - \frac{1}{2} \left( \frac{D_i - D^*}{10} \right)^2 \right]
$$

**Leverage.** Options move much more than the index. To bring every portfolio to a beta of about one, each weight is divided by the elasticity $e_i$ of the option (the percentage change of its price for a 1% change of the index, from the Black-Scholes-Merton model). The rest is held in cash at the interest rate $r_i$ implied by put-call parity.

**Return.** Positions are held for one trading day. With $R_i$ the return of option $i$ and $\delta$ the length of the holding period in years, the return of the portfolio is

$$
R = \sum_i \left[ \frac{w_i}{e_i} R_i + \left( w_i - \frac{w_i}{e_i} \right) r_i\, \delta \right]
$$

Daily returns are compounded into months.

## How close it is to the paper

Without the first day of each month, the average correlation with the authors' 54 series is 0.997. The [replication notes](../replication_notes.md) have the method in detail and every departure from the paper.

## Reference

Constantinides, G. M., J. C. Jackwerth, and A. Savov (2013). "The Puzzle of Index Option Returns." *Review of Asset Pricing Studies* 3(2), 229-257.
