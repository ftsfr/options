Monthly returns of 18 portfolios of S&P 500 index (SPX) options, January 1996 to December 2024: calls and puts at nine levels of moneyness. They follow He, Kelly, and Manela (2017) and are computed from option quotes in WRDS.

## Columns

| Column | Description |
|---|---|
| `unique_id` | Portfolio, as `hkm_{type}_{moneyness}`. `hkm_C_1000` holds calls, moneyness 1.00 |
| `ds` | Last day of the month |
| `y` | Return over the month, as a decimal |

## Before you use it

- **Returns are raw,** not in excess of the risk-free rate.
- **Put portfolios are short puts.** Every portfolio targets an index beta of one, with the rest in cash.
- **Averages are about 0.3 percentage points a month higher than the published ones** in 1996-2012. We include every trading day, and the published returns appear to leave out the first day of each month.

## How it is built

Each portfolio is the average of three portfolios in `ftsfr_cjs_option_returns`, with the same option type and moneyness $m$ and maturities of 30, 60 and 90 days:

$$
y_m = \frac{1}{3} \left( y_{m,30} + y_{m,60} + y_{m,90} \right)
$$

Those portfolios hold SPX options close to the target moneyness and maturity. Each position is scaled down by the elasticity of the option, so that the portfolio moves about one for one with the index. The documentation of `ftsfr_cjs_option_returns` has the filters and the equations.

## How close it is to the paper

Without the first day of each month, the average correlation with the authors' 18 series is 0.998. The [replication notes](../replication_notes.md) have the full comparison, with Tables 4 and 5 of the paper.

## References

- He, Z., B. Kelly, and A. Manela (2017). "Intermediary Asset Pricing: New Evidence from Many Asset Classes." *Journal of Financial Economics* 126(1), 1-35.
- Constantinides, G. M., J. C. Jackwerth, and A. Savov (2013). "The Puzzle of Index Option Returns." *Review of Asset Pricing Studies* 3(2), 229-257.
