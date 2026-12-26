# Changelog

## December 2026

Data built before December 2026 should not be used. The main errors were in the portfolio step:

1. **Look-ahead in portfolio membership.** Weights came from the day before, but an option was assigned to a portfolio by its moneyness on the day of the return. An option entered the 0.90 call portfolio, for example, on days when the index had risen enough to move it there.
2. **Sale prices only from filtered quotes.** An option that failed a filter on the sale day was dropped from that day's return, although this was not known when it was bought. When it reappeared, a return over several days was recorded as one day's return.
3. **Bins instead of a kernel over all options.** Each option belonged to one portfolio, and the kernel was centered on the upper edge of its moneyness bin.
4. **Empty months recorded as a return of exactly zero.** This affected 614 months of the 54 series and 134 of the 18.
5. **The 1% cutoff emptied portfolios** in recent years.
6. **Filters.** The parity-implied rate ignored dividends, quotes without a matching put or call were dropped, and distances from the fitted volatility curve were measured as a share of the logarithm of volatility instead of volatility itself.

Cumulative effect of correcting them, January 1996 to January 2012, compared with HKM (calls / puts, without the first day of each month). This comparison was made once with the old code; the first row leaves out the empty months.

| | Average correlation | Mean absolute error (% a month) |
|---|---|---|
| Earlier version | 0.73 / 0.76 | 2.19 / 2.62 |
| Membership fixed the day before | 0.85 / 0.82 | 1.37 / 1.81 |
| Sale prices from unfiltered quotes | 0.93 / 0.96 | 1.02 / 1.12 |
| Kernel over all options | 0.990 / 0.998 | 0.34 / 0.26 |
| Filters, dividends and interest rates as described above | 0.996 / 0.998 | 0.17 / 0.17 |
| No rebalancing without filtered quotes near the money | 0.997 / 0.999 | 0.17 / 0.15 |

The errors were largest away from the money. Average returns for 1996-2024 changed as follows, in percent a month:

| Moneyness | Calls, before | Calls, now | Puts, before | Puts, now |
|---|---:|---:|---:|---:|
| 0.90 | 4.31 | 0.75 | 9.26 | 1.72 |
| 0.925 | 1.17 | 0.73 | 2.92 | 1.56 |
| 0.95 | 0.73 | 0.70 | 1.98 | 1.42 |
| 0.975 | 0.56 | 0.69 | 1.47 | 1.27 |
| 1.00 | 0.28 | 0.66 | 1.01 | 1.13 |
| 1.025 | 0.11 | 0.62 | 1.01 | 1.03 |
| 1.05 | -0.99 | 0.56 | 0.56 | 0.99 |
| 1.075 | -2.23 | 0.46 | -0.57 | 0.96 |
| 1.10 | -4.43 | 0.42 | -3.30 | 0.95 |
