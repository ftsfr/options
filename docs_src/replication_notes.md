# Replication notes: SPX option portfolios

This page documents how the option portfolios are built, where the method departs from the papers, what we found in the papers while checking them, and how close the result is to the published series.

- **CJS (2013)**: Constantinides, G. M., J. C. Jackwerth, and A. Savov. "The Puzzle of Index Option Returns." *Review of Asset Pricing Studies* 3(2), 229-257. Page numbers below refer to this version. The [University of Konstanz](https://kops.uni-konstanz.de/entities/publication/6a1d951f-6051-40be-bba0-a93b02b0762b) hosts a free copy.
- **CJS (2009)**: the November 2009 working paper of the same title. It states some details that the published version leaves out.
- **HKM (2017)**: He, Z., B. Kelly, and A. Manela. "Intermediary Asset Pricing: New Evidence from Many Asset Classes." *Journal of Financial Economics* 126(1), 1-35.

## Summary

- The dataset has 54 monthly return series (calls and puts, nine moneyness targets, three maturities) and 18 averages over maturities, from January 1996 to December 2024. They are raw returns, not excess returns.
- After allowing for one feature of the published data, the 18 series have correlations of 0.990 or higher with HKM's for January 1996 to January 2012. HKM's price of intermediary capital risk is 23.9% a quarter with our series and 23.4% with theirs over the same quarters.
- That feature is that the published monthly returns appear to leave out the first daily return of every month. The series here keep it, which raises their averages by about 0.3 percentage points a month in 1996-2012.

## Method

### Quotes and filters (CJS Appendix B, pp. 252-255)

Prices are bid-ask midpoints. Moneyness is strike over index level. The filters run in the order of CJS Table B.1.

| Step | Rule | Code |
|---|---|---|
| Level 1 | Keep one of several identical quotes. Keep one quote per contract. Remove zero bids. | `level_1_filters.py` |
| Level 2 | Keep 7 to 180 calendar days to expiration. | `level_2_filters.py` |
| | Remove implied volatilities below 5% or above 100%, computed with the T-bill rate. | |
| | Keep moneyness of 0.8 to 1.2. | |
| | Remove both legs of put-call pairs with a negative parity-implied interest rate. | |
| | Set the interest rate of each date and maturity to the median rate over pairs with moneyness of 0.95 to 1.05, interpolating where there are none. | `implied_rates.py` |
| | Remove quotes with negative time value. | |
| Level 3 | Fit log implied volatility as a quadratic in moneyness for each date, maturity and option type. Remove quotes more than two standard deviations from the curve. | `level_3_filters.py` |
| | Remove both legs of pairs whose implied rate is more than two standard deviations from the day's median. | |

All implied volatilities are computed here from midpoints, as in the paper. The vendor's implied volatilities are not used. After Level 2, only the parity-implied rate and the volatilities based on it are used (pp. 253-254).

### Portfolios (CJS section 1.3, pp. 235-237)

At the close of each trading day, for each of the 54 portfolios:

1. **Weights.** Every filtered option of the portfolio's type gets a Gaussian kernel weight, centered on the target, with bandwidths of 0.0125 in moneyness and 10 days in maturity. Small weights are dropped and the rest are scaled to sum to one. One option can belong to several portfolios.
2. **Leverage.** An option with weight *w* and Black-Scholes-Merton elasticity *e* gets *w/e* in the option and *w - w/e* in cash, which targets an index beta of one. The elasticity of a put is below -1, so its option position is negative. **The put portfolios are short puts.**
3. **Return.** The positions are held to the next trading day and sold. The sale price is the first available of:
   - the midpoint on that day, whether or not the quote passes the filters (filters apply only when buying);
   - the payoff, if the option expires before trading resumes;
   - on the last trading day of a month, a price from a volatility surface fitted to that day's filtered quotes.

   Otherwise the option stays in the portfolio at its purchase value, and its whole return is booked when a price appears.
4. **Days without filtered quotes near the money.** If no filtered quote of an option type has moneyness between 0.95 and 1.05, the portfolios of that type are not rebalanced, and yesterday's positions are held. The paper does this on days without any filtered quote (p. 254). See [the departures](#where-this-pipeline-departs-from-the-paper).

Daily returns are compounded into calendar months, from the last close of one month to the last close of the next. January 1996 is an exception: the data begin on January 4, so its return starts at that day's close. The 18 HKM portfolios are equal-weighted averages over the three maturities (HKM, p. 9).

`calc_portfolios.py` goes through the days in order and sells before it buys, so weights, elasticities and interest rates always come from the day before the return.

## What we found in the papers

These notes are meant to help anyone replicating the papers. They are not an assessment of the papers' conclusions.

### The published monthly returns appear to leave out the first day of each month

CJS describe compounding daily portfolio returns into monthly returns (p. 236). The published series behave as if each month started at the close of its first trading day, so the return from the previous month's last close to that day appears to be missing. The paper does not mention this.

The evidence, of which `validate_against_published.py` reproduces the first two points:

- **Leaving out one day a month.** The average correlation of our 54 series with the ones CJS posted is 0.947 when all days are included and 0.996 without the first day. Leaving out any other of the first or last four days lowers it to between 0.90 and 0.92. With HKM's 18 series the result is the same (0.948 and 0.998).
- **Regression.** The gap between our full monthly return and the published one has a loading of 0.98 to 1.01 on the return of the first day for HKM's calls, and 1.02 to 1.13 for their puts. The standard errors are below 0.04. For the 54 CJS series the loadings are 0.93 to 1.03 and 1.01 to 1.16, with standard errors up to 0.07. A loading of one is what a missing day would give.
- **Independent data.** From February 1996 to January 2012, the published return of the 0.90 call has a loading of 0.93 on the index return over the rest of the month and 0.04 (standard error 0.04) on the first day. The same pattern holds for April 1986 to December 1995, where the index return is replaced by the average of five Fama-French portfolios: those of the largest firms among the 25 sorted on size and book-to-market. The loading is 0.90 on the rest of the month and 0.11 (standard error 0.13) on the first day.

HKM's 18 series are the averages of the 54 posted CJS series over maturities: they agree to rounding (0.005 points) in all 310 months. The feature therefore comes from the CJS series.

We have not seen the authors' code, so this is an inference from the returns. We also do not know whether it was intended: buying at the close of the first trading day may have been a deliberate convention.

For our series, including the first day raises average returns for 1996-2012 by about 0.3 percentage points a month, because the index rose more on first days than on other days.

### Statements that contradict each other

- **Calls (p. 239).** The text at the end of the page says that out-of-the-money calls have higher average returns than in-the-money calls. Table 3 shows lower ones (30 days: 0.49% at moneyness 0.90 and -0.02% at 1.10), and page 247 also says lower.
- **Number of filtered quotes (p. 235).** The text gives 173,125 and 824,397. Table B.1 gives 173,500 and 962,784. The table's rows add up, except for a difference of two quotes.
- **Share of quotes assigned a rate directly (p. 253).** The text says 93%. The counts in Table B.1 give 99%.
- **Squared-return loadings (p. 240).** The text says that the unadjusted put loadings reach 195. Table 5 shows 250.74.
- **Average S&P 500 return.** Table 3 gives 0.86% a month and the online appendix 0.65% for the same period. The likely reason is that one includes dividends and the other does not.
- **Forward-looking information (p. 254).** The text says that days are dropped without using forward-looking information. The two outlier filters use standard deviations over the whole sample, which is a mild look-ahead.

### Details the published paper leaves open

- **The outlier cutoffs.** The published text gives no number. CJS (2009, p. 24) uses two standard deviations for both filters.
- **Quotes without a matching put or call** in the parity filter. The final numbers of calls and puts differ in Table B.1, so unmatched quotes must have been kept.
- **The reference rate in the parity filter.** We read "daily median" as the median over all pairs on the date. The standard deviation around it is 81 to 112 basis points, depending on the sample. The paper reports about 90. Around the median of each maturity it would be below 30.
- **The rate earned on cash.** Page 236 says "risk-free rate" without naming one. Page 253 says that the parity-implied rate is the interest rate for the rest of the paper, so we use that.
- **Day count.** Interest here accrues over calendar days. Using trading days instead changes average returns by less than 0.01 points a month.
- **Morning and afternoon settlement.** The paper does not discuss it. Options that share expiration and strike but settle at different times are different contracts.

### Limits of the method

- Removing only negative implied rates cuts measurement error on one side. This matters most when interest rates are near zero.
- On some days few quotes pass the filters, and a portfolio then holds options far from its target. Not rebalancing on days without quotes near the money removes the worst cases. On 0.3% of the remaining portfolio-days, the average moneyness is still more than 0.05 away from the target. March 2020 is affected most: on March 17 and 18, no filtered call had moneyness between 1.05 and 1.125. The call portfolios at 1.075 and 1.10 return 4.7% and 9.2% for that month, while the index falls 12.5%. Had the call portfolios not been rebalanced on those two days, they would return -1.9% and 0.5%. The rest of the gap to the index comes mainly from the convexity of these options in a month with large moves in both directions.
- Average returns of daily rebalanced option portfolios are affected by noise in quoted midpoints, most of all for cheap options.
- In the earlier part of the sample, option quotes were recorded about 15 minutes after the stock market closed, so option and index prices are not simultaneous.
- The elasticity comes from the Black-Scholes-Merton model. Realized betas differ from one, as the paper points out (p. 239).

## Where this pipeline departs from the paper

| Choice | Paper | Here | Why, and how much it matters |
|---|---|---|---|
| First day of each month | Appears to be missing from the published series | Included | A monthly return should cover the month, and the text describes it that way. Adds about 0.3 points a month in 1996-2012. |
| Dropping small weights | Below 1% of the portfolio | Below 1% of the portfolio's largest weight | Strikes and expirations are now so dense that every option can fall below 1%, which empties the portfolio. Up to January 2012 the two rules differ by 0.004 points a month on average. After that, the paper's rule leaves 10% of portfolio-days without a position (24% in 2024) and loses 18% of portfolio-months. |
| Days with few filtered quotes | No rebalancing on days without any filtered quote | For each option type, no rebalancing on days without a filtered quote with moneyness of 0.95 to 1.05, the range the paper uses to set interest rates (p. 253) | Otherwise the kernel puts all 27 portfolios of a type into whatever few options are left, however far from the targets. This applies to 26 days for calls and 27 for puts, out of 7,298 trading days; on 17 of these 53 there is no filtered quote of the type at all. Example: on March 13, 2020 only four calls pass the filters, all 14% to 20% out of the money with 7 days left. If the portfolios are moved into them, they miss most of the index's 12% fall on March 16, and the 0.90 call portfolio returns 1.7% for the month instead of -7.8%, while the index falls 12.5%. The rule changes 14 months. It raises average returns by 0.01 points a month up to January 2012; afterwards it lowers those of calls by 0.06 and raises those of puts by 0.01. |
| Dividend yield | OptionMetrics | Implied by put-call parity across strikes, trailing 21-day median | The pull does not include the vendor's yield. |
| Morning and afternoon settlement | Not discussed | Keep the cheaper of two quotes with the same terms, normally the morning-settled one | The pull has no settlement flag. The case never occurs before 2017. After that, choosing by file order instead changes average returns by less than 0.02 points a month. Payoffs at expiration use the index close, although morning-settled options are paid on opening prices. |
| T-bill rate in the first pass | Matched to maturity | Three-month rate for every maturity, as quoted | Used only in the 5% to 100% volatility filter and to fill dates without any implied rate. |
| Sample | April 1986 to January 2012 | January 1996 to December 2024 | The Berkeley data for 1986-1995 are not available here. |

Choices that follow the paper but deserve a note:

- **Cash rate.** With the T-bill rate instead of the parity-implied rate, average returns in 1996-2012 are lower by 0.05 points a month for calls and 0.06 for puts, and by 0.03 and 0.04 afterwards.
- **Negative-rate filter.** Without it, average returns for 1996-2024 are higher by 0.02 points a month for calls and 0.01 for puts. For calls, the difference is 0.04 up to January 2012 and less than 0.01 afterwards; for puts, it is less than 0.01 and then 0.02. The fit to HKM is slightly worse for calls and about the same for puts.
- **Whole-sample thresholds.** Extending the sample changes the Level 3 thresholds for earlier years, so adding a year will change past returns slightly.

`sensitivity_checks.py` measures the cash rate, the weight cutoff and the rule for days with few filtered quotes, and lists those days in `_output/days_not_rebalanced.csv`. The other effects in this section, and that of the day count above, were measured once, when the pipeline was rewritten.

Possible improvements: pull the vendor's dividend yield, and pull the settlement flag (`am_settlement`) or the contract identifier (`optionid`) so that contracts are matched exactly.

## Comparison with the published series

### Filters

Quotes left after each filter, January 1996 to January 2012, beside CJS Table B.1:

| After | Here | Table B.1 |
|---|---:|---:|
| Raw data | 3,410,570 | 3,410,396 |
| Zero bid | 3,138,492 | 3,138,336 |
| Days to expiration | 1,840,763 | 1,840,702 |
| Implied volatility range | 1,823,023 | 1,828,026 |
| Moneyness | 1,274,137 | 1,274,079 |
| Negative implied rate | 1,125,259 | 1,096,833 |
| Unable to compute volatility | 1,106,887 | 1,076,774 |
| Implied volatility outliers | 1,079,377 | 1,008,924 |
| Put-call parity outliers | 1,014,273 | 962,784 |

The first five steps agree within 0.3%. The later ones depend on the dividend yield and on standard deviations that here include the years after 2012.

### Returns

January 1996 to January 2012, in percent a month. **The first day of each month is left out of our series in this table only**, to match the published ones. The last column is the mean of the dataset as it is distributed, with all days. For January 1996, the day left out is January 5, the first day with a return, because the data begin on January 4. We do not know at which close the published January 1996 return starts.

| Portfolio | Correlation | Mean, here | Mean, HKM | SD, here | SD, HKM | Mean absolute error | Oct. 2008, here | Oct. 2008, HKM | Mean, all days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Call 0.90 | 0.999 | 0.19 | 0.18 | 4.42 | 4.41 | 0.07 | -10.3 | -10.6 | 0.50 |
| Call 0.925 | 0.999 | 0.16 | 0.16 | 4.39 | 4.38 | 0.08 | -9.7 | -10.1 | 0.47 |
| Call 0.95 | 0.999 | 0.12 | 0.13 | 4.37 | 4.35 | 0.09 | -8.9 | -9.5 | 0.44 |
| Call 0.975 | 0.998 | 0.11 | 0.09 | 4.37 | 4.33 | 0.10 | -8.1 | -8.7 | 0.42 |
| Call 1.00 | 0.998 | 0.07 | 0.05 | 4.34 | 4.28 | 0.13 | -7.1 | -7.1 | 0.38 |
| Call 1.025 | 0.997 | 0.04 | -0.01 | 4.34 | 4.23 | 0.17 | -6.1 | -6.7 | 0.34 |
| Call 1.05 | 0.997 | 0.03 | -0.02 | 4.34 | 4.26 | 0.21 | -5.0 | -5.9 | 0.32 |
| Call 1.075 | 0.994 | 0.02 | -0.02 | 4.29 | 4.20 | 0.28 | -3.9 | -4.4 | 0.30 |
| Call 1.10 | 0.990 | 0.05 | -0.02 | 4.19 | 4.12 | 0.38 | -2.4 | -3.2 | 0.33 |
| Put 0.90 | 0.997 | 1.17 | 1.24 | 6.48 | 6.61 | 0.34 | -33.3 | -32.7 | 1.50 |
| Put 0.925 | 0.998 | 1.02 | 1.08 | 6.22 | 6.29 | 0.26 | -31.7 | -30.5 | 1.34 |
| Put 0.95 | 0.998 | 0.88 | 0.90 | 5.97 | 6.05 | 0.19 | -30.0 | -29.0 | 1.20 |
| Put 0.975 | 0.999 | 0.74 | 0.74 | 5.75 | 5.79 | 0.15 | -28.4 | -27.9 | 1.06 |
| Put 1.00 | 0.999 | 0.59 | 0.58 | 5.55 | 5.57 | 0.12 | -27.1 | -26.5 | 0.91 |
| Put 1.025 | 0.999 | 0.50 | 0.47 | 5.37 | 5.35 | 0.09 | -25.9 | -25.3 | 0.81 |
| Put 1.05 | 0.999 | 0.45 | 0.43 | 5.19 | 5.16 | 0.08 | -24.4 | -23.9 | 0.76 |
| Put 1.075 | 0.999 | 0.41 | 0.40 | 5.06 | 5.03 | 0.07 | -23.4 | -22.7 | 0.72 |
| Put 1.10 | 1.000 | 0.38 | 0.37 | 4.98 | 4.94 | 0.07 | -22.4 | -21.9 | 0.69 |

The remaining differences are largest for out-of-the-money options, where fewer contracts are close to the target and the filters matter most.

**The 54 individual series.** They are posted on Alexi Savov's web page at NYU Stern. The comparison is the same as above, again without the first day of each month, from January 1996 to January 2012 and in percent a month. Each row summarizes nine portfolios.

| Portfolios | Correlation, lowest | Correlation, average | Mean, here | Mean, CJS | Difference in means, range | Mean absolute error, average |
|---|---:|---:|---:|---:|---:|---:|
| Calls, 30 days | 0.964 | 0.989 | 0.05 | 0.00 | -0.03 to 0.14 | 0.33 |
| Calls, 60 days | 0.989 | 0.997 | 0.08 | 0.06 | -0.01 to 0.05 | 0.16 |
| Calls, 90 days | 0.996 | 0.998 | 0.13 | 0.11 | 0.01 to 0.03 | 0.12 |
| Puts, 30 days | 0.991 | 0.997 | 0.80 | 0.84 | -0.20 to 0.02 | 0.29 |
| Puts, 60 days | 0.997 | 0.999 | 0.66 | 0.65 | -0.03 to 0.03 | 0.15 |
| Puts, 90 days | 0.996 | 0.999 | 0.59 | 0.57 | 0.01 to 0.03 | 0.13 |

The correlation is above 0.99 for 50 of the 54. The fit is weakest for 30-day options far out of the money: the 1.10 call has a correlation of 0.964 and a mean 0.14 points above the published one, and the mean of the 0.90 put is 0.20 points below it. `_output/validation_cjs.csv` has every portfolio.

To repeat the comparisons, save the authors' posted file as `_data/DataThePuzzleOfOptionReturns.txt` and run `uv run doit validate`. Without that file, the comparison with CJS is skipped. The file of HKM is downloaded.

### Tables 4 and 5 of HKM

HKM estimate the price of intermediary capital risk in seven asset classes. The table below repeats the options column: betas of the 18 portfolios on the capital risk factor and the market (Table 4), and the prices of risk from a regression of mean excess returns on those betas (Table 5). Returns are quarterly, in excess of the T-bill rate and in percent. The factors are the ones HKM post.

| Statistic | HKM (2017) | Their posted returns | Their posted returns, 1996-2011 | Ours, 1996-2011, without the first day of each month | Ours, 1996-2011, all days |
|---|---:|---:|---:|---:|---:|
| Mean excess return | 1.11 | 1.11 | 0.38 | 0.41 | 1.39 |
| Its spread over portfolios | 1.47 | 1.47 | 1.19 | 1.10 | 1.17 |
| Mean beta, capital | -0.01 | -0.01 | 0.00 | 0.00 | 0.03 |
| Its spread | 0.05 | 0.05 | 0.03 | 0.04 | 0.04 |
| Mean beta, market | 0.83 | 0.83 | 0.84 | 0.85 | 0.91 |
| Its spread | 0.11 | 0.11 | 0.18 | 0.16 | 0.17 |
| Mean R2 | 0.79 | 0.79 | 0.81 | 0.81 | 0.90 |
| Price of capital risk | 22.41 | 22.43 | 23.37 | 23.85 | 23.34 |
| Price of market risk | 2.82 | 2.81 | 2.61 | 0.78 | 1.54 |
| Intercept | -1.11 | -1.10 | -1.85 | -0.24 | -0.79 |
| Cross-sectional R2 | 0.99 | 0.99 | 0.95 | 0.94 | 0.95 |
| Mean absolute pricing error | 0.14 | 0.14 | 0.23 | 0.23 | 0.23 |

HKM use 1986Q2 to 2011Q4, and our data start in 1996, so the fair comparison is between the third and fourth columns of numbers. The price of capital risk, the main result, is nearly the same, also with all days. The price of market risk and the intercept differ. The market betas are so alike that the regression can hardly tell the two apart, and a small difference in means moves one against the other.

With all days, the mean R2 rises from 0.81 to 0.90. The market return of the quarter includes the first day of each month, and returns that leave it out follow the market less closely. This is one more sign that the day is missing from the published series.

`validate_against_published.py` writes the table to `_output/hkm_tables_4_and_5.csv`.

### What has not been validated

- Returns after January 2012 against another source. No published series covers them. The tests check that they behave like the earlier ones: betas on the index near one and falling with moneyness, and losses in the known crashes.
- The level of returns against CJS Table 3 directly. The table covers April 1986 to January 2012 and this dataset starts in 1996, so its averages should not be expected to match.

## Tests

`uv run doit test` runs the tests in `tests/`. Tests that need the data are skipped when the files have not been built.

- `test_filters.py` and `test_portfolios.py` check each rule on small made-up quotes.
- `test_inputs.py` checks the pulled quotes: every trading day of the exchange is there, the index has its known closes, strikes and rates have the right units, and prices respect the arbitrage bounds. It also computes the VIX from the quotes on 15 days, with the formula of the Cboe, and compares it with the published index. The median gap is below 4% of the index and the largest below 10%.
- `test_outputs.py` checks the filtered quotes and the returns against the papers: Table B.1 of CJS, the 54 series of CJS, the 18 of HKM, and the options column of HKM's Tables 4 and 5. It also checks the layout of the two datasets.

A failure after a new pull is a reason to look at the data first, and to change the limit only if the data are right.

## Code

| File | Purpose |
|---|---|
| `src/pull_option_data.py` | Pulls quotes from WRDS |
| `src/option_quotes.py` | Loads the pulled quotes and converts units |
| `src/bsm_pricer.py` | Black-Scholes-Merton prices, elasticities, and implied volatilities |
| `src/implied_rates.py` | Dividend yields and interest rates implied by put-call parity |
| `src/level_1_filters.py`, `level_2_filters.py`, `level_3_filters.py` | The filters |
| `src/calc_filters.py` | Runs the filters and records the counts |
| `src/calc_portfolios.py` | Builds daily and monthly portfolio returns |
| `src/create_ftsfr_datasets.py` | Writes the two output files |
| `src/validate_against_published.py` | Compares the results with the published series and tables, where available |
| `src/sensitivity_checks.py` | Measures the effect of three choices in the portfolio step |
