# SPX Options Pipeline

This pipeline builds monthly returns of leverage-adjusted S&P 500 index (SPX) option portfolios, following:

- **CJS (2013)**: Constantinides, Jackwerth, and Savov - 54 portfolios
- **HKM (2017)**: He, Kelly, and Manela - 18 portfolios

[Replication notes](docs_src/replication_notes.md) explain the method step by step, the problems we found in the papers, where this pipeline departs from them, and how close the results are to the published series.

> **Data built before December 2026 contained large errors and should be rebuilt.** The largest were away from the money: the average return of the 0.90 put portfolio was 9.3% a month and is now 1.7%. The [notes](docs_src/replication_notes.md#what-was-wrong-in-earlier-versions-of-this-dataset) list what was wrong.

## Outputs

- `_data/ftsfr_cjs_option_returns.parquet`: the 54 CJS portfolios
- `_data/ftsfr_hkm_option_returns.parquet`: the 18 HKM portfolios

Both have the columns `unique_id`, `ds` (month end), and `y` (return, as a decimal), and cover January 1996 to December 2024.

Before using them, note that:

- Returns are **raw**, not in excess of the risk-free rate.
- **Put portfolios are short puts.** Every portfolio targets an index beta of one, so puts are sold and calls are bought, with the rest in cash.
- Each month includes all of its trading days, except January 1996, which starts at the close of January 4, the first day in the data. The returns published by CJS and HKM appear to leave out the first day of every month. Including it raises average returns here by about 0.3 percentage points a month in 1996-2012. See the notes for the evidence.

## Data Source

WRDS OptionMetrics:

- SPX option quotes and index closes (secid=108105)
- Three-month T-bill rates, used only for a first screen of implied volatilities and for dates without a rate from put-call parity. Portfolios lend and borrow at the rate implied by put-call parity.

## Usage

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). On the first run it installs Python and every
   package, at the versions in `uv.lock`

2. Set up credentials:
   ```bash
   cp .env.example .env
   # Edit .env with your WRDS username
   ```

3. Run the pipeline:
   ```bash
   uv run doit
   ```

4. View the generated documentation in `docs/index.html`

The filter step needs about 13 GB of memory. Apart from the WRDS pull, the pipeline takes a few minutes.

Run the tests, which need no licensed data, with:

```bash
uv run python -m pytest tests
```

## Portfolio Construction

54 CJS portfolios = 9 moneyness targets × 3 maturities × 2 option types

- **Moneyness** (strike over index): 0.90, 0.925, 0.95, 0.975, 1.0, 1.025, 1.05, 1.075, 1.10
- **Maturities**: 30, 60, 90 days to expiration
- **Types**: Calls and Puts

18 HKM portfolios = averages of the CJS portfolios over the three maturities

Each day, a portfolio weights all filtered options of its type with a Gaussian kernel around its moneyness and maturity target, scales each position by the option's elasticity, and holds it to the next trading day. On the few days without a filtered quote near the money, positions are held instead of rebalanced. Daily returns are compounded into months.

### Filters (CJS Appendix B)

**Level 1:**
- Remove duplicate quotes
- Remove zero bids

**Level 2:**
- Days to expiration: 7-180
- Implied volatility: 5-100%
- Moneyness: 0.8-1.2
- Remove put-call pairs with a negative parity-implied interest rate
- Remove quotes with negative time value

**Level 3:**
- Remove implied volatilities far from a quadratic fitted to each date, maturity, and type
- Remove put-call pairs whose implied interest rate is far from the day's median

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
| `src/validate_against_published.py` | Compares the results with the published series, where available |
| `src/sensitivity_checks.py` | Measures the effect of three choices in the portfolio step |

## References

- Constantinides, G. M., J. C. Jackwerth, and A. Savov (2013). "The Puzzle of Index Option Returns." *Review of Asset Pricing Studies* 3(2), 229-257.
- He, Z., B. Kelly, and A. Manela (2017). "Intermediary Asset Pricing: New Evidence from Many Asset Classes." *Journal of Financial Economics* 126(1), 1-35.
