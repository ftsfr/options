# SPX Options

Monthly returns of S&P 500 index (SPX) option portfolios, sorted on moneyness and maturity, from January 1996 to December 2024.

**Replication.** It replicates the option portfolios of both papers below: once the first day of each month is left out, as the published series appear to do, the correlations average 0.998 for the 18 portfolios of He, Kelly, and Manela (2017) and 0.997 for the 54 of Constantinides, Jackwerth, and Savov (2013) (see the [replication notes](docs_src/replication_notes.md#returns)).

## What you get

| File in `_data/` | Content |
|---|---|
| `ftsfr_cjs_option_returns.parquet` | 54 portfolios of Constantinides, Jackwerth, and Savov (2013): calls and puts, 9 levels of moneyness, 3 maturities |
| `ftsfr_hkm_option_returns.parquet` | 18 portfolios of He, Kelly, and Manela (2017): the averages over the 3 maturities |

Columns: `unique_id` (for example `cjs_C_1000_30`), `ds` (month end) and `y` (return, as a decimal).

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a WRDS account with OptionMetrics. Keep your WRDS password in `~/.pgpass`.

```bash
uv tool install chartbook-cli  # once, for every project
git clone https://github.com/ftsfr/options.git
cd options
cp .env.example .env
```

Set `WRDS_USERNAME` in `.env`, then pull the data and build everything:

```bash
uv run doit
```

The files are written to `_data/`, and a site with charts and documentation to `docs/index.html`.

The filter step needs about 13 GB of memory. Apart from the WRDS pull, the build takes a few minutes.

### Check that your data match ours

To match the data used on the current version of the FTSFR website, run:

```bash
uv run chartbook lock --check
```

It compares your files with the hashes in `chartbook.lock`. They match if every line has a ✓: `exact match`, or
`rows match through <date>` if your pull has newer rows. A ✗ names the dates that differ, for example because the source
has revised its data.

## Before you use the data

- **Returns are raw,** not in excess of the risk-free rate.
- **Put portfolios are short puts.** Every portfolio targets an index beta of one, so puts are sold and calls are bought, with the rest in cash.
- **Averages are about 0.3 percentage points a month higher than the published ones** in 1996-2012. We include every trading day of the month, and the published returns appear to leave out the first.

## Method

Each day, a portfolio holds all filtered options of its type. The weights depend on how close an option is to the moneyness (0.90 to 1.10) and maturity (30, 60 or 90 days) of the portfolio. Each position is scaled by the option's elasticity and held to the next trading day, and daily returns are compounded into months. The filters are those of Constantinides, Jackwerth, and Savov.

## Data sources

- **OptionMetrics (WRDS):** SPX option quotes and index closes
- **Federal Reserve (WRDS):** three-month T-bill rate

## References

- Constantinides, G. M., J. C. Jackwerth, and A. Savov (2013). "The Puzzle of Index Option Returns." *Review of Asset Pricing Studies* 3(2), 229-257.
- He, Z., B. Kelly, and A. Manela (2017). "Intermediary Asset Pricing: New Evidence from Many Asset Classes." *Journal of Financial Economics* 126(1), 1-35.

## More

- [Documentation of each file](docs_src/dataframes/): what it holds and how it is computed
- [Replication notes](docs_src/replication_notes.md): the method in detail, comparisons with the papers, and limits of the data
- [Changelog](CHANGELOG.md): changes to the data
