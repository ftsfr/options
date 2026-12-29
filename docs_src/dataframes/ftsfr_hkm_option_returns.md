Monthly returns of 18 portfolios of S&P 500 index (SPX) options, January 1996 to December 2024. They follow He, Kelly, and Manela (2017), "HKM" below: calls and puts at nine levels of moneyness. Each is an average of three portfolios in `ftsfr_cjs_option_returns`, which are computed from option quotes in WRDS.

## Columns

| Column | Description |
|---|---|
| `unique_id` | Portfolio, as `hkm_{type}_{moneyness}`. `hkm_C_1000` holds calls, moneyness 1.00 |
| `ds` | Last day of the month |
| `y` | Return over the month, as a decimal |

## Before you use it

- **Returns are raw,** not in excess of the risk-free rate.
- **Put portfolios are short puts.** Every portfolio targets an index beta of one, with the rest in cash.
- **Every trading day of the month counts.** The returns that HKM published appear to leave out the first one, which makes the averages here about 0.3 percentage points a month higher in 1996-2012.
- January 1996 starts at the close of January 4, the first day in the data.

## How it is built

### 1. The 54 underlying portfolios

There is one for each option type (call or put), target moneyness $m^*$ and target maturity $D^*$. Moneyness is the strike over the index. The steps, in short:

1. Filter the quotes as in Constantinides, Jackwerth, and Savov (2013), and take the midpoint $V$ as the price.
2. At each close, weight the options of the type by how close they are to the target, with bandwidths of 0.0125 in moneyness and 10 days in maturity:

$$
w_i \propto \exp\left[ -\frac{1}{2} \left( \frac{m_i - m^*}{0.0125} \right)^2 - \frac{1}{2} \left( \frac{D_i - D^*}{10} \right)^2 \right], \qquad \sum_i w_i = 1
$$

3. Put $w_i / e_i$ into the option and the rest of $w_i$ into cash, where $e_i$ is the elasticity of the option price to the index. This targets an index beta of one.
4. Hold to the next trading day, $n$ calendar days later, with cash at the rate $r_i$ implied by put-call parity:

$$
R_{t+1} = \sum_i \left[ \frac{w_i}{e_i} \cdot \frac{V_{i,t+1} - V_{i,t}}{V_{i,t}} + \left( w_i - \frac{w_i}{e_i} \right) r_i \frac{n}{365} \right]
$$

5. Compound the daily returns of the month:

$$
y^{\text{CJS}}_{m^*, D^*} = \prod_{t \in \text{month}} (1 + R_t) - 1
$$

The documentation of `ftsfr_cjs_option_returns` gives every step in full: the filters, the interest rate, the dividend yield, the elasticity and the special cases.

### 2. The average over maturities

For each type and moneyness:

$$
y_{m^*} = \frac{1}{3} \left( y^{\text{CJS}}_{m^*, 30} + y^{\text{CJS}}_{m^*, 60} + y^{\text{CJS}}_{m^*, 90} \right)
$$

If one of the three is missing in a month, the average is missing.

## How close it is to the paper

Without the first day of each month, the correlation with the 18 series that the authors post is 0.998 on average for January 1996 to January 2012, and at least 0.990. The posted series are used only for this comparison.

The [replication notes](../replication_notes.md) have the full comparison, with Tables 4 and 5 of HKM.

## References

- He, Z., B. Kelly, and A. Manela (2017). "Intermediary Asset Pricing: New Evidence from Many Asset Classes." *Journal of Financial Economics* 126(1), 1-35.
- Constantinides, G. M., J. C. Jackwerth, and A. Savov (2013). "The Puzzle of Index Option Returns." *Review of Asset Pricing Studies* 3(2), 229-257.
