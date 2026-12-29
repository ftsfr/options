Monthly returns of 54 portfolios of S&P 500 index (SPX) options, January 1996 to December 2024. They follow Constantinides, Jackwerth, and Savov (2013), "CJS" below: calls and puts, nine levels of moneyness, three maturities. Everything is computed from option quotes in WRDS.

## Columns

| Column | Description |
|---|---|
| `unique_id` | Portfolio, as `cjs_{type}_{moneyness}_{maturity}`. `cjs_C_1000_30` holds calls, moneyness 1.00, 30 days |
| `ds` | Last day of the month |
| `y` | Return over the month, as a decimal |

## Before you use it

- **Returns are raw,** not in excess of the risk-free rate.
- **Put portfolios are short puts.** Every portfolio targets an index beta of one, with the rest in cash.
- **Every trading day of the month counts.** The returns that CJS published appear to leave out the first one, which makes the averages here about 0.3 percentage points a month higher in 1996-2012.
- January 1996 starts at the close of January 4, the first day in the data.

## How it is built

### 1. Quotes

The inputs are the daily SPX quotes and index closes of OptionMetrics (`secid` 108105) and the three-month T-bill rate of the Federal Reserve, all from WRDS. For an option with strike $K$ and $D$ calendar days to expiration, on a day when the index closes at $S$:

$$
V = \frac{\text{bid} + \text{ask}}{2}, \qquad m = \frac{K}{S}, \qquad T = \frac{D}{365}
$$

$V$ is the price of the option, $m$ its moneyness and $T$ its maturity in years.

### 2. Dividend yield and interest rate

Both come from put-call parity. For a call price $C$ and a put price $P$ with the same strike and expiration,

$$
C - P = S e^{-qT} - K e^{-rT}
$$

- **Dividend yield $q$.** For each expiration of 60 to 365 days, a regression of $C - P$ on $K$ has the intercept $S e^{-qT}$, which gives $q$. It uses strikes within 10% of the index, and at least five pairs. The day's yield is the median over expirations, and then the median of the last 21 days.
- **Interest rate $r$.** Given $q$, each pair implies a rate:

$$
r = -\frac{1}{T} \ln \frac{S e^{-qT} - C + P}{K}
$$

The rate of an expiration is the median over its pairs with $0.95 \le m \le 1.05$. Expirations without such a pair are interpolated from the others of that day.

### 3. Filters

They follow Appendix B of CJS, in this order:

1. Keep one quote per contract. Remove quotes with a bid of zero.
2. Keep $7 \le D \le 180$, then implied volatilities of 5% to 100% (computed with the T-bill rate), then $0.8 \le m \le 1.2$.
3. Remove both options of a pair that implies $r < 0$, and every quote with a negative time value.
4. Remove outliers in implied volatility $\sigma$. For each day, expiration and type, $\ln \sigma$ is fitted as a quadratic in $m$. A quote is removed if its relative distance from the curve, $\sigma / \hat\sigma - 1$, is larger than two standard deviations of that distance for options of similar moneyness.
5. Remove both options of a pair whose implied rate is more than two standard deviations from the median of the day.

The filters apply when an option is bought, not when it is sold.

### 4. Weights

At each close, a portfolio with target moneyness $m^*$ and target maturity $D^*$ gives every filtered option $i$ of its type the weight

$$
w_i \propto \exp\left[ -\frac{1}{2} \left( \frac{m_i - m^*}{0.0125} \right)^2 - \frac{1}{2} \left( \frac{D_i - D^*}{10} \right)^2 \right], \qquad \sum_i w_i = 1
$$

The targets are $m^* \in \{0.90, 0.925, \dots, 1.10\}$ and $D^* \in \{30, 60, 90\}$. Weights below 1% of the largest one are dropped. One option can belong to several portfolios.

### 5. Leverage

The elasticity of an option is the percentage change of its price for a 1% change of the index:

$$
e_i = \Delta_i \frac{S}{V_i}, \qquad \Delta_i = \pm\, e^{-q T_i}\, \Phi(\pm d_{1,i}), \qquad d_{1,i} = \frac{\ln(S/K_i) + (r_i - q + \sigma_i^2/2)\, T_i}{\sigma_i \sqrt{T_i}}
$$

with $+$ for calls and $-$ for puts. Of each weight, $w_i / e_i$ goes into the option and $w_i - w_i / e_i$ into cash. The position then moves about one for one with the index. For a put $e_i < -1$, so the portfolio sells it.

### 6. Daily and monthly returns

Positions are held to the next trading day, $n$ calendar days later:

$$
R_{t+1} = \sum_i \left[ \frac{w_i}{e_i} \cdot \frac{V_{i,t+1} - V_{i,t}}{V_{i,t}} + \left( w_i - \frac{w_i}{e_i} \right) r_i \frac{n}{365} \right]
$$

The weights, elasticities and rates are those of day $t$. The return of a month compounds its daily returns:

$$
y = \prod_{t \in \text{month}} (1 + R_t) - 1
$$

Three special cases:

- **No quote on the day of sale.** An option that has expired is worth its payoff. On the last trading day of a month, the price comes from a volatility surface fitted to the quotes of that day. Otherwise the option and its cash stay in the portfolio at their purchase value, and new positions share the rest. When the option has a price again, its whole return is booked that day.
- **No filtered quote with $0.95 \le m \le 1.05$.** The portfolios of that type keep their positions that day.
- **A missing daily return.** The return of the month is missing too, not zero.

## How close it is to the paper

Without the first day of each month, the correlation with the 54 series that the authors post is 0.997 on average for January 1996 to January 2012. It is above 0.99 for 50 of them. The posted series are used only for this comparison.

The [replication notes](../replication_notes.md) have the full comparison and every departure from the paper.

## Reference

Constantinides, G. M., J. C. Jackwerth, and A. Savov (2013). "The Puzzle of Index Option Returns." *Review of Asset Pricing Studies* 3(2), 229-257.
