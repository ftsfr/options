"""
Black-Scholes-Merton (BSM) values for European index options with a continuous
dividend yield.

All functions work on numpy arrays. `is_call` is a boolean array: True for a
call, False for a put. Rates and dividend yields are continuously compounded
annual decimals and `years` is the time to expiration in years.
"""

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2 * np.pi)


def _d1(spot, strike, years, rate, dividend_yield, volatility):
    """The d1 term of the BSM formula."""
    drift = rate - dividend_yield + 0.5 * volatility**2
    return (np.log(spot / strike) + drift * years) / (volatility * np.sqrt(years))


def bsm_price(spot, strike, years, rate, dividend_yield, volatility, is_call):
    """BSM price of a European option."""
    sign = np.where(is_call, 1.0, -1.0)
    d1 = _d1(spot, strike, years, rate, dividend_yield, volatility)
    d2 = d1 - volatility * np.sqrt(years)
    discounted_spot = spot * np.exp(-dividend_yield * years)
    discounted_strike = strike * np.exp(-rate * years)
    return sign * (discounted_spot * ndtr(sign * d1) - discounted_strike * ndtr(sign * d2))


def bsm_delta(spot, strike, years, rate, dividend_yield, volatility, is_call):
    """BSM delta: positive for a call, negative for a put."""
    sign = np.where(is_call, 1.0, -1.0)
    d1 = _d1(spot, strike, years, rate, dividend_yield, volatility)
    return sign * np.exp(-dividend_yield * years) * ndtr(sign * d1)


def bsm_vega(spot, strike, years, rate, dividend_yield, volatility):
    """BSM vega, per unit of volatility. The same for calls and puts."""
    d1 = _d1(spot, strike, years, rate, dividend_yield, volatility)
    density = np.exp(-0.5 * d1**2) / SQRT_2PI
    return spot * np.exp(-dividend_yield * years) * np.sqrt(years) * density


def bsm_elasticity(price, spot, strike, years, rate, dividend_yield, volatility, is_call):
    """Elasticity of the option price with respect to the index, delta * S / V.

    Above 1 for a call and below -1 for a put (CJS 2013, p. 236). `price` is the
    option's own price, which equals the BSM price when `volatility` is the
    volatility implied by it.
    """
    delta = bsm_delta(spot, strike, years, rate, dividend_yield, volatility, is_call)
    return delta * spot / price


def implied_volatility(
    price, spot, strike, years, rate, dividend_yield, is_call, tolerance=1e-7, max_iterations=80
):
    """Volatility at which the BSM price equals `price`.

    Newton's method, falling back to bisection whenever a Newton step leaves the
    current bracket. Returns NaN where no volatility exists: the price is below
    the discounted intrinsic value (negative time value) or above the option's
    upper bound.
    """
    sign = np.where(is_call, 1.0, -1.0)
    discounted_spot = spot * np.exp(-dividend_yield * years)
    discounted_strike = strike * np.exp(-rate * years)
    lower_bound = np.maximum(sign * (discounted_spot - discounted_strike), 0.0)
    upper_bound = np.where(is_call, discounted_spot, discounted_strike)
    solvable = (price > lower_bound) & (price < upper_bound)

    volatility = np.where(solvable, 0.2, np.nan)
    low = np.full(volatility.shape, 1e-3)
    high = np.full(volatility.shape, 5.0)
    active = np.flatnonzero(solvable)

    for _ in range(max_iterations):
        if active.size == 0:
            break
        guess = volatility[active]
        inputs = (spot[active], strike[active], years[active], rate[active], dividend_yield[active])
        error = bsm_price(*inputs, guess, is_call[active]) - price[active]
        low[active] = np.where(error <= 0, guess, low[active])
        high[active] = np.where(error > 0, guess, high[active])

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            newton = guess - error / bsm_vega(*inputs, guess)
        inside = (newton > low[active]) & (newton < high[active])
        update = np.where(inside, newton, 0.5 * (low[active] + high[active]))

        volatility[active] = update
        active = active[np.abs(update - guess) >= tolerance]

    return volatility
