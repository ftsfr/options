"""
Level 1 filters: duplicate quotes and zero bids (CJS 2013, Appendix B, p. 252).

The paper's Table B.1 also has a "Volume = 0" row, but it removes nothing, so
no volume filter is applied here.
"""

import polars as pl

from option_quotes import QUOTE_TERMS


def identical_filter(quotes):
    """Keep one of any quotes with the same terms and the same price."""
    return quotes.unique(
        subset=[*QUOTE_TERMS, "best_bid", "best_offer"], keep="first", maintain_order=True
    )


def same_terms_filter(quotes):
    """Keep the cheaper of two quotes with the same terms and different prices.

    The paper keeps the quote whose implied volatility is closest to its
    moneyness neighbors. In its sample that rule removes 11 quotes. From 2017
    the case is common and has another cause: a morning-settled SPX option and an
    afternoon-settled SPXW option can share type, strike and expiration, and
    they are different contracts. Choosing by implied volatility each day would
    switch between them, and a one-day return would then mix two contracts.
    The afternoon option has a few hours more to run and is normally the dearer,
    so the cheaper quote follows the morning-settled series the paper used. The
    pull has no settlement flag, so this is an approximation.
    """
    return quotes.sort(*QUOTE_TERMS, "mid_price").unique(
        subset=QUOTE_TERMS, keep="first", maintain_order=True
    )


def zero_bid_filter(quotes):
    """Remove quotes with a bid of zero."""
    return quotes.filter(pl.col("best_bid") > 0)
