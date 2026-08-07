"""Sign conventions for Cont-style order-flow imbalance.

Each test pins ONE branch of the OFI recursion by its economic meaning,
which is the only way to catch a sign error: a flipped branch still
produces plausible-looking numbers, and a correlation against returns
is attenuated rather than obviously broken.

Convention under test: OFI > 0 means net buying pressure at the touch.
"""

import numpy as np
import pandas as pd

from market_microstructure.orderbook.book_metrics import order_flow_imbalance


def _two_states(bid, ask, bid_sz, ask_sz, bid2, ask2, bid_sz2, ask_sz2):
    """Two consecutive book states; OFI is defined on the transition."""
    return pd.DataFrame({
        "best_bid": [bid, bid2], "best_ask": [ask, ask2],
        "bid_sz_1": [bid_sz, bid_sz2], "ask_sz_1": [ask_sz, ask_sz2],
    })


# --- bid-side branches ------------------------------------------------

def test_bid_price_rises_is_buying_pressure():
    # bid steps up: new buyers at a better price
    s = _two_states(3.00, 3.02, 10, 10, 3.01, 3.02, 7, 10)
    assert order_flow_imbalance(s).iloc[1] > 0


def test_bid_price_falls_is_selling_pressure():
    # bid steps down: the previous queue was consumed or withdrawn
    s = _two_states(3.00, 3.02, 10, 10, 2.99, 3.02, 10, 10)
    assert order_flow_imbalance(s).iloc[1] < 0


def test_bid_queue_grows_is_buying_pressure():
    s = _two_states(3.00, 3.02, 10, 10, 3.00, 3.02, 15, 10)
    assert order_flow_imbalance(s).iloc[1] > 0


# --- ask-side branches (the ones that were previously inverted) -------

def test_ask_retreats_is_buying_pressure():
    """Best ask moves UP: sellers withdraw, the book gets cheaper to lift.
    This is bullish, so OFI must be positive."""
    s = _two_states(3.00, 3.02, 10, 10, 3.00, 3.03, 10, 8)
    assert order_flow_imbalance(s).iloc[1] > 0


def test_ask_undercuts_is_selling_pressure():
    """Best ask moves DOWN: sellers undercut. Bearish, so OFI negative."""
    s = _two_states(3.00, 3.02, 10, 10, 3.00, 3.01, 10, 6)
    assert order_flow_imbalance(s).iloc[1] < 0


def test_ask_queue_grows_is_selling_pressure():
    s = _two_states(3.00, 3.02, 10, 10, 3.00, 3.02, 10, 15)
    assert order_flow_imbalance(s).iloc[1] < 0


# --- exact magnitudes -------------------------------------------------

def test_ask_retreat_magnitude_is_previous_queue():
    """Contribution of a retreating ask is +Q^a_{n-1}: the size that left."""
    s = _two_states(3.00, 3.02, 10, 12, 3.00, 3.03, 10, 4)
    # bid unchanged in price and size -> e_b = 0, so OFI = -e_a = +12
    assert np.isclose(order_flow_imbalance(s).iloc[1], 12.0)


def test_ask_undercut_magnitude_is_new_queue():
    """Contribution of an undercutting ask is -Q^a_n: the size that arrived."""
    s = _two_states(3.00, 3.02, 10, 12, 3.00, 3.01, 10, 5)
    assert np.isclose(order_flow_imbalance(s).iloc[1], -5.0)


# --- antisymmetry -----------------------------------------------------

def test_book_reflection_negates_ofi():
    """Reflecting the book through its mid (swapping the roles of the two
    sides) must negate OFI. A sign error on one side only breaks this."""
    s = _two_states(3.00, 3.02, 10, 10, 3.01, 3.02, 7, 10)
    mirrored = pd.DataFrame({
        "best_bid": -s["best_ask"], "best_ask": -s["best_bid"],
        "bid_sz_1": s["ask_sz_1"], "ask_sz_1": s["bid_sz_1"],
    })
    assert np.isclose(order_flow_imbalance(s).iloc[1],
                      -order_flow_imbalance(mirrored).iloc[1])


def test_static_book_gives_zero():
    s = _two_states(3.00, 3.02, 10, 10, 3.00, 3.02, 10, 10)
    assert np.isclose(order_flow_imbalance(s).iloc[1], 0.0)
