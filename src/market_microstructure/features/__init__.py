"""Source-agnostic feature engineering: bars and trade-based microstructure metrics.

These operate on the *standardized* trades schema, so they work unchanged for any
adapter (NG today, XBID later) that emits that schema.
"""
