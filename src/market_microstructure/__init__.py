"""Reusable microstructure research framework.

Layers are source-agnostic where shared (cleaning, features, plotting) and
source-specific only at the ingestion boundary (databento_ng_trades, ...).
The intent is that an XBID electricity adapter can be added under data/ later
without touching the feature or plotting layers.
"""

__version__ = "0.1.0"
