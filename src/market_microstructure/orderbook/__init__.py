"""Order-book (MBO / Dataset B) layer — INTENTIONALLY NOT YET IMPLEMENTED.

This is deferred on purpose. Before writing an L3 reconstruction engine, settle
one design decision (see README "Open decision before Task 2"):

  (a) hand-roll A/C/M/R/T reconstruction from Databento MBO, vs.
  (b) download Databento MBP-10 (pre-aggregated top-10 book) and skip most of it,
      keeping only a thin reconstructor for understanding / cross-check.

The reusable asset is the abstract OrderBook *interface* and the book-derived
metrics (spread, mid, microprice, depth, OFI) — NOT the Databento-specific parser,
which will not transfer to XBID's M7/EPEX format anyway.

reconstruction.py and book_metrics.py will be added once (a)/(b) is chosen.
"""
