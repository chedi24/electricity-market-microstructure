# Electricity Market Microstructure

This is the code behind an MSc thesis on European intraday electricity market
microstructure and cross-border order-book coupling (France-Germany, the
XBID/SIDC continuous market). It's an early-stage empirical scaffold, not a
finished results repo.

**Data status, read this first.** Nothing in this repo yet is XBID electricity
data. What's here is Databento CME/NYMEX Natural Gas futures data, used as a
stand-in while the real order-book data gets sorted out. Gas is a
single-venue, price-time-priority continuous limit order book, so it's the
same underlying machinery as an XBID book, which makes it a reasonable place
to build and test reconstruction and microstructure code before pointing it
at electricity. It can't answer the actual coupling question though (more on
that under "Scope and honest limits" below).

The point of this first stage was to build a data engineering, order-book
reconstruction, and microstructure analysis layer that's actually reusable,
so that when XBID data is available it can be added as one more adapter
rather than triggering a rewrite.

---

## Status

| Stage | Layer | State |
|---|---|---|
| Task 1 | Trades (Dataset A): ingestion, OHLCV bars, trade metrics, figures | Built, tested, validated on real data |
| Task 2 | MBO (Dataset B): L3→L2 reconstruction, book metrics, figures | Built, tested, validated on real data |
| Task 3 | Stylized-facts checklist (SF1-SF6, returns and order flow) | Built and tested |
| Task 4 | Market impact: marginal impact vs size, response function (event-level) | Built, tested, validated on real data |
| Task 5 | Coupling prototype: rolling correlation, lead-lag, spread co-movement (linked-contract analogue) | Built and tested |
| Task 6 | Predictability: out-of-sample test of book signals vs forward returns, with costs | Built and tested |
| Task 7 | Cross-zonal strategy: gated spread reversion, gate-skill diagnostic | Built and tested |
| Next | XBID France-Germany adapter, coupling and decoupling proxies on real power data | Not started |

Both layers run on about a month of real Henry Hub NG data (2026-05-14 to
2026-06-12 for trades, MBO through 2026-06-14). Full detail and what these
results actually demonstrate is in [docs/VALIDATION.md](docs/VALIDATION.md).

A few of the headline numbers:

- Order-book reconstruction checks out: crossed-book fraction is about 0.0005
  across all 151 contracts, and a real book should almost never have the best
  bid sitting at or above the best ask.
- The liquidity term structure of the NG curve comes through as expected: the
  front-month spread sits at one tick ($0.001) and widens monotonically out
  to the deferred contracts.
- OFI turns out to be contemporaneous rather than predictive. Correlation
  with the same-minute return is about 0.20 over 30k minutes, but drops to
  about 0.01 against next-minute returns, which is what you'd expect in a
  reasonably efficient market.
- Market impact follows a square-root law. Event-level marginal impact has
  an exponent of about 0.50 on 765k NGN26 trades, impact is permanent to
  reinforcing over the first second, and 58% of individual trades don't move
  the mid at all (a deep-book baseline). One resolution lesson worth
  flagging: sampling impact at 1 second smears the effect down to near zero,
  so event-level mid extraction is what actually recovers the law. That
  matters directly for thin XBID products near gate closure.

---

## Architecture

The design keeps vendor-specific ingestion separate from a vendor-agnostic
core, so an XBID adapter should be able to slot in later without touching
the features or plotting code.

```
src/market_microstructure/
  config.py                  # YAML config + repo-root resolution (no absolute paths)
  data/                      # source-specific adapters -> standardized schema
    databento_ng_trades.py   #   Dataset A: DBN trades
    databento_ng_mbo.py      #   Dataset B: chunked .mbo.csv.zst reader
  orderbook/                 # vendor-agnostic order-book core
    book.py                  #   L2Book: the transfer contract (bids/asks, mid, microprice, depth)
    reconstruction.py        #   L3 (A/C/M/R) -> L2 reconstruction engine
    book_metrics.py          #   spread, microprice imbalance, OFI, event rates, summary
  features/                  # vendor-agnostic trade features
    bars.py                  #   OHLCV + VWAP + realized vol
    trade_metrics.py         #   daily summaries, aggressor flow, intraday curve
  analysis/roll_analysis.py  # contract-roll detection
  visualization/plots.py     # trade-layer figures (graceful skips)

scripts/                     # the runnable pipeline (numbered 01-25)
tests/                       # pytest; reconstruction has synthetic A/C/M/R/T cases
config/config.yaml           # data paths, degraded dates, sampling freq, filters
data/  reports/               # git-ignored; data stays local, outputs regenerated
docs/VALIDATION.md           # results and what they demonstrate
```

The transfer contract is `orderbook/book.py::L2Book`. Reconstruction produces
it, `book_metrics` only ever consumes it, and that split is deliberate. A
future XBID adapter, whether it reconstructs from raw order events or parses
ready-made snapshots, just needs to produce the same `L2Book` and every
metric works unchanged. The part that's genuinely Databento-specific is the
parser, and that won't transfer to XBID's EPEX/M7 format. Everything
downstream of `L2Book` will.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # makes market_microstructure importable
pytest -q                 # tests should pass
```

Drop the Databento job folders under `data/raw/` (git-ignored), for example
`data/raw/GLBX-20260615-HYWVBSEY4J/` for trades and
`data/raw/GLBX-20260615-Q7BAQBCKCF/` for MBO. These get auto-discovered by
the `GLBX-*` prefix, or you can pin them explicitly in `config/config.yaml`.

## Reproduce

```bash
# Task 1 - trades
python scripts/01_ingest_databento_ng_trades.py   # -> data/processed/ng_trades.parquet
python scripts/02_build_bars.py                    # -> data/processed/ng_bars_1min.parquet
python scripts/03_compute_trade_metrics.py         # -> reports/tables/*.csv
python scripts/04_make_trade_figures.py            # -> reports/figures/*.png

# Task 2 - order book (MBO). Step 05 takes a few minutes; it's multi-GB per day, chunked.
python scripts/05_ingest_databento_ng_mbo.py       # -> data/processed/ng_mbo_events/*.parquet
python scripts/06_reconstruct_orderbook.py          # -> data/processed/ng_orderbook_top.parquet
python scripts/07_compute_orderbook_metrics.py      # -> reports/tables/orderbook_summary.csv
python scripts/08_make_orderbook_figures.py          # -> reports/figures/*.png

# Task 3 - stylized-facts checklist
python scripts/09_stylized_facts.py                  # -> reports/figures/sf_*.png + stylized_facts_summary.csv

# Task 4 - market impact
python scripts/10_market_impact.py                   # 1s-sampled impact (response function R(tau))
python scripts/11_event_impact.py                    # event-level marginal impact vs size -> event_impact_vs_size.png

# Task 5 - coupling prototype (two linked contracts as a structural analogue)
python scripts/12_coupling_prototype.py              # rolling correlation, lead-lag, spread co-movement

# Task 6 - out-of-sample predictability of book signals
python scripts/13_predictability.py                  # IC in/out-of-sample, sign accuracy, edge vs cost

# Task 7 - cross-zonal gated spread strategy
python scripts/14_cross_zonal_strategy.py            # gated vs ungated, OOS net PnL, gate-skill t-stat
```

`2026-05-24` is flagged degraded (per `condition.json`) and excluded from
everything. Weekend and holiday gaps in the data are normal, not a bug.
Spread, OFI, and roll figures skip themselves with a printed reason if their
inputs are missing rather than throwing.

First thing worth checking after step 07 is `crossed_frac` in
`orderbook_summary.csv`. Close to zero means the reconstruction is sound;
anything non-trivial points to a reconstruction bug, not something actually
happening in the market.

---

## Key correctness decisions

A few things that took real debugging to get right, documented here so they
don't get "fixed" back into bugs later.

The book is only ever maintained from A/C/M/R events. Trade and Fill (T/F)
events get routed to a separate trade stream instead. On CME Globex, an
execution already shows up as Modifies that shrink the resting order plus a
final Cancel, so applying T/F on top would double-count the same fill. This
is verified against Databento's own order-lifecycle documentation.

Events are sorted by `(ts_event, sequence)`, not file order. Nanosecond-level
ties between events are common, and file order doesn't reliably match
matching-engine order. Using CME's own `sequence` field as the tiebreaker was
what actually fixed cancels going orphan and phantom liquidity leaking into
the book: crossed fraction dropped from about 0.69 to about 0.0005 once this
was in place. The trace is in `docs/VALIDATION.md`.

Order identity is `(order_id, side)`, not just `order_id` on its own, since
order IDs recur across sides.

Spreads on NG are tick-discrete at $0.001. The roughly 0.05% of samples that
come out crossed are excluded from the spread figures and reported as a
number, not quietly dropped.

---

## Coupling prototype and signal research (Tasks 5-7)

These three tasks push the toolchain toward the actual thesis mechanism,
prototyped on two linked natural-gas maturities (NGN26, NGQ26) standing in
for two coupled power books. They're method demonstrations on a gas proxy.
None of it is an electricity result.

**Coupling prototype.** A rolling return correlation between the two
contracts gives something like a coupling-state series: it averages around
0.86, with sharp drops toward zero during what look like decoupling
episodes, and recoveries afterward. Lead-lag comes out contemporaneous at
10-second resolution, and spread co-movement is weak, around 0.03 on
average. Everything here runs on returns rather than levels, to avoid
picking up spurious trend correlation, and the gate/correlation calculations
are causal throughout.

**Out-of-sample predictability.** Strict time split between a build period
and a held-out test period, transaction costs included. Book imbalance and
microprice both carry genuine out-of-sample predictive information, with an
IC around 0.10 at 10 seconds that survives into the held-out period and
decays with horizon as you'd expect. OFI, on the other hand, is
contemporaneous and not predictive. The per-trade edge on the features that
do work comes out to about a tenth of the spread cost, so this is real
information without being tradable alpha on a liquid market.

**Cross-zonal strategy.** Mean-reversion on the spread between the two
contracts, gated by the coupling state, tested out-of-sample net of cost. It
isn't tradable on gas. A gate-skill diagnostic, comparing kept-versus-removed
per-bar PnL, comes out at t ≈ -2.4, meaning the coupling gate is actually
selecting the worse periods: the divergences worth trading show up when
coupling weakens, not when it holds. That's suggestive rather than robust
(one pair, one month of data), but it's economically sensible, it inverts
the naive "only trade when coupled" assumption, and it directly shapes how
the XBID version of this should be designed.

The honest read on all this: the liquid gas market is efficient right up to
the cost barrier. The open question is whether XBID's wider spreads and real
decoupling produce enough structure to clear that barrier where gas can't.

This whole section is a validation scaffold, not a findings chapter.
Reproducing known stylized facts on Henry Hub gas shows the toolchain works;
it isn't a novel result on its own. Gas data can't say anything about
France-Germany coupling, per-delivery-period products, or cross-border
transmission effects specifically. That needs actual XBID order-book data
plus cross-zonal capacity data for ground-truth decoupling labels (available
publicly through JAO or ENTSO-E Transparency).

The 1-second sampling used for OFI here is a fairly mild approximation on a
deep gas book. On thin XBID delivery products close to gate closure it won't
be, and event-level OFI will be needed instead. Running the NG analysis at
both resolutions was partly about quantifying exactly this gap, so the
electricity work starts with realistic expectations rather than finding it
out the hard way.

## Open question that gates the thesis

Need to confirm the XBID/EPEX feed is genuinely order-level, with persistent
order IDs and an explicit add/modify/cancel lifecycle, rather than a flat log
or pre-aggregated depth snapshot. The whole reconstruction engine, and
especially the `(ts_event, sequence)` ordering fix, assumes that lifecycle
structure exists. If the real feed turns out to look different, the
architecture should absorb it fine (a snapshot-style adapter can still
produce the same `L2Book`), but the validation work would need to be redone
against whatever the real shape turns out to be.
