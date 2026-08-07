# Electricity Market Microstructure

This is the code behind an MSc thesis on European intraday electricity market
microstructure and cross-border order-book coupling (France-Germany, the
XBID/SIDC continuous market). It's an early-stage empirical scaffold, not a
finished results repo.

**Data status, read this first.** The order-book side of this repo still
isn't XBID electricity data. What's here for order-book work is Databento
CME/NYMEX Natural Gas futures data, used as a stand-in while the real
order-book data gets sorted out. Gas is a single-venue, price-time-priority
continuous limit order book, so it's the same underlying machinery as an
XBID book, which makes it a reasonable place to build and test
reconstruction and microstructure code before pointing it at electricity.

Real electricity data does appear elsewhere in the repo, on the label side.
Day-ahead prices for France and Germany-Luxembourg, pulled from the ENTSO-E
Transparency API, are used to build ground-truth coupling labels (see Task
8 below). That's price data, not an order book, so it tells you when the
two zones were coupled or not, but it can't stand in for the order-book
work gas is doing. The XBID order book itself is still the piece that's
missing, and getting it is what gates the rest of the thesis.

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
| Task 8 | Electricity coupling labels: FR/DE_LU day-ahead price divergence (ENTSO-E) | Built, tested, validated on real data |
| Task 9 | Synthetic decoupling detection: causal cross-zone features, logistic baseline, known ground truth | Built and tested |
| Task 10 | Backtest harness: walk-forward, realistic costs, in-sample tuned position rule | Built and tested |
| Extension | Analysis toolkit for real order books: quality tiers, replacement-event impact, stability testing, product-aligned walk-forward, executable backtest | Built and tested, awaiting XBID data |
| Next | XBID France-Germany order-book adapter | Not started |

Tasks 1-4 run on about a month of real Henry Hub NG data (2026-05-14 to
2026-06-12 for trades, MBO through 2026-06-14). Full detail and what these
results actually demonstrate is in [docs/VALIDATION.md](docs/VALIDATION.md).

A few of the headline numbers:

- Order-book reconstruction checks out: the crossed-book fraction is at most
  0.00052 across all 151 contracts, with a median of exactly zero and 0.00007
  pooled over all sampled states. A real book should almost never have the best
  bid sitting at or above the best ask. These are counted on 1-second sampled
  states with opening-snapshot replay excluded; counted per event and including
  snapshot replay the figures are roughly four times larger, so the basis
  matters when comparing against other work.
- The liquidity term structure of the NG curve comes through as expected: the
  front-month spread sits at one tick ($0.001) and widens monotonically out
  to the deferred contracts.
- OFI turns out to be contemporaneous rather than predictive. Correlation
  with the same-minute return is about 0.62 over 30k minutes, but drops to
  about zero (-0.01) against next-minute returns, which is what you'd
  expect in a reasonably efficient market. An earlier version of this
  README reported 0.20 for the contemporaneous figure; that came from a
  sign error in the ask-side branches of the OFI recursion, which
  attenuated the correlation. Fixed in commit 9f0d069, with tests
  pinning each branch to its economic sign.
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
  data/                       # source-specific adapters -> standardized schema
    databento_ng_trades.py    #   Dataset A: DBN trades
    databento_ng_mbo.py       #   Dataset B: chunked .mbo.csv.zst reader
    entsoe_labels.py          #   FR/DE_LU day-ahead prices -> coupling labels
  orderbook/                  # vendor-agnostic order-book core
    book.py                   #   L2Book: the transfer contract (bids/asks, mid, microprice, depth)
    reconstruction.py         #   L3 (A/C/M/R) -> L2 reconstruction engine
    book_metrics.py           #   spread, microprice imbalance, OFI, gate-closure widening
    quality.py                #   reconstruction quality tiers + crossed/one-sided cause diagnosis
    replacement_events.py     #   order-replacement extraction and classification
    trade_impact.py           #   event-level trade impact
  features/                   # vendor-agnostic trade features
    bars.py                   #   OHLCV + VWAP + realized vol
    trade_metrics.py          #   daily summaries, aggressor flow, intraday curve
  analysis/
    roll_analysis.py          #   contract-roll detection
    coupling.py                #   rolling correlation, lead-lag, spread co-movement
    predictability.py          #   out-of-sample IC, directional accuracy, cost-adjusted edge
    cross_zonal.py             #   gated spread-reversion strategy + gate-skill diagnostic
    coupling_features.py       #   five causal cross-zone features
    two_zone_sim.py            #   synthetic two-zone market with a known coupling process
    decoupling_model.py        #   logistic detection baseline
    backtest_harness.py        #   walk-forward backtest with realistic costs
    reconciliation.py          #   manifest-vs-results diff
    replacement_impact.py      #   abnormal impact net of contract/time-to-delivery drift
    tiered_results.py          #   headline stats repeated per quality tier
    replacement_stability.py   #   stability of the replacement effect across cuts
    product_walk_forward.py    #   walk-forward across delivery dates of the same product
    feature_comparison.py      #   baseline vs replacement-derived features, out of sample
    executable_backtest.py     #   book-walking, latency, fees, capacity, recommendation
  visualization/plots.py      # trade-layer figures (graceful skips)

scripts/                     # the runnable pipeline (numbered 01-25)
tests/                       # pytest, 147 tests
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
pytest -q                 # 147 tests should pass
```

Drop the Databento job folders under `data/raw/` (git-ignored), for example
`data/raw/GLBX-20260615-HYWVBSEY4J/` for trades and
`data/raw/GLBX-20260615-Q7BAQBCKCF/` for MBO. These get auto-discovered by
the `GLBX-*` prefix, or you can pin them explicitly in `config/config.yaml`.
Building the electricity labels (Task 8) needs a free ENTSO-E Transparency
API token, set as `ENTSOE_API_KEY` in the environment.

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

# Task 8 - electricity coupling labels (FR/DE_LU day-ahead price divergence)
python scripts/15_build_coupling_labels.py <start_date> <end_date>   # needs ENTSOE_API_KEY

# Task 9 - synthetic decoupling detection (known ground truth)
python scripts/16_detect_decoupling_synthetic.py     # -> reports/tables/decoupling_detector_synthetic.csv

# Task 10 - backtest harness (synthetic, walk-forward, realistic costs)
python scripts/17_backtest_synthetic.py              # untuned vs tuned vs benchmark
python scripts/18_backtest_grid_oos.py               # in-sample grid, single held-out OOS readout
```

Scripts 19 through 25 are the analysis toolkit built ahead of real XBID data
(quality tiers, replacement-event impact, stability testing, product-aligned
walk-forward, and the executable backtest). Each one takes real order-book
files as input, in formats documented in the script's own docstring, so
there isn't anything to reproduce against what's committed here yet.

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
plus cross-zonal capacity data for ground-truth decoupling labels.

The 1-second sampling used for OFI here is a fairly mild approximation on a
deep gas book. On thin XBID delivery products close to gate closure it won't
be, and event-level OFI will be needed instead. Running the NG analysis at
both resolutions was partly about quantifying exactly this gap, so the
electricity work starts with realistic expectations rather than finding it
out the hard way.

---

## Electricity coupling labels (Task 8)

This is where real electricity data enters the repo, though as day-ahead
prices rather than an order book. FR and DE_LU day-ahead prices come from
the ENTSO-E Transparency API, covering a full year from 2025-07-07 to
2026-07-07.

The original plan was a capacity-based label: decoupled when interconnector
flow saturates the available transfer capacity. That plan didn't survive
contact with how the border actually works. FR/DE_LU sits in the Core
flow-based coupling region, so no day-ahead net transfer capacity is
published for it, and the capacity-based label simply can't be built from
public data. The label used instead is price divergence: decoupled when the
day-ahead price difference between the two zones exceeds 1 EUR/MWh.

Over the year that gives 84% of intervals decoupled, 1,175 distinct
decoupling episodes, and a mean absolute price gap of about 37 EUR/MWh
during decoupled periods. That 84% figure is fairly stable across
alternative threshold choices, from around 90% at a 0.01 EUR cutoff down to
around 72% at a 5 EUR cutoff, so it isn't an artifact of picking exactly 1
EUR/MWh. It's also high enough to matter methodologically: any classifier
trained against these labels needs to report AUC rather than raw accuracy,
since a model that always guesses "decoupled" would already be right 84% of
the time.

One data-quality note: ENTSO-E moved from hourly to 15-minute settlement
periods partway through 2025, so this series mixes both resolutions rather
than being a clean year of hourly observations. That's handled in the label
construction, but worth knowing before treating the interval count as a
simple hour count.

---

## Synthetic decoupling detection and backtest harness (Tasks 9-10)

Before pointing detection code at real labels, it's worth checking the
machinery works when the answer is already known. `two_zone_sim.py`
generates a synthetic two-zone market with a coupling process built in by
construction. `coupling_features.py` computes five causal cross-zone
features from it. A logistic-regression baseline (its own IRLS
implementation, no extra dependency) is trained on a time-ordered split and
evaluated once, held out. On a synthetic run with about 14% of the test
period decoupled, out-of-sample AUC comes out at 0.968 and accuracy at
0.949. That's the detection machinery working correctly on a problem where
the truth is known by construction. It is not an electricity finding.

The backtest harness pushes the same question further: does detecting the
state translate into anything tradable, net of realistic cost? A first
pass, with a position rule that flips direction on every crossing of the
model's 50% threshold and holds no minimum period, produces an
out-of-sample Sharpe around -47, mostly because turnover eats the edge (the
cost paid was roughly six times the gross PnL). Adding two knobs, a
confidence band around the 50% threshold and a minimum holding period, and
choosing their values on an in-sample slice before a single held-out
evaluation, brings that up to an out-of-sample Sharpe of about 16 with a
profit factor of 1.22, on 38 turnovers. Same signal, same cost model, only
the position rule changed.

This is still a synthetic world and a single random seed, so it validates
that the harness and the tuning procedure behave correctly. It does not say
anything about whether the same approach would hold up on a real book.

---

## Analysis toolkit for real order-book data

A set of modules built ahead of the XBID data itself, so that once a real
order book is available the analysis can start immediately rather than
being designed from scratch. This covers grading reconstruction quality
into good, usable, and rejected tiers instead of an all-or-nothing pass/fail
flag, and diagnosing why a book went crossed or one-sided rather than just
reporting that it did. It covers reconciling an intended contract manifest
against whatever a pipeline actually produced. It covers extracting every
order-replacement event along with its surrounding book context,
classifying it, and measuring its price impact net of generic drift within
the same contract and time window. It covers testing whether that impact
holds up when the data is sliced by product, time of day, size, volatility,
and distance from the best quote, rather than trusting one pooled number.
It covers fitting models on earlier delivery dates of the same recurring
product and evaluating on later ones, instead of treating every contract as
an isolated fit. And it covers a backtest that charges book-walking cost,
latency, fees, and a capacity constraint, ending in a plain-language
recommendation rather than just a Sharpe ratio.

All of it is built and tested against constructed data. None of it has been
run against a real order book yet, since XBID access is still the open
item below.

---

## Open question that gates the thesis

Need to confirm the XBID/EPEX feed is genuinely order-level, with persistent
order IDs and an explicit add/modify/cancel lifecycle, rather than a flat log
or pre-aggregated depth snapshot. The whole reconstruction engine, and
especially the `(ts_event, sequence)` ordering fix, assumes that lifecycle
structure exists. If the real feed turns out to look different, the
architecture should absorb it fine (a snapshot-style adapter can still
produce the same `L2Book`), but the validation work would need to be redone
against whatever the real shape turns out to be.
