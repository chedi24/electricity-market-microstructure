# Electricity Market Microstructure — empirical scaffold

This repository is the first empirical scaffold for an MSc thesis on **European
intraday electricity market microstructure and cross-border order-book coupling**
(France–Germany, XBID / SIDC continuous market).

> **Data status — read first.** The data in this repository is **not** XBID
> electricity data. It is Databento CME/NYMEX **Natural Gas futures** data, used
> as a temporary proxy to **build and validate the research pipeline**. Natural
> gas is a single-venue, price-time-priority continuous limit order book — the
> same *machinery* as an XBID order book — which makes it the right place to
> build and test order-book reconstruction and microstructure metrics before
> pointing the same code at electricity data. It cannot answer the electricity
> coupling question itself (see *Scope and honest limits* below).

The purpose of this first stage is to build a **reusable, validated** data
engineering + order-book reconstruction + microstructure analysis layer, designed
so XBID order-book data can later be added as just another data adapter.

---

## What has been done (status)

| Stage | Layer | State |
|-------|-------|-------|
| Task 1 | Trades (Dataset A): ingestion, OHLCV bars, trade metrics, figures | **Built, tested, validated on real data** |
| Task 2 | MBO (Dataset B): L3→L2 reconstruction, book metrics, figures | **Built, tested, validated on real data** |
| Task 3 | Stylized-facts checklist (SF1–SF6: returns + order flow) | **Built & tested** |
| Task 4 | Market impact: marginal impact vs size, response function (event-level) | **Built, tested, validated on real data** |
| Task 5 | Coupling prototype: rolling correlation, lead-lag, spread co-movement (linked-contract analogue) | **Built & tested** |
| Task 6 | Predictability: out-of-sample test of book signals vs forward returns, with costs | **Built & tested** |
| Task 7 | Cross-zonal strategy: gated spread reversion + gate-skill diagnostic | **Built & tested** |
| Task 8 | ENTSO-E FR-DE coupling labels + decoupling detector, validated on a synthetic two-zone world with known ground truth | **Built & tested** |
| Next | XBID France–Germany order-book adapter; run the Task 8 detector against real ENTSO-E labels and real books | Not started |

Both layers run on ~1 month of real Henry Hub NG data (2026-05-14 → 2026-06-12
trades; MBO through 2026-06-14). See **[docs/VALIDATION.md](docs/VALIDATION.md)**
for the empirical results and what they demonstrate.

**Headline validation results** (full detail in `docs/VALIDATION.md`):
- Order-book reconstruction is correct: **crossed-book fraction ≈ 0.0005** across
  all 151 contracts (best bid ≥ best ask should ~never happen on a real book).
- Reproduces the **liquidity term structure** of the NG curve: front-month spread
  = 1 tick ($0.001), widening monotonically to deferred contracts.
- OFI is **contemporaneous, not predictive**: corr(OFI, same-minute return) ≈ 0.20
  over 30k minutes; corr with *next*-minute return ≈ 0.01 — the expected
  efficient-market result.
- **Market impact follows the square-root law**: event-level marginal impact has
  exponent **λ ≈ 0.50** (765k NGN26 trades); impact is permanent-to-reinforcing
  over 1s; 58% of individual trades move the mid by zero (deep-book baseline).
  Note: 1-second-sampled impact smears to ~0 — event-level mid extraction is
  required to recover the law, a resolution lesson that transfers directly to
  thin XBID products.
- The decoupling detector recovers a **known** synthetic coupling state
  out-of-sample: **AUC ≈ 0.97**, accuracy ≈ 0.95 (30k-step two-zone world, 25%
  held out), with coefficient signs matching the mechanism (price gap widens
  and depth diverges when decoupled). This proves the feature+model pipeline
  before it is pointed at real ENTSO-E labels and real XBID books.

---

## Architecture

The design separates a vendor-specific ingestion boundary from a vendor-agnostic
core, so an XBID adapter slots in without touching features or plotting.

```
src/market_microstructure/
  config.py                  # YAML config + repo-root resolution (no absolute paths)
  data/                      # SOURCE-SPECIFIC adapters -> standardized schema
    databento_ng_trades.py   #   Dataset A: DBN trades
    databento_ng_mbo.py      #   Dataset B: chunked .mbo.csv.zst reader
    entsoe_labels.py         #   FR-DE flow/NTC -> hourly coupled/decoupled ground truth
  orderbook/                 # VENDOR-AGNOSTIC order-book core
    book.py                  #   L2Book: the transfer contract (bids/asks, mid, microprice, depth)
    reconstruction.py        #   L3 (A/C/M/R) -> L2 reconstruction engine
    book_metrics.py          #   spread, microprice imbalance, OFI, event rates, summary
  features/                  # VENDOR-AGNOSTIC trade features
    bars.py                  #   OHLCV + VWAP + realized vol
    trade_metrics.py         #   daily summaries, aggressor flow, intraday curve
  analysis/
    roll_analysis.py         #   contract-roll detection
    coupling_features.py     #   causal cross-zone features: ret_corr, price gap, gap vol, depth ratio, vol ratio
    decoupling_model.py      #   logistic detector (numpy IRLS), time-split, AUC/accuracy
    two_zone_sim.py          #   synthetic two-zone market with a KNOWN coupling process (validates the detector)
  visualization/plots.py     # trade-layer figures (graceful skips)

scripts/                     # the runnable pipeline (numbered 01–16)
tests/                       # pytest; reconstruction has synthetic A/C/M/R/T cases
config/config.yaml           # data paths, degraded dates, sampling freq, filters
data/  reports/              # git-ignored; data stays local, outputs regenerated
docs/VALIDATION.md           # results and what they demonstrate
```

**The transfer contract is `orderbook/book.py::L2Book`.** Reconstruction produces
it; `book_metrics` consumes only it. A future XBID adapter — whether it
reconstructs from order events or parses snapshots — must produce the same
`L2Book`, and every metric then works unchanged. The Databento *parser* does not
transfer to XBID (EPEX/M7 format differs); the `L2Book` and metrics do.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                       # makes `market_microstructure` importable
pytest -q                              # 57 tests should pass
```

Place the Databento job folders under `data/raw/` (git-ignored), e.g.
`data/raw/GLBX-20260615-HYWVBSEY4J/` (trades) and
`data/raw/GLBX-20260615-Q7BAQBCKCF/` (MBO). Folders are auto-discovered
(`GLBX-*`) or can be pinned in `config/config.yaml`.

## Reproduce

```bash
# Task 1 — trades
python scripts/01_ingest_databento_ng_trades.py   # -> data/processed/ng_trades.parquet
python scripts/02_build_bars.py                    # -> data/processed/ng_bars_1min.parquet
python scripts/03_compute_trade_metrics.py         # -> reports/tables/*.csv
python scripts/04_make_trade_figures.py            # -> reports/figures/*.png

# Task 2 — order book (MBO). Step 05 is minutes-long: multi-GB/day, chunked.
python scripts/05_ingest_databento_ng_mbo.py       # -> data/processed/ng_mbo_events/*.parquet
python scripts/06_reconstruct_orderbook.py          # -> data/processed/ng_orderbook_top.parquet
python scripts/07_compute_orderbook_metrics.py      # -> reports/tables/orderbook_summary.csv
python scripts/08_make_orderbook_figures.py          # -> reports/figures/*.png

# Task 3 — stylized-facts checklist
python scripts/09_stylized_facts.py                  # -> reports/figures/sf_*.png + stylized_facts_summary.csv

# Task 4 — market impact
python scripts/10_market_impact.py                   # 1s-sampled impact (response function R(tau))
python scripts/11_event_impact.py                    # event-level marginal impact vs size -> event_impact_vs_size.png

# Task 5 — coupling prototype (two linked contracts as a structural analogue)
python scripts/12_coupling_prototype.py              # rolling correlation, lead-lag, spread co-movement

# Task 6 — out-of-sample predictability of book signals
python scripts/13_predictability.py                  # IC in/out-of-sample, sign accuracy, edge vs cost

# Task 7 — cross-zonal gated spread strategy
python scripts/14_cross_zonal_strategy.py            # gated vs ungated, OOS net PnL, gate-skill t-stat

# Task 8 — ENTSO-E ground-truth coupling labels + decoupling detector
python scripts/15_build_coupling_labels.py           # needs ENTSOE_API_KEY; FR-DE hourly coupled/decoupled labels
python scripts/16_detect_decoupling_synthetic.py     # sim -> features -> detector, validated on KNOWN synthetic truth
```

`2026-05-24` is flagged degraded (per `condition.json`) and excluded. Weekend /
holiday gaps are normal. Spread/OFI/roll figures skip gracefully (with a printed
reason) if inputs are missing.

**First number to check after step 07:** `crossed_frac` in
`orderbook_summary.csv`. ≈ 0 means the reconstruction is sound; a non-trivial
value signals a reconstruction bug, not a market fact.

---

## Key correctness decisions (documented in code)

- **Book maintained from A/C/M/R only**; Trade/Fill (T/F) routed to a separate
  trade stream. On CME Globex an execution is already expressed as Modifies that
  reduce the resting order plus a final Cancel — applying T/F too would
  double-count. (Verified against Databento order-lifecycle docs.)
- **Events sorted by `(ts_event, sequence)`**, not file order. Nanosecond ties are
  common and file order is not always matching-engine order; using CME's
  `sequence` as tiebreaker was necessary to stop cancels orphaning and phantom
  liquidity leaking (crossed fraction fell from ~0.69 to ~0.0005). See
  `docs/VALIDATION.md` for the trace.
- **Order identity is `(order_id, side)`** — order_ids recur across sides.
- **Spreads are NG-tick-discrete** ($0.001); the ~0.05% crossed samples are
  excluded from spread figures and reported, not hidden.

---

## Coupling prototype and signal research (Tasks 5–8)

These extend the toolchain toward the thesis mechanism, prototyped on two linked
natural-gas maturities (NGN26, NGQ26) as a **structural analogue** of two coupled
power books. They are method demonstrations on a gas proxy, **not** electricity
results.

**Coupling prototype (Task 5).** A rolling return correlation between the two
contracts gives a *coupling-state series* — mean ≈ 0.86 with sharp drops toward
zero (decoupling episodes) and recoveries. Lead-lag is contemporaneous at 10s
resolution; spread co-movement is weak (mean ≈ 0.03). All on returns, not levels,
to avoid spurious trend correlation; the gate/correlation computations are causal.

**Out-of-sample predictability (Task 6).** Strict time-split (build vs held-out
test), transaction costs applied. Book **imbalance** and **microprice** carry
genuine out-of-sample predictive information — IC ≈ 0.10 at 10s, surviving the
held-out period and decaying with horizon. **OFI is contemporaneous, not
predictive.** But the per-trade edge is ≈ 1/10th of the spread cost: **real
information, not tradable alpha** on a liquid market.

**Cross-zonal strategy (Task 7).** Mean-reversion on the inter-contract spread,
gated by the coupling state, evaluated out-of-sample net of cost. Not tradable on
gas. A gate-skill diagnostic shows the coupling gate selected the **worse**
periods (kept-minus-removed per-bar PnL, t ≈ −2.4): tradable divergences occur
when coupling *weakens*. Suggestive, not robust (one pair, one month), but
economically sensible — it inverts the naive "trade only when coupled" assumption
and directly informs the XBID design.

The honest takeaway: the liquid-gas market is efficient to the cost barrier; the
open question is whether XBID's wider spreads and genuine decoupling create
structure that clears it.

**ENTSO-E labels and decoupling detector (Task 8).** Two pieces that move the
toolchain from a gas analogue toward the real electricity mechanism:

- `data/entsoe_labels.py` (script 15) turns FR<->DE_LU physical cross-border
  flows and day-ahead NTC (ENTSO-E Transparency, via `entsoe-py`) into an hourly
  **capacity-based** coupled/decoupled ground truth: decoupled when the
  interconnector is saturated (utilization ≥ 95%) in either direction. This is
  the working definition, not the only defensible one — the price-based
  alternative (day-ahead price divergence) can disagree with it, and comparing
  the two is itself thesis material. Requires a free ENTSO-E API token; not run
  in this repo yet (no token), but unit-tested end-to-end on synthetic
  flow/capacity series.
- `analysis/coupling_features.py` computes five **causal** (trailing-window
  only) cross-zone features from two book samples: return correlation,
  log-price gap, gap volatility, depth log-ratio, and volatility ratio — each
  tied to a specific decoupling mechanism (price divergence, liquidity leaving
  one zone, fragility asymmetry).
- `analysis/decoupling_model.py` is a deliberately simple supervised baseline
  (logistic regression via numpy IRLS, never-shuffled time split) that turns
  those features into a coupling-state probability.
- `analysis/two_zone_sim.py` (script 16) is the validation step: a synthetic
  two-zone market with a **known** Markov-switching coupling process, so the
  feature+model pipeline can be proven against ground truth before it ever
  touches real ENTSO-E labels or real XBID books. Result: **AUC ≈ 0.97**,
  accuracy ≈ 0.95 out-of-sample (30k steps, 25% held out), and the fitted
  coefficient signs match the mechanism — log-price gap and volatility ratio
  push toward *decoupled*, return correlation and relative depth push toward
  *coupled*.

The same `compute_features` + `detect` calls run unchanged on real inputs:
swap the simulator for two real zone frames and the label series from script
15. That swap — real ENTSO-E labels, real XBID books — is the next step, not
done here.

This is a **validation scaffold**, not a findings chapter. Reproducing known
stylized facts on Henry Hub NG demonstrates the toolchain is correct; it is not a
novel result. Natural gas data **cannot** address France–Germany coupling,
per-delivery-period instruments, or cross-border transmission-capacity effects —
those require XBID order-book data plus the cross-zonal capacity (ATC) data for
ground-truth decoupling labels. The label pipeline itself (script 15, `entsoe_labels.py`)
is built and unit-tested against ENTSO-E Transparency's flow/NTC data; it just
hasn't been run against a real API token or real XBID books yet.

The 1-second sampling used for OFI here is a mild approximation on a deep NG book;
on thin XBID delivery products near gate closure it will not be — event-level OFI
will be required there. The NG analysis quantifies exactly this behaviour so the
electricity work goes in with calibrated expectations.

## Open question (gates the thesis)

Confirm the XBID/EPEX feed is **order-level with persistent order IDs and explicit
add/modify/cancel lifecycle** (not a flat log or pre-aggregated depth). The entire
reconstruction engine — the `(ts_event, sequence)` ordering fix especially —
assumes that lifecycle structure. If the feed differs, the architecture absorbs it
(snapshot adapter → same `L2Book`), but the validation must be redone against the
real shape.
