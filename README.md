# Electricity Market Microstructure — empirical scaffold

This repository is the first empirical scaffold for a thesis on European intraday
electricity market microstructure and cross-border order-book coupling.

The current data is not XBID electricity data. It is Databento CME/NYMEX Natural
Gas futures data, used as a temporary proxy to build and test the research
pipeline. There are two layers: a `trades` dataset (executed transactions only)
and an `mbo` Market-By-Order dataset (the full Level-3 order book of every order
add, cancel, modify, and trade).

The trades layer supports OHLCV bars, VWAP, volume profiles, aggressor flow, roll
analysis, and return/volatility stylized facts. The MBO layer additionally
supports full order-book reconstruction, quoted spreads, depth, microprice,
order-flow imbalance, queue dynamics, and the classical order-book stylized-facts
checklist.

Even with the MBO order book, this Natural Gas data cannot answer questions about
France-Germany electricity market coupling, per-delivery-period instruments, or
cross-border transmission-capacity effects. Those require future XBID order-book
data.

The purpose of this first task is to build the reusable data engineering,
order-book reconstruction, and microstructure analysis layer, designed so XBID
data can later be added as another data adapter.

---

## Status

| Task | Layer | State |
|------|-------|-------|
| 1 | Trades (Dataset A) ingestion, bars, trade metrics, figures | **Built & tested** |
| 2 | MBO (Dataset B) order-book reconstruction & metrics | **Built & tested** |
| 3+ | Stylized-facts checklist, OFI study, XBID adapters, coupling proxies, forecasting | Not started |

## Task 2 design notes (order-book layer)

Book maintenance uses **A/C/M/R only**; T/F are routed to a separate trade
stream. On CME Globex an execution is expressed as Modify events walking the
resting order's size down plus a final Cancel, so the size reduction is already
in A/C/M — applying T/F too would double-count. (Verified against Databento's
order-lifecycle documentation.)

The transfer contract is `orderbook/book.py::L2Book`. Reconstruction produces it;
`book_metrics` consumes only it; a future XBID adapter (reconstructed *or*
snapshot-parsed) must produce the same object. The Databento MBO parser does not
transfer — the `L2Book` and the metrics do.

**Reconstruction-quality check:** `orderbook_summary.csv` reports `crossed_frac`,
the fraction of samples where best bid ≥ best ask. On a correctly reconstructed
venue book this is ≈ 0. A non-trivial value signals a reconstruction error
(missed cancels, sequencing, orphan handling) — not a market fact. Check it
first on any new data.

## Architecture

```
src/market_microstructure/
  config.py                 # YAML config + repo-root resolution (no absolute paths)
  data/                     # source-specific adapters -> standardized schema
    databento_ng_trades.py  # Dataset A (built)
  features/                 # source-agnostic: bars.py, trade_metrics.py
  analysis/                 # roll_analysis.py
  visualization/plots.py    # graceful-skip figures
  orderbook/                # Task 2, deferred
```

The boundary that matters: adapters in `data/` emit a **standardized trades
schema**; everything downstream depends only on that schema, never on Databento.
An XBID adapter slots in here without touching `features/` or `visualization/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # makes `market_microstructure` importable
```

Place the Databento job folders under `data/raw/` (git-ignored), e.g.
`data/raw/GLBX-20260615-HYWVBSEY4J/`. Optionally pin the folder names in
`config/config.yaml`; otherwise any `GLBX-*` folder is auto-discovered.

## Run — Task 1 (trades)

```bash
python scripts/01_ingest_databento_ng_trades.py   # -> data/processed/ng_trades.parquet
python scripts/02_build_bars.py                    # -> data/processed/ng_bars_1min.parquet
python scripts/03_compute_trade_metrics.py         # -> reports/tables/*.csv
python scripts/04_make_trade_figures.py            # -> reports/figures/*.png
```

`2026-05-24` is flagged degraded (per `condition.json`) and excluded from bars,
metrics, and figures. Weekend/holiday gaps are normal. Figures that cannot be
produced (missing symbols/columns) are skipped with a printed reason.

## Run — Task 2 (order book / MBO)

```bash
python scripts/05_ingest_databento_ng_mbo.py    # -> data/processed/ng_mbo_events/*.parquet
python scripts/06_reconstruct_orderbook.py       # -> data/processed/ng_orderbook_top.parquet
python scripts/07_compute_orderbook_metrics.py   # -> reports/tables/orderbook_summary.csv
python scripts/08_make_orderbook_figures.py       # -> reports/figures/{spread,depth,ofi,events}.png
```

MBO files are read in bounded-memory chunks (`zstandard`). Pin `mbo_folder` in
`config/config.yaml` or let `GLBX-*` auto-discovery find it. Sampling frequency
and depth levels are set under `orderbook:` in the config.

## Test

```bash
pytest -q
```

## Data notes

NG futures: contract size 10,000 MMBtu, tick 0.001 USD. All timestamps UTC;
`America/New_York` used for trading-hours views. `side` in trades is the
**aggressor** (B = buy-initiated, A = sell-initiated, N = unknown).

## Research framing (do not overclaim)

- **Current scaffold:** trade- and (later) book-based analysis on NG futures — a
  *validation* of the toolchain, not a findings chapter. Stylized facts on Henry
  Hub NG are already well documented; the value here is that the pipeline
  reproduces them correctly.
- **Final thesis target:** XBID France–Germany electricity order-book coupling.
  The NG order book validates the toolchain; it does **not** answer the coupling
  question.
