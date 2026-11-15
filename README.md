# acme-rewards-data

A generator for a **fully synthetic** loyalty-programme dataset ("Acme Rewards"), with planted data problems, so analytics-engineering work (dbt tests, KPI layers, dashboards) has something realistic to find and fix.

> **All data is invented.** No real company, customer, partner or programme is described. Brands and towns are made up, names come from a fake-name list, emails use the reserved `@example.test` domain, and there are no phone numbers.

## Run it

```bash
uv sync
make gen      # about 5 s: out/bronze (Parquet + CSV), out/truth, out/sample
make check    # keys, row counts, defect counts, truth.json, privacy, planted insights
make qa       # ruff + pytest + check
make scan     # denylist grep of repo and output (list kept outside the repo)
```

The same seed and config give byte-identical files (`tests/test_generator.py` asserts it). Everything is set in `config.yaml` (seed `20261113`, history 2026-04-27 to 2026-11-01).

## What you get

| Path | Contents |
|---|---|
| `out/bronze/parquet/`, `out/bronze/csv/` | 11 raw tables, deliberately a little messy (timestamps and amounts are text) |
| `out/truth/truth.json` | KPIs and planted insights computed from the clean data, before defects |
| `out/truth/defects_manifest.csv` | `defect_id, table, key` for every injected row |
| `out/sample/` | first 200 rows of each table (small enough to commit) |

**Tables:** `customers` (accounts), `partners` (14 brands, 5 categories), `products`, `orders` (one row per exported order, `source_row_id` is the export key), `order_items`, `points_ledger` (earn, redeem, expire, adjust; 1 point = 0.01 USD), `rewards`, `redemptions`, `campaigns` (18), `campaign_sends` (one row per message; 10% holdout rows have no `sent_ts`; `converted_order_id` = completed order within 7 days), `events` (app and order events; `event_id` follows arrival order).

**Defects** (each logged in the manifest; `make check` proves a one-line query finds exactly those rows): D01 duplicate orders, D02 orphan order items, D03 guest orders without a customer, D04 zero or negative amounts, D05 earn entries without an order and completed orders without an earn entry, D06 duplicate customers by email case or spacing, D07 mixed timestamp formats shifted +7 h, D08 events arriving up to 3 days late, D09 a 2-day Android gap, D10 test accounts with orders, D11 redemptions above the balance, D12 one partner's amounts with thousands separators.

**Planted story** (see `truth.json`): paid_social sign-ups convert worst to a first order. The June 2026 cohort (a paid-social burst) has the weakest retention. Win-back campaigns lift 7-day conversion by about 18 points, promos by about 8, and the one broadcast does nothing.

## Scale

About 42,000 accounts (45% joined before the window, most of them lapsed), giving about 90k orders, 600k events and 246k campaign sends, all within 2% of the targets. The spec's earlier default of 12,000 accounts cannot reach those targets with its own order rates (at most about 69k orders, and fewer than 250k possible sends), so the account count was calibrated instead. Output is about 108 MB.

## Licence

Code: MIT. Generated data: CC0. (Draft defaults, see `LICENSE`.)
