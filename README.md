# acme-rewards-data

A generator for a **fully synthetic** loyalty-program dataset ("Acme Rewards"), with planted data problems, so analytics-engineering work (dbt tests, KPI layers, dashboards) has something realistic to find and fix.

> **All data is invented.** No real company, customer, partner or program is described. Emails use the reserved `@example.test` domain.

**Status: skeleton. The generator is not built yet.**

## Run it

```bash
uv sync
make gen      # writes out/bronze (Parquet + CSV), out/truth, defects_manifest.csv
make check    # keys, row counts, defect counts
```

Same seed and config give identical output. Everything is set in `config.yaml`.

## What you get

- 11 raw tables: customers, partners, products, orders, order_items, points_ledger, rewards, redemptions, campaigns, campaign_sends, events.
- About 12,000 customers over 26 weeks, roughly 90k orders and 600k events (before defects).
- 12 injected defects (duplicates, orphans, bad timestamps, test accounts and more), each logged in `defects_manifest.csv` so a test can be proven to catch exactly the injected rows.
- `out/truth/truth.json`: headline numbers computed from the clean data, for checking later work.
- A 10% campaign holdout, so uplift can be measured honestly.

## Licence

Code: MIT. Generated data: CC0. (Draft defaults, see `LICENSE`.)
