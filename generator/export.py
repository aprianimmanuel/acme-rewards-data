"""Write bronze tables (Parquet + CSV), samples, the defect manifest and truth.json."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from generator.truth import dumps

STR, INT, FLT, BOOL = pa.string(), pa.int64(), pa.float64(), pa.bool_()

SCHEMAS = {
    "customers": [
        ("customer_id", INT),
        ("signup_ts", STR),
        ("email", STR),
        ("full_name", STR),
        ("birth_year", INT),
        ("city", STR),
        ("signup_channel", STR),
        ("first_partner_id", INT),
        ("consent_marketing", BOOL),
        ("is_test", BOOL),
    ],
    "partners": [
        ("partner_id", INT),
        ("partner_name", STR),
        ("category", STR),
        ("city", STR),
        ("joined_date", STR),
        ("earn_rate_pct", FLT),
        ("is_active", BOOL),
    ],
    "products": [
        ("product_id", INT),
        ("partner_id", INT),
        ("product_name", STR),
        ("category", STR),
        ("list_price", FLT),
        ("unit_cost", FLT),
    ],
    "orders": [
        ("source_row_id", INT),
        ("order_id", STR),
        ("customer_id", INT),
        ("partner_id", INT),
        ("order_ts", STR),
        ("status", STR),
        ("gross_amount", STR),
        ("channel", STR),
        ("payment_method", STR),
    ],
    "order_items": [
        ("order_item_id", INT),
        ("order_id", STR),
        ("product_id", INT),
        ("qty", INT),
        ("unit_price", FLT),
    ],
    "points_ledger": [
        ("ledger_id", INT),
        ("customer_id", INT),
        ("order_id", STR),
        ("entry_type", STR),
        ("points", INT),
        ("entry_ts", STR),
        ("expires_at", STR),
    ],
    "rewards": [
        ("reward_id", INT),
        ("reward_name", STR),
        ("points_cost", INT),
        ("partner_id", INT),
        ("is_active", BOOL),
    ],
    "redemptions": [
        ("redemption_id", INT),
        ("customer_id", INT),
        ("reward_id", INT),
        ("redeemed_ts", STR),
        ("points_spent", INT),
        ("status", STR),
    ],
    "campaigns": [
        ("campaign_id", INT),
        ("campaign_name", STR),
        ("channel", STR),
        ("objective", STR),
        ("audience_rule", STR),
        ("start_date", STR),
        ("end_date", STR),
        ("budget_amount", FLT),
    ],
    "campaign_sends": [
        ("send_id", INT),
        ("campaign_id", INT),
        ("customer_id", INT),
        ("is_holdout", BOOL),
        ("sent_ts", STR),
        ("delivered", BOOL),
        ("opened_ts", STR),
        ("clicked_ts", STR),
        ("converted_order_id", STR),
    ],
    "events": [
        ("event_id", INT),
        ("customer_id", INT),
        ("event_ts", STR),
        ("event_type", STR),
        ("session_id", STR),
        ("device", STR),
        ("properties_json", STR),
    ],
}


def to_arrow(name: str, df: pd.DataFrame) -> pa.Table:
    fields = SCHEMAS[name]
    cols = [c for c, _ in fields]
    if list(df.columns) != cols:
        raise ValueError(f"{name}: columns {list(df.columns)} != schema {cols}")
    arrays = []
    for col, typ in fields:
        s = df[col]
        if typ == STR:
            arrays.append(pa.array(s.astype(object).to_numpy(), type=STR, from_pandas=True))
        else:
            arrays.append(pa.array(s, type=typ, from_pandas=True))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def write_all(
    out_dir: Path, bronze: dict, manifest: pd.DataFrame, truth: dict, cfg: dict
) -> dict[str, int]:
    out_dir = Path(out_dir)
    bronze_dir, truth_dir, sample_dir = out_dir / "bronze", out_dir / "truth", out_dir / "sample"
    for d in (bronze_dir, truth_dir):
        if d.exists():
            shutil.rmtree(d)
    (bronze_dir / "parquet").mkdir(parents=True)
    (bronze_dir / "csv").mkdir(parents=True)
    truth_dir.mkdir(parents=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    formats = cfg["output"]["formats"]
    n_sample = int(cfg["output"]["sample_rows"])
    csv_opts = pacsv.WriteOptions(include_header=True, quoting_style="needed")
    counts = {}
    for name in SCHEMAS:
        table = to_arrow(name, bronze[name])
        counts[name] = table.num_rows
        if "parquet" in formats:
            pq.write_table(table, bronze_dir / "parquet" / f"{name}.parquet", compression="zstd")
        if "csv" in formats:
            pacsv.write_csv(table, bronze_dir / "csv" / f"{name}.csv", write_options=csv_opts)
        pacsv.write_csv(
            table.slice(0, n_sample), sample_dir / f"{name}.csv", write_options=csv_opts
        )

    manifest.to_csv(truth_dir / "defects_manifest.csv", index=False, lineterminator="\n")
    (truth_dir / "truth.json").write_text(dumps(truth), encoding="utf-8")
    return counts
