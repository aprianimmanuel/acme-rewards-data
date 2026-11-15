"""Tests run on a small configuration (same model, fewer customers) to stay fast.

Section-2 row-count targets and the planted-insight thresholds are calibrated for the full
config.yaml and are checked by `make check`, not here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from generator.checks import detect, load_bronze, run_checks
from generator.cli import generate
from generator.config import load_config, override
from generator.defects import fmt_amount, messy_ts

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"scale.customers": 3000}


def _hashes(out: Path) -> dict[str, str]:
    return {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="module")
def cfg() -> dict:
    return override(load_config(ROOT / "config.yaml"), **SMALL)


@pytest.fixture(scope="module")
def out(cfg, tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("run_a")
    generate(cfg, d)
    return d


def test_same_seed_gives_identical_file_hashes(cfg, out, tmp_path):
    generate(cfg, tmp_path)
    a, b = _hashes(out), _hashes(tmp_path)
    assert len(a) == 11 * 3 + 2  # parquet + csv + sample per table, truth.json, manifest
    assert a == b


def test_different_seed_changes_output(cfg, out, tmp_path):
    generate(override(cfg, seed=cfg["seed"] + 1), tmp_path)
    a, b = _hashes(out), _hashes(tmp_path)
    assert a["truth/truth.json"] != b["truth/truth.json"]
    assert a["bronze/parquet/orders.parquet"] != b["bronze/parquet/orders.parquet"]


def test_checks_pass_on_small_run(cfg, out):
    report = run_checks(cfg, out, targets=False, insights=False)
    assert report.ok, report.text()


def test_every_defect_has_rows_and_matches_its_query(cfg, out):
    manifest = pd.read_csv(out / "truth" / "defects_manifest.csv", dtype=str)
    found = detect(load_bronze(out), cfg)
    ids = set(manifest["defect_id"])
    assert ids == {f"D{i:02d}" for i in range(1, 13)}
    for (defect, table), g in manifest.groupby(["defect_id", "table"]):
        assert {str(k) for k in found[(defect, table)]} == set(g["key"]), (defect, table)


def test_bronze_formats_and_privacy(out):
    b = load_bronze(out)
    assert b["customers"]["email"].str.endswith("@example.test").all()
    assert not any("phone" in c for t in b.values() for c in t.columns)
    assert set(b["orders"]["status"]) <= {"completed", "refunded", "cancelled"}
    assert set(b["points_ledger"]["entry_type"]) <= {"earn", "redeem", "expire", "adjust"}
    assert set(b["events"]["device"]) <= {"ios", "android", "web"}
    assert b["orders"]["gross_amount"].map(type).eq(str).all()
    holdout = b["campaign_sends"][b["campaign_sends"]["is_holdout"]]
    assert holdout["sent_ts"].isna().all() and not holdout["delivered"].any()
    for t in b["events"]["properties_json"].sample(200, random_state=0):
        json.loads(t)


def test_truth_has_the_planted_sections(out):
    truth = json.loads((out / "truth" / "truth.json").read_text())
    for key in (
        "headline",
        "retention_by_cohort",
        "clv_deciles",
        "rfm_segments",
        "funnel",
        "campaign_uplift",
        "defect_counts",
        "planted_insights",
    ):
        assert key in truth
    assert truth["generator"]["synthetic"] is True
    assert sum(d["customers"] for d in truth["clv_deciles"]) == truth["headline"]["buyers"]
    assert sum(truth["rfm_segments"].values()) == truth["headline"]["buyers"]


def test_fmt_amount():
    x = np.array([0.0, 5.5, 999.999, 1234.5, -1234.5, 1234567.891])
    assert list(fmt_amount(x)) == ["0.00", "5.50", "1000.00", "1234.50", "-1234.50", "1234567.89"]
    assert list(fmt_amount(x, thousands=True)) == [
        "0.00",
        "5.50",
        "1,000.00",
        "1,234.50",
        "-1,234.50",
        "1,234,567.89",
    ]


def test_messy_timestamps_are_shifted_and_offset_free():
    t = np.array([1_778_000_000] * 30)  # 2026-05-05T16:53:20Z
    out = messy_ts(t, np.random.default_rng(0), 7)
    assert set(out) == {"2026-05-05 23:53:20", "05/05/2026 23:53", "2026/05/05 23:53:20"}


def test_config_validation_rejects_bad_shares(cfg):
    with pytest.raises(ValueError):
        override(cfg, **{"segments.casual.share": 0.5})
    with pytest.raises(ValueError):
        override(cfg, **{"privacy.email_domain": "example.com"})
