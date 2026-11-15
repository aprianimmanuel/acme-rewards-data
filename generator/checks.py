"""`make check`: verify the written output against the acceptance criteria (spec section 9).

The clean data is not exported; it is regenerated in memory from the same seed and config
(generation is deterministic), then used for foreign-key checks and to recompute truth.json.
Defects are verified on the written bronze files with one simple detection query each.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from generator.behavior import NEVER, Clean, running_balance, simulate
from generator.config import DAY, epoch, window
from generator.defects import expected_counts
from generator.export import SCHEMAS
from generator.truth import compute_truth

ISO_RE = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass
class Report:
    results: list = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append((name, bool(ok), detail))

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.results)

    def failures(self) -> list:
        return [r for r in self.results if not r[1]]

    def text(self) -> str:
        lines = [
            f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else "")
            for name, ok, detail in self.results
        ]
        n_fail = len(self.failures())
        lines.append(f"{len(self.results) - n_fail} passed, {n_fail} failed")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- clean data


def _fk(rep: Report, child: pd.Series, parent: pd.Series, name: str) -> None:
    vals = child.dropna()
    bad = ~vals.isin(parent)
    rep.add(f"fk {name}", not bad.any(), f"{int(bad.sum())} unresolved" if bad.any() else "")


def check_clean(rep: Report, c: Clean, cfg: dict) -> None:
    win = window(cfg)
    pks = {
        "customers": "customer_id",
        "partners": "partner_id",
        "products": "product_id",
        "orders": "order_id",
        "order_items": "order_item_id",
        "points_ledger": "ledger_id",
        "rewards": "reward_id",
        "redemptions": "redemption_id",
        "campaigns": "campaign_id",
        "campaign_sends": "send_id",
        "events": "event_id",
    }
    for t, pk in pks.items():
        rep.add(f"pk unique {t}.{pk}", getattr(c, t)[pk].is_unique)

    cu, pa_, pr, o = c.customers["customer_id"], c.partners["partner_id"], c.products, c.orders
    _fk(rep, c.customers["first_partner_id"].astype("float"), pa_, "customers.first_partner_id")
    _fk(rep, pr["partner_id"], pa_, "products.partner_id")
    _fk(rep, o["customer_id"], cu, "orders.customer_id")
    _fk(rep, o["partner_id"], pa_, "orders.partner_id")
    _fk(rep, c.order_items["order_id"], o["order_id"], "order_items.order_id")
    _fk(rep, c.order_items["product_id"], pr["product_id"], "order_items.product_id")
    _fk(rep, c.points_ledger["customer_id"], cu, "points_ledger.customer_id")
    _fk(rep, c.points_ledger["order_id"], o["order_id"], "points_ledger.order_id")
    _fk(rep, c.rewards["partner_id"].astype("float"), pa_, "rewards.partner_id")
    _fk(rep, c.redemptions["customer_id"], cu, "redemptions.customer_id")
    _fk(rep, c.redemptions["reward_id"], c.rewards["reward_id"], "redemptions.reward_id")
    _fk(
        rep,
        c.campaign_sends["campaign_id"],
        c.campaigns["campaign_id"],
        "campaign_sends.campaign_id",
    )
    _fk(rep, c.campaign_sends["customer_id"], cu, "campaign_sends.customer_id")
    _fk(
        rep,
        c.campaign_sends["converted_order_id"],
        o["order_id"],
        "campaign_sends.converted_order_id",
    )
    _fk(rep, c.events["customer_id"], cu, "events.customer_id")

    # Business invariants of the clean data.
    item_partner = c.order_items.merge(pr[["product_id", "partner_id"]], on="product_id").merge(
        o[["order_id", "partner_id"]], on="order_id", suffixes=("_p", "_o")
    )
    rep.add(
        "clean: items come from the order's partner",
        (item_partner["partner_id_p"] == item_partner["partner_id_o"]).all(),
    )
    tot = (
        c.order_items.assign(v=(c.order_items["qty"] * c.order_items["unit_price"]).round(2))
        .groupby("order_id")["v"]
        .sum()
        .round(2)
    )
    rep.add(
        "clean: gross_amount = sum of lines",
        np.allclose(o.set_index("order_id")["gross_amount"].reindex(tot.index), tot, atol=0.011),
    )
    bal = running_balance(c.points_ledger)
    rep.add("clean: points balance never negative", (bal >= 0).all(), f"min {bal.min()}")
    comp = o.loc[o["status"] == "completed", "order_id"]
    earn = c.points_ledger.loc[c.points_ledger["entry_type"] == "earn", "order_id"]
    rep.add("clean: one earn entry per completed order", set(comp) == set(earn) and earn.is_unique)
    signup = c.customers.set_index("customer_id")["signup_ts"]
    rep.add(
        "clean: no order before sign-up",
        (o["order_ts"].to_numpy() >= signup.reindex(o["customer_id"]).to_numpy()).all(),
    )
    rep.add(
        "clean: orders inside the history window",
        o["order_ts"].between(win.start, win.end - 1).all(),
    )
    hs = c.campaign_sends
    rep.add(
        "clean: holdouts are never sent",
        (hs.loc[hs["is_holdout"], "sent_ts"] >= NEVER).all()
        and (~hs.loc[hs["is_holdout"], "delivered"]).all(),
    )


def check_targets(rep: Report, c: Clean, cfg: dict) -> None:
    t = cfg["targets"]
    tol = t["tolerance"]
    for table in ("orders", "events", "campaign_sends"):
        n = len(getattr(c, table))
        dev = n / t[table] - 1
        rep.add(
            f"target {table}",
            abs(dev) <= tol,
            f"{n:,} vs {t[table]:,} ({dev:+.1%}, limit +/-{tol:.0%})",
        )
    rep.add("target partners", len(c.partners) == cfg["scale"]["partners"], str(len(c.partners)))
    rep.add(
        "target campaigns", len(c.campaigns) == cfg["scale"]["campaigns"], str(len(c.campaigns))
    )


def check_insights(rep: Report, truth: dict, cfg: dict) -> None:
    pi = truth["planted_insights"]
    lift = cfg["campaigns"]["lift_7d"]
    mean = pi["mean_uplift_by_objective"]
    rep.add(
        "insight: best campaign is a win_back",
        pi["best_campaign"]["objective"] == "win_back",
        f"{pi['best_campaign']['campaign_name']} {pi['best_campaign']['uplift_pp']:+.3f}",
    )
    rep.add(
        "insight: worst campaign is the no-lift broadcast",
        pi["worst_campaign"]["objective"] == "broadcast",
        f"{pi['worst_campaign']['campaign_name']} {pi['worst_campaign']['uplift_pp']:+.3f}",
    )
    for obj, tol in (("win_back", 0.04), ("promo", 0.03), ("broadcast", 0.02)):
        rep.add(
            f"insight: {obj} mean uplift near {lift[obj]:.2f}",
            abs(mean[obj] - lift[obj]) <= tol,
            f"{mean[obj]:+.4f}",
        )
    rep.add(
        "insight: uplift order win_back > promo > onboarding > broadcast",
        mean["win_back"] > mean["promo"] > mean["onboarding"] > mean["broadcast"],
    )
    rep.add(
        "insight: paid_social has the lowest first-order conversion",
        pi["lowest_first_order_channel"] == "paid_social",
    )
    bump = [b for b in cfg["signups"]["bumps"] if b["channel"] == "paid_social"]
    if bump:
        month = str(bump[0]["start"])[:7]
        rep.add(
            "insight: at-risk cohort is the paid_social burst month",
            pi["at_risk_cohort"]["cohort"] == month,
            pi["at_risk_cohort"]["cohort"],
        )
    f = truth["funnel"]["overall"]
    rep.add(
        "insight: funnel near spec (72% / 48% / 41%)",
        abs(f["conv_signup_to_profile"] - cfg["funnel"]["profile_completed"]) < 0.03
        and abs(f["conv_profile_to_first_order"] - cfg["funnel"]["first_order_within_14d"]) < 0.06
        and abs(f["conv_first_to_repeat"] - cfg["funnel"]["repeat_within_30d"]) < 0.06,
        f"{f['conv_signup_to_profile']:.3f} / {f['conv_profile_to_first_order']:.3f} / "
        f"{f['conv_first_to_repeat']:.3f}",
    )


# ----------------------------------------------------------------------------- bronze


def load_bronze(out_dir: Path) -> dict[str, pd.DataFrame]:
    d = Path(out_dir) / "bronze" / "parquet"
    return {t: pd.read_parquet(d / f"{t}.parquet") for t in SCHEMAS}


def _iso_seconds(s: pd.Series) -> pd.Series:
    ts = pd.to_datetime(s, format="%Y-%m-%dT%H:%M:%SZ", errors="coerce", utc=True)
    return (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def detect(b: dict[str, pd.DataFrame], cfg: dict) -> dict[tuple[str, str], set]:
    """One simple query per defect, run on the bronze tables. Returns keys per (defect, table)."""
    out: dict[tuple[str, str], set] = {}
    o, it, led = b["orders"], b["order_items"], b["points_ledger"]
    cu, ev, red = b["customers"], b["events"], b["redemptions"]
    o_sorted = o.sort_values("source_row_id")
    out[("D01", "orders")] = set(o_sorted.loc[o_sorted["order_id"].duplicated(), "source_row_id"])
    out[("D02", "order_items")] = set(it.loc[~it["order_id"].isin(o["order_id"]), "order_item_id"])
    out[("D03", "orders")] = set(o.loc[o["customer_id"].isna(), "order_id"])
    amt = pd.to_numeric(o["gross_amount"].str.replace(",", "", regex=False))
    out[("D04", "orders")] = set(o.loc[(o["status"] == "completed") & (amt <= 0), "order_id"])
    earn = led[led["entry_type"] == "earn"]
    out[("D05", "points_ledger")] = set(
        earn.loc[~earn["order_id"].isin(o["order_id"]), "ledger_id"]
    )
    test_ids = set(cu.loc[cu["is_test"], "customer_id"])
    miss = o[
        (o["status"] == "completed")
        & o["customer_id"].notna()
        & ~o["order_id"].isin(earn["order_id"])
    ]
    out[("D05", "orders")] = set(miss["order_id"])
    norm = cu.sort_values("customer_id")["email"].str.strip().str.lower()
    out[("D06", "customers")] = set(
        cu.sort_values("customer_id").loc[norm.duplicated(), "customer_id"]
    )
    out[("D07", "events")] = set(ev.loc[~ev["event_ts"].str.match(ISO_RE), "event_id"])
    out[("D07", "customers")] = set(cu.loc[~cu["signup_ts"].str.match(ISO_RE), "customer_id"])

    # D08: events whose time is more than 1 hour behind the latest earlier-arrived event.
    e = ev.sort_values("event_id")
    secs = _iso_seconds(e["event_ts"])
    prev_max = secs.cummax().ffill().shift(1)
    out[("D08", "events")] = set(e.loc[secs < prev_max - 3600, "event_id"])

    # D09: device-days with no events at all, between days that have events.
    day = e["event_ts"].where(e["event_ts"].str.match(ISO_RE)).str[:10]
    per = e.assign(day=day).dropna(subset=["day"]).groupby(["device", "day"]).size()
    days = pd.date_range(day.min(), day.max(), freq="D").strftime("%Y-%m-%d")
    keys = set()
    for dev in sorted(per.index.get_level_values(0).unique()):  # 3 devices
        s = per.loc[dev].reindex(days, fill_value=0)
        zero = (s == 0).to_numpy()
        runs, start = [], None
        for i, z in enumerate(zero):  # ~190 days
            if z and start is None:
                start = i
            if not z and start is not None:
                runs.append((start, i - 1))
                start = None
        keys |= {f"{dev}|{days[a]}|{days[z]}" for a, z in runs}
    out[("D09", "events")] = keys

    out[("D10", "customers")] = test_ids
    out[("D10", "orders")] = set(o.loc[o["customer_id"].isin(test_ids), "order_id"])

    # D11: redemptions that take the points balance below zero.
    ls = led.assign(entry_ts=_iso_seconds(led["entry_ts"]).astype("int64"))
    bal = running_balance(ls)
    neg = led.loc[(led["entry_type"] == "redeem") & (bal < 0)]
    m = red.merge(
        neg.assign(points_spent=-neg["points"]),
        left_on=["customer_id", "redeemed_ts", "points_spent"],
        right_on=["customer_id", "entry_ts", "points_spent"],
    )
    out[("D11", "redemptions")] = set(m["redemption_id"])

    sep = o["gross_amount"].str.contains(",", regex=False)
    out[("D12", "orders")] = set(o.loc[sep, "order_id"])
    out[("D12", "partners")] = set(o.loc[sep, "partner_id"])
    return out


def check_defects(rep: Report, b: dict, manifest: pd.DataFrame, exp: dict, cfg: dict) -> None:
    found = detect(b, cfg)
    man = {k: set(g["key"]) for k, g in manifest.groupby(["defect_id", "table"])}
    for defect, tables in exp.items():
        for table, n in tables.items():
            if defect == "D12" and table == "partners":
                got = found[("D12", "partners")]
                rep.add("defect D12 partners", len(got) == n, f"{len(got)} partner(s), want {n}")
                continue
            keys = man.get((defect, table), set())
            rep.add(
                f"manifest {defect} {table} count",
                len(keys) == n,
                f"{len(keys)} rows, rate implies {n}",
            )
    for (defect, table), keys in sorted(man.items()):
        det = {str(k) for k in found.get((defect, table), set())}
        rep.add(
            f"detect {defect} {table}",
            det == keys,
            f"{len(det)} found by query, {len(keys)} in manifest"
            + ("" if det == keys else f", {len(det ^ keys)} differ"),
        )
    d10_orders = man.get(("D10", "orders"), set())
    rep.add(
        "defect D10 test accounts have orders", len(d10_orders) > 0, f"{len(d10_orders)} orders"
    )
    d12 = man.get(("D12", "orders"), set())
    rep.add("defect D12 rows present", len(d12) > 0, f"{len(d12)} rows")


def check_privacy(rep: Report, out_dir: Path, b: dict, cfg: dict) -> None:
    dom = "@" + cfg["privacy"]["email_domain"]
    emails = b["customers"]["email"]
    rep.add(f"privacy: every customer e-mail ends in {dom}", emails.str.endswith(dom).all())
    bad = set()
    for p in sorted(Path(out_dir).rglob("*.csv")) + sorted(Path(out_dir).rglob("*.json")):
        for hit in EMAIL_RE.findall(p.read_text(encoding="utf-8")):
            if not hit.lower().endswith(dom):
                bad.add(p.name)
    rep.add(
        "privacy: no other e-mail domains anywhere in the output", not bad, ", ".join(sorted(bad))
    )
    cols = {c for t in b.values() for c in t.columns}
    rep.add("privacy: no phone columns", not any("phone" in c for c in cols))


# ----------------------------------------------------------------------------- driver


def run_checks(cfg: dict, out_dir: Path, targets: bool = True, insights: bool = True) -> Report:
    rep = Report()
    out_dir = Path(out_dir)
    truth_path = out_dir / "truth" / "truth.json"
    man_path = out_dir / "truth" / "defects_manifest.csv"
    if not truth_path.exists() or not man_path.exists():
        rep.add("output exists", False, f"run `make gen` first ({out_dir})")
        return rep

    win = window(cfg)
    clean = simulate(cfg, np.random.default_rng(cfg["seed"]), win)
    exp = expected_counts(cfg, clean)
    check_clean(rep, clean, cfg)
    if targets:
        check_targets(rep, clean, cfg)

    truth_disk = json.loads(truth_path.read_text(encoding="utf-8"))
    truth_now = json.loads(json.dumps(compute_truth(clean, cfg, win, exp)))
    rep.add("truth.json reproduces from the clean data", truth_disk == truth_now)
    if insights:
        check_insights(rep, truth_now, cfg)

    b = load_bronze(out_dir)
    manifest = pd.read_csv(man_path, dtype=str)
    check_defects(rep, b, manifest, exp, cfg)
    check_privacy(rep, out_dir, b, cfg)

    d9 = cfg["defects"]["D09_device_gap"]
    if d9["enabled"]:
        g0 = epoch(d9["start"])
        rep.add(
            "defect D09 gap inside the window", win.start < g0 and g0 + d9["days"] * DAY < win.end
        )
    return rep
