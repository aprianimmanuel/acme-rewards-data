"""Ground truth computed from the clean data (before defects). Written to out/truth/truth.json."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from generator.behavior import Clean
from generator.config import DAY, Window, fmt_date

DEFINITIONS = {
    "scope": "Clean data before defects; test accounts do not exist in the clean data.",
    "buyer": "Customer with at least one completed order in the history window.",
    "revenue": "Sum of gross_amount over completed orders.",
    "repeat_purchase_rate": "Share of buyers with two or more completed orders.",
    "retention_dN": "New members (signed up in the window) with a completed order in days "
    "(N-30, N] after sign-up; only members observed for N full days.",
    "churned": "Buyer whose last completed order is more than 60 days before the window end.",
    "funnel": "Members who signed up in the window and were observed for 44+ days: "
    "signup -> profile_completed -> first order (any status) within 14 days of "
    "sign-up -> another order within 30 days of the first.",
    "uplift_pp": "Treated (non-holdout) minus holdout share with a completed order within "
    "7 days of the (would-be) send time, i.e. converted_order_id is not null.",
    "rfm": "Quintile scores 1-5 by rank (ties broken by customer_id); recency in days to the "
    "window end, frequency = completed orders, monetary = revenue.",
}


def _r(x: float, nd: int = 4) -> float:
    return float(round(float(x), nd))


def config_fingerprint(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _funnel(clean: Clean, win: Window) -> dict:
    c = clean.customers
    new = c[
        (~c["existing"]) & (c["signup_ts"] >= win.start) & (c["signup_ts"] <= win.end - 44 * DAY)
    ]
    ev = clean.events
    prof = set(ev.loc[ev["event_type"] == "profile_completed", "customer_id"])
    o = clean.orders.sort_values(["customer_id", "order_ts"], kind="stable")
    k = o.groupby("customer_id").cumcount()
    first = o[k == 0].set_index("customer_id")["order_ts"]
    second = o[k == 1].set_index("customer_id")["order_ts"]
    df = pd.DataFrame(
        {
            "customer_id": new["customer_id"].to_numpy(),
            "channel": new["signup_channel"].to_numpy(),
            "signup": new["signup_ts"].to_numpy(),
        }
    )
    df["profile"] = df["customer_id"].isin(prof)
    f = df["customer_id"].map(first)
    s = df["customer_id"].map(second)
    df["first14"] = df["profile"] & (f <= df["signup"] + 14 * DAY)
    df["repeat30"] = df["first14"] & (s <= f + 30 * DAY)

    def rates(g: pd.DataFrame) -> dict:
        n = len(g)
        p, f14, r30 = int(g["profile"].sum()), int(g["first14"].sum()), int(g["repeat30"].sum())
        return {
            "signups": n,
            "profile_completed": p,
            "first_order_14d": f14,
            "repeat_30d": r30,
            "conv_signup_to_profile": _r(p / n) if n else None,
            "conv_profile_to_first_order": _r(f14 / p) if p else None,
            "conv_first_to_repeat": _r(r30 / f14) if f14 else None,
        }

    overall = rates(df)
    by_channel = {ch: rates(g) for ch, g in df.groupby("channel", sort=True)}
    stages = ["conv_signup_to_profile", "conv_profile_to_first_order", "conv_first_to_repeat"]
    worst_stage = min(stages, key=lambda k: overall[k])
    worst_channel = min(by_channel, key=lambda ch: by_channel[ch][worst_stage])
    worst_per_stage = {k: min(by_channel, key=lambda ch, k=k: by_channel[ch][k]) for k in stages}
    return {
        "overall": overall,
        "by_channel": by_channel,
        "biggest_drop_off_stage": worst_stage.replace("conv_", ""),
        "biggest_drop_off_rate": _r(1 - overall[worst_stage]),
        "worst_channel_at_that_stage": worst_channel,
        "worst_channel_per_stage": {k.replace("conv_", ""): v for k, v in worst_per_stage.items()},
    }


def _retention(clean: Clean, win: Window) -> dict:
    c = clean.customers
    new = c[(~c["existing"]) & (c["signup_ts"] >= win.start)][["customer_id", "signup_ts"]]
    comp = clean.orders[clean.orders["status"] == "completed"][["customer_id", "order_ts"]]
    m = comp.merge(new, on="customer_id")
    m["age"] = m["order_ts"] - m["signup_ts"]
    cohort = pd.Series(fmt_date(new["signup_ts"].to_numpy()), index=new.index).str[:7]
    out = {}
    for n_days in (30, 60, 90):
        lo, hi = (n_days - 30) * DAY, n_days * DAY
        hit = set(m.loc[(m["age"] > lo) & (m["age"] <= hi), "customer_id"])
        obs = new["signup_ts"].to_numpy() + hi <= win.end
        df = pd.DataFrame(
            {"cohort": cohort.to_numpy()[obs], "hit": new["customer_id"].to_numpy()[obs]}
        )
        df["hit"] = df["hit"].isin(hit)
        for coh, g in df.groupby("cohort", sort=True):
            out.setdefault(coh, {})[f"d{n_days}"] = {"members": len(g), "rate": _r(g["hit"].mean())}
    return out


def _buyers(clean: Clean, win: Window) -> pd.DataFrame:
    comp = clean.orders[clean.orders["status"] == "completed"]
    g = comp.groupby("customer_id")
    b = pd.DataFrame(
        {"orders": g.size(), "revenue": g["gross_amount"].sum(), "last": g["order_ts"].max()}
    ).sort_index()
    b["recency_days"] = (win.end - b["last"]) / DAY
    return b


def _rfm(b: pd.DataFrame) -> dict:
    def score(s: pd.Series, ascending: bool) -> pd.Series:
        r = s.rank(method="first", ascending=ascending)
        return np.ceil(r / len(s) * 5).clip(1, 5).astype(int)

    r = score(-b["recency_days"], True)  # more recent -> higher score
    f = score(b["orders"], True)
    seg = np.select(
        [
            (r >= 4) & (f >= 4),
            (r <= 2) & (f >= 3),
            f >= 4,
            (r >= 4) & (f <= 2),
            (r <= 2) & (f <= 2),
        ],
        ["champions", "at_risk", "loyal", "new_or_occasional", "hibernating"],
        default="needs_attention",
    )
    return {k: int(v) for k, v in pd.Series(seg).value_counts().sort_index().items()}


def _clv_deciles(b: pd.DataFrame) -> list:
    rev = b.sort_values(["revenue"], ascending=False, kind="stable")["revenue"].to_numpy()
    total = rev.sum()
    out = []
    for i, part in enumerate(np.array_split(rev, 10), start=1):
        out.append(
            {
                "decile": i,
                "customers": len(part),
                "revenue": _r(part.sum(), 2),
                "share_of_revenue": _r(part.sum() / total),
                "min": _r(part.min(), 2),
                "max": _r(part.max(), 2),
            }
        )
    return out


def _uplift(clean: Clean) -> dict:
    s = clean.campaign_sends.assign(conv=clean.campaign_sends["converted_order_id"].notna())
    camp = clean.campaigns.set_index("campaign_id")
    rows = {}
    for cid, g in s.groupby("campaign_id", sort=True):
        t, h = g[~g["is_holdout"]], g[g["is_holdout"]]
        rows[int(cid)] = {
            "campaign_name": camp.loc[cid, "campaign_name"],
            "objective": camp.loc[cid, "objective"],
            "channel": camp.loc[cid, "channel"],
            "treated": len(t),
            "holdout": len(h),
            "treated_conv": _r(t["conv"].mean()),
            "holdout_conv": _r(h["conv"].mean()),
            "uplift_pp": _r(t["conv"].mean() - h["conv"].mean()),
            "open_rate": _r(t["opened_ts"].lt(np.iinfo(np.int64).max // 4).mean()),
        }
    return rows


def compute_truth(clean: Clean, cfg: dict, win: Window, defect_counts: dict) -> dict:
    o = clean.orders
    comp = o[o["status"] == "completed"]
    b = _buyers(clean, win)
    churned = b["recency_days"] > 60
    funnel = _funnel(clean, win)
    ret = _retention(clean, win)
    upl = _uplift(clean)
    best = max(upl, key=lambda k: upl[k]["uplift_pp"])
    worst = min(upl, key=lambda k: upl[k]["uplift_pp"])
    # At-risk cohort: lowest 60-day retention among cohorts holding 5%+ of new members.
    min_members = 0.05 * sum(v["d30"]["members"] for v in ret.values())
    eligible = {
        k: v["d60"] for k, v in ret.items() if "d60" in v and v["d60"]["members"] >= min_members
    }
    at_risk = min(eligible, key=lambda k: eligible[k]["rate"])
    by_obj = {}
    for v in upl.values():
        by_obj.setdefault(v["objective"], []).append(v["uplift_pp"])
    cat = clean.partners.set_index("partner_id")["category"]
    rev_cat = comp.groupby(comp["partner_id"].map(cat))["gross_amount"].sum()

    return {
        "generator": {
            "seed": cfg["seed"],
            "history_start": str(cfg["history"]["start"]),
            "history_end": str(cfg["history"]["end"]),
            "config_fingerprint": config_fingerprint(cfg),
            "synthetic": True,
        },
        "definitions": DEFINITIONS,
        "row_counts_clean": {k: len(v) for k, v in clean.tables().items()},
        "headline": {
            "orders": len(o),
            "completed_orders": len(comp),
            "orders_by_status": {
                k: int(v) for k, v in o["status"].value_counts().sort_index().items()
            },
            "revenue": _r(comp["gross_amount"].sum(), 2),
            "aov": _r(comp["gross_amount"].mean(), 2),
            "buyers": len(b),
            "repeat_purchase_rate": _r((b["orders"] >= 2).mean()),
            "churned_buyers": int(churned.sum()),
            "active_buyers": int((~churned).sum()),
            "revenue_share_by_category": {
                k: _r(v / rev_cat.sum()) for k, v in rev_cat.sort_index().items()
            },
            "points_issued": int(
                clean.points_ledger.loc[clean.points_ledger["entry_type"] == "earn", "points"].sum()
            ),
            "points_redeemed": int(
                -clean.points_ledger.loc[
                    clean.points_ledger["entry_type"] == "redeem", "points"
                ].sum()
            ),
        },
        "retention_by_cohort": ret,
        "clv_deciles": _clv_deciles(b),
        "rfm_segments": _rfm(b),
        "funnel": funnel,
        "campaign_uplift": {str(k): v for k, v in upl.items()},
        "defect_counts": defect_counts,
        "planted_insights": {
            "biggest_funnel_drop_off": {
                "stage": funnel["biggest_drop_off_stage"],
                "drop_off_rate": funnel["biggest_drop_off_rate"],
                "worst_channel": funnel["worst_channel_at_that_stage"],
            },
            "lowest_first_order_channel": funnel["worst_channel_per_stage"][
                "profile_to_first_order"
            ],
            "best_campaign": {
                "campaign_id": best,
                **{k: upl[best][k] for k in ("campaign_name", "objective", "uplift_pp")},
            },
            "worst_campaign": {
                "campaign_id": worst,
                **{k: upl[worst][k] for k in ("campaign_name", "objective", "uplift_pp")},
            },
            "mean_uplift_by_objective": {k: _r(np.mean(v)) for k, v in sorted(by_obj.items())},
            "at_risk_cohort": {
                "cohort": at_risk,
                "d60_retention": eligible[at_risk]["rate"],
                "members": eligible[at_risk]["members"],
            },
        },
    }


def dumps(truth: dict) -> str:
    return json.dumps(truth, indent=2, sort_keys=False, ensure_ascii=True) + "\n"
