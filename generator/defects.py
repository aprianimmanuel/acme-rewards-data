"""Inject defects D01-D12 into a copy of the clean data and produce the bronze tables.

Bronze tables are what gets exported: timestamps and amounts become text, keys are
renumbered where an export would renumber them, and every injected row is logged in the
manifest as (defect_id, table, key). Defects within a table never share a row, so each
defect's simple detection query finds exactly its manifest rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from generator.behavior import NEVER, Clean, running_balance, sort_ledger
from generator.config import DAY, HOUR, Window, epoch, fmt_date, fmt_ts

ORPHAN_ITEM_ORDER_BASE = 9_000_000
ORPHAN_EARN_ORDER_BASE = 9_500_000


def expected_counts(cfg: dict, clean: Clean) -> dict:
    """Rows each rate-based defect injects: round(rate x clean rows of the named table)."""
    d = cfg["defects"]
    n = {k: len(v) for k, v in clean.tables().items()}

    def on(key):
        return d[key]["enabled"]

    out = {}
    if on("D01_duplicate_orders"):
        out["D01"] = {"orders": round(d["D01_duplicate_orders"]["rate"] * n["orders"])}
    if on("D02_orphan_order_items"):
        out["D02"] = {"order_items": round(d["D02_orphan_order_items"]["rate"] * n["order_items"])}
    if on("D03_guest_orders"):
        out["D03"] = {"orders": round(d["D03_guest_orders"]["rate"] * n["orders"])}
    if on("D04_bad_amounts"):
        out["D04"] = {"orders": round(d["D04_bad_amounts"]["rate"] * n["orders"])}
    if on("D05_ledger_mismatch"):
        x = d["D05_ledger_mismatch"]
        out["D05"] = {
            "points_ledger": round(x["rate_extra_earn"] * n["points_ledger"]),
            "orders": round(x["rate_missing_earn"] * n["orders"]),
        }
    if on("D06_duplicate_customers"):
        out["D06"] = {"customers": round(d["D06_duplicate_customers"]["rate"] * n["customers"])}
    if on("D07_timestamp_formats"):
        r = d["D07_timestamp_formats"]["rate"]
        out["D07"] = {"events": round(r * n["events"]), "customers": round(r * n["customers"])}
    if on("D08_late_events"):
        out["D08"] = {"events": round(d["D08_late_events"]["rate"] * n["events"])}
    if on("D09_device_gap"):
        out["D09"] = {"events": 1}
    if on("D10_test_accounts"):
        out["D10"] = {"customers": round(d["D10_test_accounts"]["rate"] * n["customers"])}
    if on("D11_overdrawn_redemptions"):
        out["D11"] = {
            "redemptions": round(d["D11_overdrawn_redemptions"]["rate"] * n["redemptions"])
        }
    if on("D12_text_amounts"):
        out["D12"] = {"partners": int(d["D12_text_amounts"]["partners"])}
    return out


# ----------------------------------------------------------------------------- formatting


def fmt_amount(x: np.ndarray, thousands: bool = False) -> np.ndarray:
    """Two-decimal text; optional thousands separators (vectorised, |x| < 1e9)."""
    x = np.asarray(x, dtype=float)
    cents = np.round(np.abs(x) * 100).astype(np.int64)
    whole, frac = cents // 100, cents % 100
    sign = np.where(x < 0, "-", "")
    frac_s = np.char.zfill(frac.astype(str), 2)
    if not thousands:
        body = whole.astype(str)
    else:
        m, k, u = whole // 1_000_000, (whole // 1000) % 1000, whole % 1000
        u_s = u.astype(str)
        u_pad = np.char.zfill(u_s, 3)
        k_s, k_pad = k.astype(str), np.char.zfill(k.astype(str), 3)
        body = np.where(
            m > 0,
            np.char.add(
                np.char.add(np.char.add(m.astype(str), ","), np.char.add(k_pad, ",")), u_pad
            ),
            np.where(k > 0, np.char.add(np.char.add(k_s, ","), u_pad), u_s),
        )
    return np.char.add(np.char.add(np.char.add(sign, body), "."), frac_s)


def fmt_ts_nullable(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.int64)
    null = t >= NEVER
    out = fmt_ts(np.where(null, 0, t)).astype(object)
    out[null] = None
    return out


def messy_ts(t: np.ndarray, rng: np.random.Generator, shift_hours: int) -> np.ndarray:
    """D07: shifted to local time (+shift) and written without an offset, in mixed formats."""
    iso = pd.Series(
        np.datetime_as_string(
            (np.asarray(t) + shift_hours * HOUR).astype("datetime64[s]"), unit="s"
        )
    )
    a = iso.str[:10] + " " + iso.str[11:19]  # 2026-05-03 21:22:05
    b = iso.str[8:10] + "/" + iso.str[5:7] + "/" + iso.str[:4] + " " + iso.str[11:16]
    c = iso.str[:10].str.replace("-", "/") + " " + iso.str[11:19]  # 2026/05/03 21:22:05
    which = rng.integers(0, 3, len(t))
    return np.where(which == 0, a, np.where(which == 1, b, c)).astype(object)


# ----------------------------------------------------------------------------- helpers


def _pick(rng: np.random.Generator, pool: np.ndarray, n: int, what: str) -> np.ndarray:
    if n > len(pool):
        raise ValueError(f"{what}: need {n} rows, only {len(pool)} eligible")
    return np.sort(rng.choice(pool, size=n, replace=False))


def _one_per_customer(rng, rows: np.ndarray, cust: np.ndarray, n: int, what: str) -> np.ndarray:
    """Pick n rows with distinct customers."""
    perm = rows[rng.permutation(len(rows))]
    _, first = np.unique(cust[perm], return_index=True)
    distinct = perm[np.sort(first)]
    if n > len(distinct):
        raise ValueError(f"{what}: need {n} customers, only {len(distinct)} eligible")
    return np.sort(distinct[:n])


def _removable_earn_rows(led: pd.DataFrame) -> np.ndarray:
    """Earn rows whose removal keeps the customer's running balance >= 0 everywhere after."""
    bal = running_balance(led)
    tord = led["entry_type"].map({"adjust": 0, "earn": 1, "expire": 2, "redeem": 3}).to_numpy()
    o = np.lexsort((tord, led["entry_ts"].to_numpy(), led["customer_id"].to_numpy()))
    s = pd.Series(bal[o])
    cust = led["customer_id"].to_numpy()[o]
    suffix_min = s[::-1].groupby(cust[::-1]).cummin()[::-1].to_numpy()
    ok = np.empty(len(led), bool)
    ok[o] = suffix_min >= led["points"].to_numpy()[o]
    return ok & (led["entry_type"].to_numpy() == "earn")


class Manifest:
    def __init__(self):
        self.parts = []

    def add(self, defect: str, table: str, keys) -> None:
        keys = np.asarray(keys)
        self.parts.append(
            pd.DataFrame(
                {
                    "defect_id": defect,
                    "table": table,
                    "key": keys.astype(str),
                    "_sort": np.arange(len(keys)),
                }
            )
        )

    def frame(self) -> pd.DataFrame:
        if not self.parts:
            return pd.DataFrame(columns=["defect_id", "table", "key"])
        m = pd.concat(self.parts, ignore_index=True)
        num = pd.to_numeric(m["key"], errors="coerce")
        m["_num"] = num.fillna(-1)
        m = m.sort_values(["defect_id", "table", "_num", "key"], kind="stable")
        return m[["defect_id", "table", "key"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- main


def inject(clean: Clean, cfg: dict, rng: np.random.Generator, win: Window):
    d = cfg["defects"]
    exp = expected_counts(cfg, clean)
    man = Manifest()

    cust = clean.customers.copy()
    orders = clean.orders.drop(columns=["source", "cust_idx"]).copy()
    items = clean.order_items.copy()
    led = clean.points_ledger.drop(columns=["ledger_id"]).copy()
    red = clean.redemptions.copy()
    ev = clean.events.copy()
    partners, products, rewards = clean.partners, clean.products, clean.rewards

    n_clean_cust = len(cust)
    next_cid = int(cust["customer_id"].max()) + 1
    next_order_no = len(orders) + 1
    next_item = int(items["order_item_id"].max()) + 1

    # ---- D10: test accounts with orders (new customers, orders, items, earn entries)
    test_orders = pd.DataFrame()
    if "D10" in exp:
        k = exp["D10"]["customers"]
        ids = np.arange(next_cid, next_cid + k)
        next_cid += k
        num = np.char.zfill(np.arange(1, k + 1).astype(str), 3)
        signup = win.start + rng.integers(0, win.days * DAY - 30 * DAY, k)
        tc = pd.DataFrame(
            {
                "customer_id": ids,
                "signup_ts": signup,
                "email": np.char.add(
                    np.char.add("qa.tester", num), "@" + cfg["privacy"]["email_domain"]
                ),
                "full_name": np.char.add("Test Account ", num),
                "birth_year": pd.array([None] * k, dtype="Int64"),
                "city": cust["city"].to_numpy()[rng.integers(0, n_clean_cust, k)],
                "signup_channel": "organic",
                "first_partner_id": pd.array([None] * k, dtype="Int64"),
                "consent_marketing": False,
                "is_test": True,
            }
        )
        n_o = rng.integers(1, 7, k)
        oi = np.repeat(np.arange(k), n_o)
        ot = signup[oi] + rng.integers(HOUR, 25 * DAY, len(oi))
        p_ok = (partners["joined_ts"].to_numpy() <= win.start) & (
            partners["active_until"].to_numpy() >= win.end
        )
        pid = partners["partner_id"].to_numpy()[p_ok][rng.integers(0, int(p_ok.sum()), len(oi))]
        oid = np.char.add(
            "O", np.char.zfill(np.arange(next_order_no, next_order_no + len(oi)).astype(str), 7)
        )
        next_order_no += len(oi)
        # one line each, from the chosen partner's catalogue
        prod_p = products["partner_id"].to_numpy()
        first_prod = np.searchsorted(prod_p, pid, side="left")
        n_prod = np.searchsorted(prod_p, pid, side="right") - first_prod
        prow = first_prod + (rng.random(len(oi)) * n_prod).astype(np.int64)
        price = products["list_price"].to_numpy()[prow]
        test_items = pd.DataFrame(
            {
                "order_item_id": np.arange(next_item, next_item + len(oi)),
                "order_id": oid,
                "product_id": products["product_id"].to_numpy()[prow],
                "qty": 1,
                "unit_price": price,
            }
        )
        next_item += len(oi)
        test_orders = pd.DataFrame(
            {
                "order_id": oid,
                "customer_id": ids[oi],
                "partner_id": pid,
                "order_ts": ot,
                "status": "completed",
                "gross_amount": price,
                "channel": "online",
                "payment_method": "card",
            }
        )
        rate = partners.set_index("partner_id")["earn_rate_pct"].reindex(pid).to_numpy()
        test_led = pd.DataFrame(
            {
                "customer_id": ids[oi],
                "order_id": oid,
                "entry_type": "earn",
                "points": np.round(price * rate).astype(np.int64),
                "entry_ts": ot,
                "expires_at": ot + 365 * DAY,
            }
        )
        man.add("D10", "customers", ids)
        man.add("D10", "orders", oid)
    else:
        tc = cust.iloc[:0]
        test_items = items.iloc[:0]
        test_led = led.iloc[:0]

    # ---- D06: duplicate customers (same e-mail, different case or spacing)
    dupes = cust.iloc[:0]
    if "D06" in exp:
        k = exp["D06"]["customers"]
        src = _pick(rng, np.arange(n_clean_cust), k, "D06")
        dupes = cust.iloc[src].copy()
        ids = np.arange(next_cid, next_cid + k)
        next_cid += k
        local = dupes["email"].str.split("@").str[0]
        dom = "@" + dupes["email"].str.split("@").str[1]
        v = rng.integers(0, 3, k)
        dupes["email"] = np.where(
            v == 0,
            local.str.upper() + dom,
            np.where(v == 1, " " + dupes["email"], local.str[:1].str.upper() + local.str[1:] + dom),
        )
        dupes["customer_id"] = ids
        dupes["signup_ts"] = np.minimum(
            np.maximum(dupes["signup_ts"].to_numpy(), win.start) + rng.integers(DAY, 60 * DAY, k),
            win.end - HOUR,
        )
        dupes["consent_marketing"] = rng.random(k) < 0.5
        man.add("D06", "customers", ids)

    # ---- order-level defects on disjoint sets of clean orders
    n_ord = len(orders)
    used = np.zeros(n_ord, bool)
    status = orders["status"].to_numpy()
    completed = status == "completed"
    d12_partner = None
    if "D12" in exp:
        cat = partners.set_index("partner_id")["category"]
        elec = orders[orders["partner_id"].map(cat) == "electronics"]
        big = elec[elec["gross_amount"] >= 1000].groupby("partner_id").size()
        if big.empty:
            raise ValueError("D12: no electronics orders of 1000 or more to format")
        d12_partner = int(big.sort_values(ascending=False, kind="stable").index[0])
    in_d12 = orders["partner_id"].to_numpy() == d12_partner
    order_cust = orders["customer_id"].to_numpy()
    earn_rows_of = pd.Series(
        np.flatnonzero(led["entry_type"].to_numpy() == "earn"),
        index=led.loc[led["entry_type"] == "earn", "order_id"].to_numpy(),
    )

    drop_ledger = np.zeros(len(led), bool)

    def removable_orders():
        cur = led[~drop_ledger]
        ok_rows = cur.index[_removable_earn_rows(cur)]
        return orders["order_id"].isin(led.loc[ok_rows, "order_id"]).to_numpy()

    if "D05" in exp:
        cand = np.flatnonzero(~used & completed & removable_orders())
        pick = _one_per_customer(rng, cand, order_cust, exp["D05"]["orders"], "D05 missing earn")
        used[pick] = True
        drop_ledger[earn_rows_of.loc[orders["order_id"].to_numpy()[pick]].to_numpy()] = True
        man.add("D05", "orders", orders["order_id"].to_numpy()[pick])

    if "D03" in exp:
        rem = removable_orders()
        cand = np.flatnonzero(~used & (~completed | rem))
        pick = _one_per_customer(rng, cand, order_cust, exp["D03"]["orders"], "D03")
        used[pick] = True
        pc = pick[completed[pick]]
        drop_ledger[earn_rows_of.loc[orders["order_id"].to_numpy()[pc]].to_numpy()] = True
        man.add("D03", "orders", orders["order_id"].to_numpy()[pick])
        guest = pick
    else:
        guest = np.array([], dtype=np.int64)

    bad_amt = np.array([], dtype=np.int64)
    if "D04" in exp:
        bad_amt = _pick(
            rng, np.flatnonzero(~used & completed & ~in_d12), exp["D04"]["orders"], "D04"
        )
        used[bad_amt] = True
        man.add("D04", "orders", orders["order_id"].to_numpy()[bad_amt])

    dup_src = np.array([], dtype=np.int64)
    if "D01" in exp:
        dup_src = _pick(rng, np.flatnonzero(~used & ~in_d12), exp["D01"]["orders"], "D01")
        used[dup_src] = True

    # Bronze orders: amounts and timestamps as text.
    amount = fmt_amount(orders["gross_amount"].to_numpy()).astype(object)
    if d12_partner is not None:
        amount[in_d12] = fmt_amount(orders["gross_amount"].to_numpy()[in_d12], thousands=True)
    neg = rng.random(len(bad_amt)) < 0.5
    amount[bad_amt] = np.where(neg, fmt_amount(-orders["gross_amount"].to_numpy()[bad_amt]), "0.00")
    cust_id = pd.array(orders["customer_id"].to_numpy(), dtype="Int64")
    cust_id[guest] = pd.NA
    b_orders = pd.DataFrame(
        {
            "order_id": orders["order_id"].to_numpy(),
            "customer_id": cust_id,
            "partner_id": orders["partner_id"].to_numpy(),
            "order_ts": orders["order_ts"].to_numpy(),
            "status": status,
            "gross_amount": amount,
            "channel": orders["channel"].to_numpy(),
            "payment_method": orders["payment_method"].to_numpy(),
        }
    )
    if len(test_orders):
        t = test_orders.copy()
        t["customer_id"] = pd.array(t["customer_id"].to_numpy(), dtype="Int64")
        t["gross_amount"] = fmt_amount(t["gross_amount"].to_numpy()).astype(object)
        b_orders = pd.concat([b_orders, t], ignore_index=True)
    # Export order: by time; a duplicate is re-sent in a later batch (1 hour to 2 days later).
    sort_ts = b_orders["order_ts"].to_numpy().copy()
    if len(dup_src):
        dup = b_orders.iloc[dup_src].copy()
        b_orders = pd.concat([b_orders, dup], ignore_index=True)
        sort_ts = np.concatenate(
            [sort_ts, dup["order_ts"].to_numpy() + rng.integers(HOUR, 2 * DAY, len(dup))]
        )
    is_dup = np.r_[np.zeros(len(b_orders) - len(dup_src), bool), np.ones(len(dup_src), bool)]
    o = np.lexsort((np.arange(len(b_orders)), sort_ts))
    b_orders, is_dup = b_orders.iloc[o].reset_index(drop=True), is_dup[o]
    b_orders.insert(0, "source_row_id", np.arange(1, len(b_orders) + 1))
    if len(dup_src):
        man.add("D01", "orders", b_orders.loc[is_dup, "source_row_id"].to_numpy())
    if d12_partner is not None:
        sep = b_orders["gross_amount"].astype(str).str.contains(",", regex=False).to_numpy()
        man.add("D12", "orders", b_orders.loc[sep, "order_id"].to_numpy())
    b_orders["order_ts"] = fmt_ts(b_orders["order_ts"].to_numpy())

    # ---- D02: order items whose order is missing
    b_items = pd.concat([items, test_items], ignore_index=True)
    if "D02" in exp:
        k = exp["D02"]["order_items"]
        src = rng.integers(0, len(items), k)
        orphan = items.iloc[src].copy()
        orphan["order_id"] = np.char.add(
            "O", (ORPHAN_ITEM_ORDER_BASE + rng.choice(400_000, k, replace=False)).astype(str)
        )
        orphan["order_item_id"] = np.arange(next_item, next_item + k)
        next_item += k
        b_items = pd.concat([b_items, orphan], ignore_index=True)
        man.add("D02", "order_items", orphan["order_item_id"].to_numpy())

    # ---- ledger: removals (D05 missing, D03), D10 entries, D05 extra earns, D11 overdrafts
    led = led[~drop_ledger]
    led = pd.concat([led, test_led], ignore_index=True)
    extra_marker = np.zeros(len(led), bool)
    if "D05" in exp:
        k = exp["D05"]["points_ledger"]
        buyers = clean.orders["customer_id"].unique()
        ec = np.sort(rng.choice(buyers, k, replace=False))
        et = win.start + rng.integers(0, win.days * DAY, k)
        eo = np.char.add(
            "O", (ORPHAN_EARN_ORDER_BASE + rng.choice(400_000, k, replace=False)).astype(str)
        )
        extra = pd.DataFrame(
            {
                "customer_id": ec,
                "order_id": eo,
                "entry_type": "earn",
                "points": rng.integers(2, 40, k) * 10,
                "entry_ts": et,
                "expires_at": et + 365 * DAY,
            }
        )
        led = pd.concat([led, extra], ignore_index=True)
        extra_marker = np.r_[extra_marker, np.ones(k, bool)]
    overdraft_marker = np.zeros(len(led), bool)
    b_red = red
    if "D11" in exp:
        k = exp["D11"]["redemptions"]
        act = rewards[rewards["is_active"]].sort_values("points_cost", kind="stable")
        max_cost = int(act["points_cost"].max())
        g = led.groupby("customer_id")
        last_ts, final_bal = g["entry_ts"].max(), g["points"].sum()
        test_ids = set(tc["customer_id"]) if len(tc) else set()
        ok = (
            (last_ts < win.end - DAY)
            & (final_bal < max_cost)
            & (final_bal >= 0)
            & ~last_ts.index.isin(list(test_ids))
        )
        pool = last_ts.index[ok].to_numpy()
        cid = _pick(rng, pool, k, "D11")
        lt = last_ts.loc[cid].to_numpy()
        rt = lt + HOUR + (rng.random(k) * (win.end - DAY - lt - HOUR)).astype(np.int64)
        bal = final_bal.loc[cid].to_numpy()
        costs = act["points_cost"].to_numpy()
        rids = act["reward_id"].to_numpy()
        # a reward the balance cannot cover: one exists because bal < max_cost
        first_over = np.searchsorted(costs, bal, side="right")
        pick = first_over + (rng.random(k) * (len(costs) - first_over)).astype(np.int64)
        new_ids = np.arange(len(red) + 1, len(red) + k + 1)
        over = pd.DataFrame(
            {
                "redemption_id": new_ids,
                "customer_id": cid,
                "reward_id": rids[pick],
                "redeemed_ts": rt,
                "points_spent": costs[pick],
                "status": np.where(rt >= win.end - 2 * DAY, "pending", "fulfilled"),
            }
        )
        b_red = pd.concat([red, over], ignore_index=True)
        led = pd.concat(
            [
                led,
                pd.DataFrame(
                    {
                        "customer_id": cid,
                        "order_id": None,
                        "entry_type": "redeem",
                        "points": -costs[pick],
                        "entry_ts": rt,
                        "expires_at": NEVER,
                    }
                ),
            ],
            ignore_index=True,
        )
        extra_marker = np.r_[extra_marker, np.zeros(k, bool)]
        overdraft_marker = np.r_[np.zeros(len(led) - k, bool), np.ones(k, bool)]
        man.add("D11", "redemptions", new_ids)
    led = led.assign(_extra=extra_marker, _over=overdraft_marker)
    led = sort_ledger(led)
    led.insert(0, "ledger_id", np.arange(1, len(led) + 1))
    if "D05" in exp:
        man.add("D05", "points_ledger", led.loc[led["_extra"], "ledger_id"].to_numpy())
    b_led = pd.DataFrame(
        {
            "ledger_id": led["ledger_id"].to_numpy(),
            "customer_id": led["customer_id"].to_numpy(),
            "order_id": led["order_id"].to_numpy(),
            "entry_type": led["entry_type"].to_numpy(),
            "points": led["points"].to_numpy().astype(np.int64),
            "entry_ts": fmt_ts(led["entry_ts"].to_numpy()),
            "expires_at": fmt_ts_nullable(led["expires_at"].to_numpy()),
        }
    )

    # ---- events: D09 gap, then D08 late arrivals and D07 messy timestamps (disjoint)
    keep = np.ones(len(ev), bool)
    if "D09" in exp:
        x = d["D09_device_gap"]
        g0 = epoch(x["start"])
        g1 = g0 + x["days"] * DAY
        gap = (
            (ev["device"].to_numpy() == x["device"])
            & (ev["event_ts"].to_numpy() >= g0)
            & (ev["event_ts"].to_numpy() < g1)
        )
        keep &= ~gap
        days = fmt_date(np.arange(g0, g1, DAY))
        man.add("D09", "events", [f"{x['device']}|{days[0]}|{days[-1]}"])
    ev = ev[keep].reset_index(drop=True)
    arrival = ev["arrival_ts"].to_numpy().copy()
    late = np.array([], dtype=np.int64)
    if "D08" in exp:
        # Late, but still arriving before the extract is taken at the window end.
        max_late = d["D08_late_events"]["max_days_late"] * DAY
        pool = np.flatnonzero(ev["event_ts"].to_numpy() < win.end - max_late)
        late = _pick(rng, pool, exp["D08"]["events"], "D08")
        arrival[late] = ev["event_ts"].to_numpy()[late] + rng.integers(
            DAY // 2, max_late, len(late)
        )
    messy = np.array([], dtype=np.int64)
    if "D07" in exp:
        free = np.setdiff1d(np.arange(len(ev)), late)
        messy = _pick(rng, free, exp["D07"]["events"], "D07 events")
    ts_text = fmt_ts(ev["event_ts"].to_numpy()).astype(object)
    if len(messy):
        ts_text[messy] = messy_ts(
            ev["event_ts"].to_numpy()[messy], rng, d["D07_timestamp_formats"]["tz_shift_hours"]
        )
    flag = np.zeros(len(ev), np.int8)
    flag[late] = 1
    flag[messy] = 2
    o = np.lexsort((ev["event_id"].to_numpy(), arrival))
    b_ev = pd.DataFrame(
        {
            "event_id": np.arange(1, len(ev) + 1),
            "customer_id": ev["customer_id"].to_numpy()[o],
            "event_ts": ts_text[o],
            "event_type": ev["event_type"].to_numpy()[o],
            "session_id": ev["session_id"].to_numpy()[o],
            "device": ev["device"].to_numpy()[o],
            "properties_json": ev["properties_json"].to_numpy()[o],
        }
    )
    flag = flag[o]
    if len(late):
        man.add("D08", "events", b_ev.loc[flag == 1, "event_id"].to_numpy())
    if len(messy):
        man.add("D07", "events", b_ev.loc[flag == 2, "event_id"].to_numpy())

    # ---- customers (clean + D06 dupes + D10 test accounts), D07 on signup_ts
    cols = [
        "customer_id",
        "signup_ts",
        "email",
        "full_name",
        "birth_year",
        "city",
        "signup_channel",
        "first_partner_id",
        "consent_marketing",
        "is_test",
    ]
    b_cust = pd.concat([cust[cols], dupes[cols], tc[cols]], ignore_index=True)
    b_cust = b_cust.sort_values("customer_id", kind="stable").reset_index(drop=True)
    stext = fmt_ts(b_cust["signup_ts"].to_numpy()).astype(object)
    if "D07" in exp:
        clean_rows = np.flatnonzero(b_cust["customer_id"].to_numpy() <= n_clean_cust)
        m = _pick(rng, clean_rows, exp["D07"]["customers"], "D07 customers")
        stext[m] = messy_ts(
            b_cust["signup_ts"].to_numpy()[m], rng, d["D07_timestamp_formats"]["tz_shift_hours"]
        )
        man.add("D07", "customers", b_cust["customer_id"].to_numpy()[m])
    b_cust["signup_ts"] = stext

    # ---- untouched-by-defects tables, in bronze text form
    b_partners = pd.DataFrame(
        {
            "partner_id": partners["partner_id"],
            "partner_name": partners["partner_name"],
            "category": partners["category"],
            "city": partners["city"],
            "joined_date": fmt_date(partners["joined_ts"].to_numpy()),
            "earn_rate_pct": partners["earn_rate_pct"],
            "is_active": partners["is_active"],
        }
    )
    b_products = products[
        ["product_id", "partner_id", "product_name", "category", "list_price", "unit_cost"]
    ].copy()
    b_red = b_red.assign(redeemed_ts=fmt_ts(b_red["redeemed_ts"].to_numpy()))
    camp = clean.campaigns.assign(
        start_date=fmt_date(clean.campaigns["start_date"].to_numpy()),
        end_date=fmt_date(clean.campaigns["end_date"].to_numpy()),
    )
    s = clean.campaign_sends
    b_sends = pd.DataFrame(
        {
            "send_id": s["send_id"],
            "campaign_id": s["campaign_id"],
            "customer_id": s["customer_id"],
            "is_holdout": s["is_holdout"],
            "sent_ts": fmt_ts_nullable(s["sent_ts"].to_numpy()),
            "delivered": s["delivered"],
            "opened_ts": fmt_ts_nullable(s["opened_ts"].to_numpy()),
            "clicked_ts": fmt_ts_nullable(s["clicked_ts"].to_numpy()),
            "converted_order_id": s["converted_order_id"],
        }
    )

    bronze = {
        "customers": b_cust,
        "partners": b_partners,
        "products": b_products,
        "orders": b_orders,
        "order_items": b_items.sort_values("order_item_id", kind="stable").reset_index(drop=True),
        "points_ledger": b_led,
        "rewards": rewards,
        "redemptions": b_red,
        "campaigns": camp,
        "campaign_sends": b_sends,
        "events": b_ev,
    }
    return bronze, man.frame(), exp
