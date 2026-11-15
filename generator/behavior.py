"""Behaviour model: turns the customer base into orders, points, campaigns and events.

Everything here is the *clean* data. Timestamps are int64 epoch seconds (UTC) and amounts
are numbers; export.py turns them into the messier bronze text formats. All randomness comes
from the single seeded generator passed in, drawn vectorised per entity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from generator import entities
from generator.config import DAY, HOUR, MONTH_DAYS, Window, day_of_month, day_of_week

T0_OFFSET = 2 * 365 * DAY  # key origin before history.start (covers pre-history sign-ups)
NEVER = np.iinfo(np.int64).max // 4


@dataclass
class Clean:
    customers: pd.DataFrame
    partners: pd.DataFrame
    products: pd.DataFrame
    orders: pd.DataFrame
    order_items: pd.DataFrame
    points_ledger: pd.DataFrame
    rewards: pd.DataFrame
    redemptions: pd.DataFrame
    campaigns: pd.DataFrame
    campaign_sends: pd.DataFrame
    events: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ----------------------------------------------------------------------------- helpers


def _key(cust: np.ndarray, ts: np.ndarray, win: Window) -> np.ndarray:
    """Sortable (customer, time) key."""
    return (cust.astype(np.int64) << 34) | (ts.astype(np.int64) - (win.start - T0_OFFSET))


def _expand(counts: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(counts)), counts)


def _season(cfg: dict, t: np.ndarray) -> np.ndarray:
    o = cfg["orders"]
    dom = day_of_month(t)
    pay = np.where((dom >= 25) | (dom <= 2), o["payday_factor"], 1.0)
    return np.array(o["weekday_factor"])[day_of_week(t)] * pay


def _season_max(cfg: dict) -> float:
    o = cfg["orders"]
    return max(o["weekday_factor"]) * max(o["payday_factor"], 1.0)


def _time_of_day(rng: np.random.Generator, t: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Keep the day of t but redraw the time of day from hourly weights."""
    hours = rng.choice(24, size=len(t), p=weights / weights.sum())
    return (t // DAY) * DAY + hours * HOUR + rng.integers(0, HOUR, size=len(t))


ORDER_HOURS = np.array(
    [
        0.2,
        0.1,
        0.05,
        0.05,
        0.05,
        0.2,
        0.8,
        2.5,
        3.5,
        3,
        3,
        4,
        5,
        4,
        3,
        3,
        3.5,
        4.5,
        5,
        4.5,
        3.5,
        2.5,
        1.2,
        0.5,
    ]
)
APP_HOURS = np.array(
    [
        1,
        0.5,
        0.3,
        0.2,
        0.2,
        0.5,
        1.5,
        3,
        3,
        2.5,
        2.5,
        3,
        3.5,
        3,
        2.5,
        2.5,
        3,
        3.5,
        4.5,
        5.5,
        6,
        5,
        3.5,
        2,
    ]
)


def _first_after(
    sorted_keys: np.ndarray,
    sorted_ts: np.ndarray,
    sorted_cust: np.ndarray,
    cust: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    win: Window,
) -> np.ndarray:
    """Index of the first sorted row for `cust` with t0 <= ts < t1, else -1."""
    pos = np.searchsorted(sorted_keys, _key(cust, t0, win), side="left")
    ok = pos < len(sorted_keys)
    pos_c = np.minimum(pos, len(sorted_keys) - 1)
    ok &= (sorted_cust[pos_c] == cust) & (sorted_ts[pos_c] < t1)
    return np.where(ok, pos_c, -1)


def _last_before(
    sorted_keys: np.ndarray,
    sorted_ts: np.ndarray,
    sorted_cust: np.ndarray,
    cust: np.ndarray,
    t: np.ndarray,
    win: Window,
) -> np.ndarray:
    """Timestamp of the last sorted row for `cust` with ts < t, else -NEVER."""
    pos = np.searchsorted(sorted_keys, _key(cust, t, win), side="left") - 1
    pos_c = np.maximum(pos, 0)
    ok = (
        (pos >= 0) & (sorted_cust[pos_c] == cust) if len(sorted_keys) else np.zeros(len(cust), bool)
    )
    return np.where(ok, sorted_ts[pos_c] if len(sorted_keys) else 0, -NEVER)


def _poisson_process(rng, start, end, rate_per_sec_max, accept_fn):
    """Thinned Poisson process per entity. Returns (entity_index, times)."""
    dur = np.maximum(end - start, 0)
    n = rng.poisson(rate_per_sec_max * dur)
    idx = _expand(n)
    t = start[idx] + (rng.random(len(idx)) * dur[idx]).astype(np.int64)
    keep = rng.random(len(idx)) < accept_fn(idx, t)
    return idx[keep], t[keep]


# ----------------------------------------------------------------------------- funnel


def _funnel(cfg, rng, cust, win):
    """Profile completion, first and second order for in-history sign-ups."""
    n = len(cust)
    f = cfg["funnel"]
    seg = cust["segment"].to_numpy()
    signup = cust["signup_ts"].to_numpy()
    new = ~cust["existing"].to_numpy()

    prof_delay = np.minimum(rng.exponential(20 * HOUR, n), 13 * DAY).astype(np.int64)
    profile_ts = np.where(new, signup + prof_delay, NEVER)
    completed = new & (rng.random(n) < f["profile_completed"]) & (profile_ts < win.end)
    profile_ts = np.where(completed, profile_ts, NEVER)

    factor = np.array([f["first_order_channel_factor"][c] for c in cust["signup_channel"]])
    p_first = f["first_order_within_14d"] * factor / factor[completed].mean()
    first14 = completed & (rng.random(n) < np.minimum(p_first, 0.95))
    room = np.maximum(signup + 14 * DAY - profile_ts, HOUR)
    t1 = np.where(first14, profile_ts + (rng.beta(1.0, 2.5, n) * room).astype(np.int64), NEVER)
    late = completed & ~first14 & (rng.random(n) < f["late_first_order"])
    t1 = np.where(late, signup + rng.integers(15 * DAY, 90 * DAY, n), t1)
    t1 = np.where(t1 < win.end, _time_of_day(rng, np.minimum(t1, win.end), ORDER_HOURS), NEVER)
    # Re-drawing the hour can move t1 a few hours; keep it after profile completion.
    t1 = np.where(t1 < NEVER, np.maximum(t1, profile_ts + 600), NEVER)
    t1 = np.where(first14, np.minimum(t1, signup + 14 * DAY - 60), t1)
    t1 = np.where(t1 < win.end, t1, NEVER)
    buyer = t1 < NEVER

    lam = np.array([cfg["segments"][s]["orders_per_month"] for s in seg])
    w = 1.0 - np.exp(-lam)
    p_rep = np.minimum(f["repeat_within_30d"] * w / w[buyer].mean(), 0.95)
    rep = buyer & (rng.random(n) < p_rep)
    t2 = np.where(rep, t1 + rng.integers(HOUR, 30 * DAY, n), NEVER)
    t2 = np.where(t2 < win.end, t2, NEVER)
    return profile_ts, t1, t2


# ----------------------------------------------------------------------------- orders


def _base_orders(cfg, rng, cust, win, t1, t2):
    """Funnel orders plus the steady order process per customer (before campaigns)."""
    n = len(cust)
    seg = cust["segment"].to_numpy()
    existing = cust["existing"].to_numpy()
    segs = cfg["segments"]
    lam_m = np.array([segs[s]["orders_per_month"] for s in seg])
    churn_m = np.array([segs[s]["churn_monthly"] for s in seg])
    fading = np.array([bool(segs[s].get("decay", False)) for s in seg])
    lam = lam_m / (MONTH_DAYS * DAY)

    active_exist = existing & (rng.random(n) < cfg["scale"]["existing_active_share"])
    proc_start = np.where(
        existing, win.start, np.where(t2 < NEVER, t2, np.where(t1 < NEVER, t1 + 30 * DAY, NEVER))
    )
    proc_start = np.minimum(proc_start, win.end)
    origin = np.where(existing, win.start, t1)
    churn_draw = rng.exponential(1.0, n) / np.maximum(churn_m, 1e-9) * MONTH_DAYS * DAY
    churn_ts = np.where(
        existing,
        np.where(active_exist, win.start + churn_draw, win.start),
        np.where(t1 < NEVER, t1 + churn_draw, NEVER),
    )
    churn_ts = churn_ts.astype(np.int64)

    smax = _season_max(cfg)
    half = cfg["fading_half_life_days"] * DAY
    dormant = cfg["dormant_rate_factor"]

    def accept(i, t):
        decay = np.where(fading[i], np.exp(-np.log(2) * np.maximum(t - origin[i], 0) / half), 1.0)
        state = np.where(t < churn_ts[i], 1.0, dormant)
        return decay * state * _season(cfg, t) / smax

    idx, t = _poisson_process(rng, proc_start, np.full(n, win.end), lam * smax, accept)
    t = _time_of_day(rng, t, ORDER_HOURS)
    ok = (t >= proc_start[idx]) & (t < win.end)
    idx, t = idx[ok], t[ok]

    f1 = np.flatnonzero(t1 < NEVER)
    f2 = np.flatnonzero(t2 < NEVER)
    cust_idx = np.concatenate([f1, f2, idx])
    ts = np.concatenate([t1[f1], t2[f2], t])
    source = np.concatenate(
        [np.full(len(f1), "first"), np.full(len(f2), "repeat"), np.full(len(idx), "base")]
    )

    # Last order before history.start (not exported): drives the first win-back audiences.
    signup = cust["signup_ts"].to_numpy()
    pre_active = win.start - rng.integers(DAY, 30 * DAY, n)
    span = np.maximum(win.start - 60 * DAY - signup, DAY)
    pre_lapsed = signup + (rng.random(n) * span).astype(np.int64)
    pre_last = np.where(existing, np.where(active_exist, pre_active, pre_lapsed), -NEVER)
    return cust_idx, ts, source, churn_ts, pre_last


# ----------------------------------------------------------------------------- campaigns

PROMO_NAMES = [
    "Payday Treats",
    "Weekend Double Points",
    "Summer Refresh",
    "Back to School Basics",
    "Autumn Warm-Up",
    "Midweek Boost",
    "Flash Friday",
    "Rainy Day Deals",
]
WINBACK_NAMES = [
    "We Miss You",
    "Come Back Bonus",
    "Your Points Are Waiting",
    "Return Offer",
    "Still There",
    "One More Visit",
]
COST_PER_MSG = {"email": 0.002, "push": 0.001, "sms": 0.03}


def _campaign_schedule(cfg, rng, win) -> pd.DataFrame:
    mix = cfg["campaigns"]["mix"]
    rows = []
    k = mix["onboarding"]
    edges = np.linspace(win.start, win.end, k + 1).astype(np.int64) // DAY * DAY
    for i in range(k):
        rows.append(
            {
                "objective": "onboarding",
                "channel": "email",
                "start": edges[i],
                "end": edges[i + 1] - DAY,
                "campaign_name": f"Welcome Series {i + 1}",
            }
        )
    others = (
        ["promo"] * mix["promo"] + ["win_back"] * mix["win_back"] + ["broadcast"] * mix["broadcast"]
    )
    others = list(np.array(others)[rng.permutation(len(others))])
    days = np.linspace(14, win.days - 12, len(others)).astype(np.int64)
    n_promo = n_wb = 0
    for obj, d in zip(others, days, strict=True):
        start = win.start + int(d) * DAY
        if obj == "promo":
            name, ch = PROMO_NAMES[n_promo % len(PROMO_NAMES)], ["push", "email"][n_promo % 2]
            n_promo += 1
        elif obj == "win_back":
            name, ch = WINBACK_NAMES[n_wb % len(WINBACK_NAMES)], ["email", "sms"][n_wb % 2]
            n_wb += 1
        else:
            name, ch = "Programme Update", "email"
        rows.append(
            {
                "objective": obj,
                "channel": ch,
                "start": start,
                "end": start + 6 * DAY,
                "campaign_name": name,
            }
        )
    camp = pd.DataFrame(rows).sort_values(["start", "objective"], kind="stable")
    camp = camp.reset_index(drop=True)
    camp.insert(0, "campaign_id", np.arange(1, len(camp) + 1))
    c = cfg["campaigns"]
    rules = {
        "onboarding": f"consent_marketing and signed up during the campaign; sent "
        f"{c['onboarding_delay_days']} days after sign-up",
        "promo": f"consent_marketing and ordered in the last {c['promo_active_days']} days",
        "win_back": f"consent_marketing and no order for {c['lapsed_days']}-365 days",
        "broadcast": "consent_marketing (all members)",
    }
    camp["audience_rule"] = camp["objective"].map(rules)
    return camp


def _run_campaigns(cfg, rng, cust, win, camp, orders_c, orders_t, pre_last, profile_ts):
    """Chronological campaign loop (18 iterations, vectorised inside).

    Returns the sends frame, the extra (lift) orders and each customer's unsubscribe time.
    """
    c = cfg["campaigns"]
    n = len(cust)
    signup = cust["signup_ts"].to_numpy()
    consent = cust["consent_initial"].to_numpy()
    existing = cust["existing"].to_numpy()
    unsub_ts = np.full(n, NEVER)
    lift_c, lift_t = [], []
    sends = []
    all_ids = np.arange(n)
    completed_share = cfg["orders"]["status_mix"]["completed"]

    for _, cm in camp.iterrows():
        obj, ch = cm["objective"], cm["channel"]
        oc = np.concatenate([orders_c] + lift_c)
        ot = np.concatenate([orders_t] + lift_t)
        o = np.lexsort((ot, oc))
        keys, sts, scs = _key(oc[o], ot[o], win), ot[o], oc[o]

        if obj == "onboarding":
            members = all_ids[(signup >= cm["start"]) & (signup < cm["end"] + DAY)]
            ref = (
                signup[members]
                + c["onboarding_delay_days"] * DAY
                + rng.integers(0, 6 * HOUR, len(members))
            )
        else:
            t = int(cm["start"])
            members = all_ids[signup < t]
            ref = t + rng.integers(8 * HOUR, 36 * HOUR, len(members))
            last = np.maximum(
                _last_before(keys, sts, scs, members, np.full(len(members), t), win),
                pre_last[members],
            )
            if obj == "promo":
                keep = last >= t - c["promo_active_days"] * DAY
            elif obj == "win_back":
                keep = (last < t - c["lapsed_days"] * DAY) & (last >= t - 365 * DAY)
            else:
                keep = np.ones(len(members), bool)
            members, ref = members[keep], ref[keep]
        ok = consent[members] & (unsub_ts[members] > ref) & (ref < win.end)
        members, ref = members[ok], ref[ok]
        m = len(members)
        hold = rng.random(m) < c["holdout_pct"]
        delivered = ~hold & (rng.random(m) < c["delivery"][ch])
        open_ts = ref + np.minimum(rng.exponential(5 * HOUR, m), 72 * HOUR).astype(np.int64)
        click_ts = open_ts + rng.exponential(15 * 60, m).astype(np.int64) + 5
        opened = delivered & (rng.random(m) < c["open"][ch]) & (open_ts < win.end)
        clicked = opened & (rng.random(m) < c["click"][ch]) & (click_ts < win.end)
        unsub = (
            opened
            & (ch == "email")
            & (rng.random(m) < c["unsubscribe_given_open"])
            & (open_ts + 600 < win.end)
        )
        unsub_ts[members[unsub]] = open_ts[unsub] + rng.integers(60, 600, int(unsub.sum()))

        # Lift: an extra order within 7 days for delivered customers who could buy and were
        # not ordering anyway. The probability is scaled so that the *measured* uplift
        # (treated minus holdout completed-order conversion) matches lift_7d in expectation.
        base_conv = _first_after(keys, sts, scs, members, ref, ref + 7 * DAY, win) >= 0
        can_buy = existing[members] | (profile_ts[members] <= ref)
        eligible = delivered & can_buy & ~base_conv
        q = eligible[~hold].mean() if (~hold).any() else 0.0
        p_lift = min(1.0, c["lift_7d"][obj] / max(q * completed_share, 1e-9))
        lifted = eligible & (rng.random(m) < p_lift)
        lt = ref + rng.integers(HOUR, 7 * DAY, m)
        lt = _time_of_day(rng, lt, ORDER_HOURS)
        lt = np.clip(lt, ref + 600, ref + 7 * DAY - 1)
        lifted &= lt < win.end
        lift_c.append(members[lifted])
        lift_t.append(lt[lifted])

        sends.append(
            pd.DataFrame(
                {
                    "campaign_id": int(cm["campaign_id"]),
                    "cust_idx": members,
                    "is_holdout": hold,
                    "ref_ts": ref,
                    "sent_ts": np.where(hold, NEVER, ref),
                    "delivered": delivered,
                    "opened_ts": np.where(opened, open_ts, NEVER),
                    "clicked_ts": np.where(clicked, click_ts, NEVER),
                    "unsub": unsub,
                }
            )
        )
    s = pd.concat(sends, ignore_index=True)
    return s, np.concatenate(lift_c), np.concatenate(lift_t), unsub_ts


# ----------------------------------------------------------------------------- order details


def _pick_partner(rng, partners, cust_idx, t, fav, n_fav, share):
    pid = partners["partner_id"].to_numpy()
    pop = partners["popularity"].to_numpy()
    joined = partners["joined_ts"].to_numpy()
    until = partners["active_until"].to_numpy()
    m = len(t)
    use_fav = rng.random(m) < share
    which = (rng.random(m) * n_fav[cust_idx]).astype(np.int64)
    choice = np.where(
        use_fav, fav[cust_idx, which], rng.choice(len(pid), size=m, p=pop / pop.sum())
    )
    for _ in range(100):  # rejection: partner must be in the programme at time t
        bad = (t < joined[choice]) | (t >= until[choice])
        if not bad.any():
            break
        choice[bad] = rng.choice(len(pid), size=int(bad.sum()), p=pop / pop.sum())
    else:
        raise RuntimeError("could not place orders at an active partner")
    return choice  # partner row index


def _order_details(cfg, rng, cust, partners, products, win, oc, ot, osrc):
    n_c = len(cust)
    o = np.lexsort((oc, ot))
    oc, ot, osrc = oc[o], ot[o], osrc[o]
    m = len(ot)

    pop = partners["popularity"].to_numpy()
    fav = rng.choice(len(partners), size=(n_c, 3), p=pop / pop.sum())
    n_fav = rng.integers(1, 4, n_c)

    # Partner credited with the sign-up (partner app, or organic sign-up at a till).
    chan = cust["signup_channel"].to_numpy()
    signup = cust["signup_ts"].to_numpy()
    at_partner = (chan == "partner_app") | (
        (chan == "organic") & (rng.random(n_c) < cfg["signups"]["partner_signup_share_organic"])
    )
    first_p = _pick_partner(rng, partners, np.arange(n_c), signup, fav, n_fav, 0.0)
    fav[at_partner, 0] = first_p[at_partner]
    first_partner_id = np.where(at_partner, partners["partner_id"].to_numpy()[first_p], -1)

    prow = _pick_partner(
        rng, partners, oc, ot, fav, n_fav, cfg["orders"]["favourite_partner_share"]
    )
    cat = partners["category"].to_numpy()[prow]
    cats = cfg["categories"]
    online_p = np.array([cats[c]["online_share"] for c in cat])
    channel = np.where(rng.random(m) < online_p, "online", "in_store")
    pays, pmix = (
        list(cfg["orders"]["payment_mix"]),
        np.array(list(cfg["orders"]["payment_mix"].values())),
    )
    pay = np.array(pays)[rng.choice(len(pays), size=m, p=pmix)]
    pay = np.where((pay == "cash") & (channel == "online"), "card", pay)
    sts, smix = (
        list(cfg["orders"]["status_mix"]),
        np.array(list(cfg["orders"]["status_mix"].values())),
    )
    status = np.array(sts)[rng.choice(len(sts), size=m, p=smix)]

    seg = cust["segment"].to_numpy()[oc]
    mult = np.array([cfg["segments"][s]["order_multiplier"] for s in seg])
    lines_mu = np.array([cats[c]["lines"] for c in cat])
    n_lines = np.clip(1 + rng.poisson(lines_mu * mult), 1, 5)

    # Product draw within partner via a stacked cumulative weight table.
    prod_p = products["partner_id"].to_numpy()
    p_index = np.searchsorted(partners["partner_id"].to_numpy(), prod_p)
    w = products["popularity"].to_numpy()
    tot = pd.Series(w).groupby(p_index).transform("sum").to_numpy()
    cum = p_index + pd.Series(w / tot).groupby(p_index).cumsum().to_numpy()
    li = _expand(n_lines)
    target = prow[li] + rng.random(len(li))
    prod_row = np.minimum(np.searchsorted(cum, target, side="right"), len(cum) - 1)
    qty = np.clip(1 + rng.poisson(0.25 * mult[li]), 1, 4)
    price = products["list_price"].to_numpy()[prod_row]
    disc = rng.random(len(li)) < 0.1
    unit_price = np.round(np.where(disc, price * 0.8, price), 2)
    line_total = np.round(qty * unit_price, 2)
    gross = np.round(np.bincount(li, weights=line_total, minlength=m), 2)

    order_id = np.char.add("O", np.char.zfill(np.arange(1, m + 1).astype(str), 7))
    orders = pd.DataFrame(
        {
            "order_id": order_id,
            "customer_id": cust["customer_id"].to_numpy()[oc],
            "partner_id": partners["partner_id"].to_numpy()[prow],
            "order_ts": ot,
            "status": status,
            "gross_amount": gross,
            "channel": channel,
            "payment_method": pay,
            "source": osrc,  # latent: first / repeat / base / lift
            "cust_idx": oc,  # latent
        }
    )
    items = pd.DataFrame(
        {
            "order_item_id": np.arange(1, len(li) + 1),
            "order_id": order_id[li],
            "product_id": products["product_id"].to_numpy()[prod_row],
            "qty": qty,
            "unit_price": unit_price,
        }
    )
    return orders, items, first_partner_id


# ----------------------------------------------------------------------------- points


def _ledger(cfg, rng, cust, partners, rewards, orders, win, churn_ts):
    n = len(cust)
    pts = cfg["points"]
    existing = cust["existing"].to_numpy()
    cid = cust["customer_id"].to_numpy()

    comp = orders[orders["status"] == "completed"]
    rate = partners.set_index("partner_id")["earn_rate_pct"].reindex(comp["partner_id"]).to_numpy()
    earn_pts = np.round(comp["gross_amount"].to_numpy() * rate).astype(np.int64)
    earn_c = comp["cust_idx"].to_numpy()
    earn_t = comp["order_ts"].to_numpy()

    opening = np.where(
        existing,
        np.round(rng.lognormal(np.log(pts["opening_balance_mean"]) - 0.32, 0.8, n) / 10) * 10,
        0,
    ).astype(np.int64)
    opening_exp = np.where(
        existing & (opening > 0), win.start + rng.integers(15 * DAY, 365 * DAY, n), NEVER
    )

    # Earn running totals per customer for balance look-ups.
    o = np.lexsort((earn_t, earn_c))
    ec, et, ep = earn_c[o], earn_t[o], earn_pts[o]
    ekeys = _key(ec, et, win)
    ecum = np.cumsum(ep)
    first_row = np.searchsorted(ec, np.arange(n), side="left")
    before_first = np.where(first_row > 0, ecum[np.maximum(first_row - 1, 0)], 0)

    def earned_by(c, t):
        pos = np.searchsorted(ekeys, _key(c, t, win), side="right") - 1
        pos_c = np.maximum(pos, 0)
        ok = (pos >= 0) & (ec[pos_c] == c)
        return np.where(ok, ecum[pos_c] - before_first[c], 0)

    # Redemption intents: Poisson per customer while a member, capped per customer.
    seg = cust["segment"].to_numpy()
    r_m = np.array([cfg["segments"][s]["redeem_intents_per_month"] for s in seg])
    start = np.maximum(cust["signup_ts"].to_numpy(), win.start)
    dur = np.maximum(win.end - start, 0)
    cnt = rng.poisson(r_m / (MONTH_DAYS * DAY) * dur)
    ic = _expand(cnt)
    it = start[ic] + (rng.random(len(ic)) * dur[ic]).astype(np.int64)
    it = _time_of_day(rng, it, APP_HOURS)
    it = np.clip(it, start[ic], win.end - 1)
    o = np.lexsort((it, ic))
    ic, it = ic[o], it[o]
    rank = np.arange(len(ic)) - np.searchsorted(ic, ic, side="left")

    act = rewards[rewards["is_active"]].sort_values("points_cost", kind="stable")
    costs = act["points_cost"].to_numpy()
    rids = act["reward_id"].to_numpy()

    red_total = np.zeros(n, np.int64)
    rbe = np.zeros(n, np.int64)  # redeemed before the opening balance expires
    red_c, red_t, red_r, red_p = [], [], [], []
    for r in range(pts["max_redemption_rounds"]):
        sel = rank == r
        c, t = ic[sel], it[sel]
        expired = np.where(t >= opening_exp[c], np.maximum(opening[c] - rbe[c], 0), 0)
        bal = opening[c] - expired + earned_by(c, t) - red_total[c]
        k = np.searchsorted(costs, bal, side="right")
        pick = (rng.random(len(c)) * k).astype(np.int64)
        go = k > 0
        c, t, pick, cost = c[go], t[go], pick[go], costs[pick[go]]
        red_total[c] += cost
        before = t < opening_exp[c]
        np.add.at(rbe, c[before], cost[before])
        red_c.append(c)
        red_t.append(t)
        red_r.append(rids[pick])
        red_p.append(cost)
    red_c, red_t = np.concatenate(red_c), np.concatenate(red_t)
    red_r, red_p = np.concatenate(red_r), np.concatenate(red_p)

    o = np.lexsort((red_c, red_t))
    red_c, red_t, red_r, red_p = red_c[o], red_t[o], red_r[o], red_p[o]
    redemptions = pd.DataFrame(
        {
            "redemption_id": np.arange(1, len(red_c) + 1),
            "customer_id": cid[red_c],
            "reward_id": red_r,
            "redeemed_ts": red_t,
            "points_spent": red_p,
            "status": np.where(red_t >= win.end - 2 * DAY, "pending", "fulfilled"),
        }
    )

    exp_amt = np.maximum(opening - rbe, 0)
    has_exp = (opening_exp < win.end) & (exp_amt > 0)
    has_open = opening > 0

    parts = [
        pd.DataFrame(
            {
                "customer_id": cid[has_open],
                "order_id": None,
                "entry_type": "adjust",
                "points": opening[has_open],
                "entry_ts": np.full(int(has_open.sum()), win.start),
                "expires_at": opening_exp[has_open],
            }
        ),
        pd.DataFrame(
            {
                "customer_id": cid[earn_c],
                "order_id": comp["order_id"].to_numpy(),
                "entry_type": "earn",
                "points": earn_pts,
                "entry_ts": earn_t,
                "expires_at": earn_t + 365 * DAY,
            }
        ),
        pd.DataFrame(
            {
                "customer_id": cid[has_exp],
                "order_id": None,
                "entry_type": "expire",
                "points": -exp_amt[has_exp],
                "entry_ts": opening_exp[has_exp],
                "expires_at": NEVER,
            }
        ),
        pd.DataFrame(
            {
                "customer_id": cid[red_c],
                "order_id": None,
                "entry_type": "redeem",
                "points": -red_p,
                "entry_ts": red_t,
                "expires_at": NEVER,
            }
        ),
    ]
    led = pd.concat(parts, ignore_index=True)
    led = sort_ledger(led)
    led.insert(0, "ledger_id", np.arange(1, len(led) + 1))
    return led, redemptions


TYPE_ORDER = {"adjust": 0, "earn": 1, "expire": 2, "redeem": 3}


def sort_ledger(led: pd.DataFrame) -> pd.DataFrame:
    """Chronological, with credits before debits at the same second (balance semantics)."""
    tord = led["entry_type"].map(TYPE_ORDER).to_numpy()
    o = np.lexsort((tord, led["customer_id"].to_numpy(), led["entry_ts"].to_numpy()))
    return led.iloc[o].reset_index(drop=True)


def running_balance(led: pd.DataFrame) -> np.ndarray:
    """Running balance per customer, in each row's position after sort_ledger semantics."""
    tord = led["entry_type"].map(TYPE_ORDER).to_numpy()
    o = np.lexsort((tord, led["entry_ts"].to_numpy(), led["customer_id"].to_numpy()))
    pts = led["points"].to_numpy()[o]
    cust = led["customer_id"].to_numpy()[o]
    cs = np.cumsum(pts)
    start = np.searchsorted(cust, cust, side="left")
    base = np.where(start > 0, cs[np.maximum(start - 1, 0)], 0)
    out = np.empty(len(led), np.int64)
    out[o] = cs - base
    return out


# ----------------------------------------------------------------------------- events


def _events(cfg, rng, cust, win, orders, redemptions, sends, profile_ts, churn_ts, unsub_ts, t1):
    ev = cfg["events"]
    n = len(cust)
    cid = cust["customer_id"].to_numpy()
    signup = cust["signup_ts"].to_numpy()
    existing = cust["existing"].to_numpy()
    seg = cust["segment"].to_numpy()
    devices = list(ev["device_mix"])
    dev_idx = np.searchsorted(np.array(sorted(devices)), cust["device"].to_numpy())
    dev_sorted = np.array(sorted(devices))

    cols = {"cust": [], "ts": [], "type": [], "sess": [], "prop": []}
    next_sess = [0]

    def new_sessions(k):
        s = np.arange(next_sess[0], next_sess[0] + k)
        next_sess[0] += k
        return s

    def add(c, t, typ, sess, prop):
        cols["cust"].append(np.asarray(c))
        cols["ts"].append(np.asarray(t, dtype=np.int64))
        cols["type"].append(np.full(len(c), typ))
        cols["sess"].append(np.asarray(sess))
        cols["prop"].append(
            np.asarray(prop, dtype=object)
            if not np.isscalar(prop)
            else np.full(len(c), prop, dtype=object)
        )

    # Sign-up and profile completion.
    new = np.flatnonzero(~existing & (signup >= win.start))
    s = new_sessions(len(new))
    add(
        new,
        signup[new],
        "signup",
        s,
        np.char.add(np.char.add('{"channel":"', cust["signup_channel"].to_numpy()[new]), '"}'),
    )
    prof = np.flatnonzero(profile_ts < win.end)
    same = (profile_ts[prof] - signup[prof]) < HOUR
    sess_of_signup = np.full(n, -1)
    sess_of_signup[new] = s
    ps = np.where(same, sess_of_signup[prof], new_sessions(len(prof)))
    add(prof, profile_ts[prof], "profile_completed", ps, "{}")

    # Orders: order_placed for every order, first_order for a new member's first ever order.
    oc = orders["cust_idx"].to_numpy()
    ot = orders["order_ts"].to_numpy()
    oprop = np.char.add(
        np.char.add('{"order_id":"', orders["order_id"].to_numpy().astype(str)), '"}'
    )
    osess = new_sessions(len(oc))
    online = orders["channel"].to_numpy() == "online"
    with_open = online & (rng.random(len(oc)) < ev["online_order_app_open"])
    add(
        oc[with_open],
        ot[with_open] - rng.integers(60, 600, int(with_open.sum())),
        "app_open",
        osess[with_open],
        "{}",
    )
    add(oc, ot, "order_placed", osess, oprop)
    first = pd.Series(np.arange(len(oc))).groupby(oc).min().to_numpy()
    first = first[~existing[oc[first]]]
    add(oc[first], ot[first], "first_order", osess[first], oprop[first])

    # Background app sessions.
    segs = cfg["segments"]
    rate = np.array([segs[s]["sessions_per_week"] for s in seg]) / (7 * DAY)
    start = np.maximum(signup, win.start)
    # Members who never buy drift away two weeks after sign-up.
    churn_eff = np.where(t1 < NEVER, churn_ts, np.where(existing, churn_ts, signup + 14 * DAY))
    dorm = ev["dormant_session_factor"]
    wk = np.array(cfg["orders"]["weekday_factor"])
    wmax = wk.max()

    def accept(i, t):
        return np.where(t < churn_eff[i], 1.0, dorm) * wk[day_of_week(t)] / wmax

    bi, bt = _poisson_process(rng, start, np.full(n, win.end), rate * wmax, accept)
    bt = np.clip(_time_of_day(rng, bt, APP_HOURS), start[bi], win.end - 1)
    bs = new_sessions(len(bi))
    add(bi, bt, "app_open", bs, "{}")
    nv = rng.poisson(ev["reward_views_per_session"], len(bi))
    vi = _expand(nv)
    vt = np.minimum(bt[vi] + rng.integers(10, 600, len(vi)), win.end - 1)
    reward_ids = np.arange(1, len(entities.REWARDS) + 1)
    vr = reward_ids[rng.integers(0, len(reward_ids), len(vi))]
    add(
        bi[vi],
        vt,
        "reward_viewed",
        bs[vi],
        np.char.add(np.char.add('{"reward_id":', vr.astype(str)), "}"),
    )

    # Redemptions: a reward view just before, in the same session.
    rc = np.searchsorted(cid, redemptions["customer_id"].to_numpy())
    rt = redemptions["redeemed_ts"].to_numpy()
    rs = new_sessions(len(rc))
    rr = redemptions["reward_id"].to_numpy().astype(str)
    add(
        rc,
        np.maximum(rt - rng.integers(30, 300, len(rc)), start[rc]),
        "reward_viewed",
        rs,
        np.char.add(np.char.add('{"reward_id":', rr), "}"),
    )
    add(
        rc,
        rt,
        "redemption",
        rs,
        np.char.add(
            np.char.add('{"redemption_id":', redemptions["redemption_id"].to_numpy().astype(str)),
            "}",
        ),
    )

    # Unsubscribes from campaign e-mails.
    us = sends[sends["unsub"]]
    uc = us["cust_idx"].to_numpy()
    add(
        uc,
        unsub_ts[uc],
        "unsubscribe",
        new_sessions(len(uc)),
        np.char.add(np.char.add('{"campaign_id":', us["campaign_id"].to_numpy().astype(str)), "}"),
    )

    c = np.concatenate(cols["cust"])
    t = np.concatenate(cols["ts"])
    typ = np.concatenate(cols["type"])
    sess = np.concatenate(cols["sess"])
    prop = np.concatenate(cols["prop"]).astype(str)
    keep = (t >= win.start) & (t < win.end)
    c, t, typ, sess, prop = c[keep], t[keep], typ[keep], sess[keep], prop[keep]

    # Device per session: the member's usual device, sometimes another one.
    usess, inv = np.unique(sess, return_inverse=True)
    sess_cust = np.zeros(len(usess), np.int64)
    sess_cust[inv] = c
    other = rng.random(len(usess)) < ev["other_device_share"]
    shift = rng.integers(1, len(devices), len(usess))
    sdev = np.where(other, (dev_idx[sess_cust] + shift) % len(devices), dev_idx[sess_cust])
    device = dev_sorted[sdev][inv]

    # Arrival order defines event_id; clean arrivals lag the event by up to two minutes.
    arrival = t + rng.integers(0, 120, len(t))
    o = np.lexsort((sess, t, arrival))
    c, t, typ, sess, prop, device, arrival = (
        x[o] for x in (c, t, typ, sess, prop, device, arrival)
    )
    # Session ids numbered by first appearance.
    first_pos = np.unique(sess, return_index=True)
    rank_of = np.empty(first_pos[0].max() + 1, np.int64)
    order_first = np.argsort(first_pos[1], kind="stable")
    rank_of[first_pos[0][order_first]] = np.arange(1, len(order_first) + 1)
    session_id = np.char.add("S", rank_of[sess].astype(str))
    return pd.DataFrame(
        {
            "event_id": np.arange(1, len(t) + 1),
            "customer_id": cid[c],
            "event_ts": t,
            "event_type": typ,
            "session_id": session_id,
            "device": device,
            "properties_json": prop,
            "arrival_ts": arrival,  # latent
        }
    )


# ----------------------------------------------------------------------------- driver


def simulate(cfg: dict, rng: np.random.Generator, win: Window) -> Clean:
    partners = entities.build_partners(cfg, rng, win)
    products = entities.build_products(cfg, rng, partners)
    rewards = entities.build_rewards(partners)
    cust = entities.build_customers(cfg, rng, win)

    profile_ts, t1, t2 = _funnel(cfg, rng, cust, win)
    oc, ot, osrc, churn_ts, pre_last = _base_orders(cfg, rng, cust, win, t1, t2)

    camp = _campaign_schedule(cfg, rng, win)
    sends, lc, lt, unsub_ts = _run_campaigns(
        cfg, rng, cust, win, camp, oc, ot, pre_last, profile_ts
    )
    oc = np.concatenate([oc, lc])
    ot = np.concatenate([ot, lt])
    osrc = np.concatenate([osrc, np.full(len(lc), "lift")])
    orders, items, first_partner_id = _order_details(
        cfg, rng, cust, partners, products, win, oc, ot, osrc
    )

    ledger, redemptions = _ledger(cfg, rng, cust, partners, rewards, orders, win, churn_ts)

    # Conversion: first completed order within 7 days of the (would-be) send time.
    comp = orders[orders["status"] == "completed"]
    cc, ct = comp["cust_idx"].to_numpy(), comp["order_ts"].to_numpy()
    o = np.lexsort((ct, cc))
    pos = _first_after(
        _key(cc[o], ct[o], win),
        ct[o],
        cc[o],
        sends["cust_idx"].to_numpy(),
        sends["ref_ts"].to_numpy(),
        sends["ref_ts"].to_numpy() + 7 * DAY,
        win,
    )
    conv = np.where(pos >= 0, comp["order_id"].to_numpy()[o][np.maximum(pos, 0)], None)

    cid = cust["customer_id"].to_numpy()
    o = np.lexsort(
        (sends["cust_idx"].to_numpy(), sends["ref_ts"].to_numpy(), sends["campaign_id"].to_numpy())
    )
    sends = sends.iloc[o].reset_index(drop=True)
    conv = conv[o]
    campaign_sends = pd.DataFrame(
        {
            "send_id": np.arange(1, len(sends) + 1),
            "campaign_id": sends["campaign_id"].to_numpy(),
            "customer_id": cid[sends["cust_idx"].to_numpy()],
            "is_holdout": sends["is_holdout"].to_numpy(),
            "sent_ts": sends["sent_ts"].to_numpy(),
            "delivered": sends["delivered"].to_numpy(),
            "opened_ts": sends["opened_ts"].to_numpy(),
            "clicked_ts": sends["clicked_ts"].to_numpy(),
            "converted_order_id": conv,
            "ref_ts": sends["ref_ts"].to_numpy(),  # latent
        }
    )

    counts = sends.groupby("campaign_id").size().reindex(camp["campaign_id"], fill_value=0)
    per_msg = camp["channel"].map(COST_PER_MSG).to_numpy()
    camp["budget_amount"] = np.round(
        counts.to_numpy() * per_msg * 10 + rng.integers(200, 900, len(camp)), 2
    )
    campaigns = pd.DataFrame(
        {
            "campaign_id": camp["campaign_id"],
            "campaign_name": camp["campaign_name"],
            "channel": camp["channel"],
            "objective": camp["objective"],
            "audience_rule": camp["audience_rule"],
            "start_date": camp["start"],
            "end_date": camp["end"],
            "budget_amount": camp["budget_amount"],
        }
    )

    events = _events(
        cfg, rng, cust, win, orders, redemptions, sends, profile_ts, churn_ts, unsub_ts, t1
    )

    customers = cust.copy()
    customers["first_partner_id"] = pd.array(
        np.where(first_partner_id > 0, first_partner_id, None), dtype="Int64"
    )
    customers["consent_marketing"] = customers["consent_initial"].to_numpy() & (unsub_ts == NEVER)
    customers["profile_ts"] = profile_ts  # latent
    customers["churn_ts"] = churn_ts  # latent

    return Clean(
        customers=customers,
        partners=partners,
        products=products,
        orders=orders,
        order_items=items,
        points_ledger=ledger,
        rewards=rewards,
        redemptions=redemptions,
        campaigns=campaigns,
        campaign_sends=campaign_sends,
        events=events,
    )
