"""Dimension-like entities: partners, products, rewards and the customer base.

All brand, product and place names here are invented for this synthetic dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from faker.providers.person.en_US import Provider as NameProvider

from generator.config import DAY, Window, epoch

# Invented brand names, grouped by category (count must match config categories.*.partners).
PARTNER_NAMES = {
    "cafe": ["Copperkettle Cafe", "Little Fern Coffee", "Morrow and Mug", "Quietbean Roasters"],
    "grocery": ["Greenbasket Market", "Harvest Lane Grocer", "Pantry Pine"],
    "fashion": ["Threadwell", "Loom and Lark", "Northstitch"],
    "electronics": ["Voltmere", "Circuit Sparrow"],
    "pharmacy": ["Mintwell Pharmacy", "Sagebridge Chemist"],
}

# Invented towns.
CITIES = [
    "Port Alder",
    "Kestrel Bay",
    "Westmere",
    "Lindenfield",
    "Brightwater",
    "Northvale",
    "Ashcombe",
    "Riverton Heights",
]
CITY_WEIGHTS = np.array([0.22, 0.17, 0.15, 0.12, 0.11, 0.10, 0.07, 0.06])

PRODUCT_ITEMS = {
    "cafe": [
        ("Flat White", "drinks"),
        ("Oat Latte", "drinks"),
        ("Cold Brew", "drinks"),
        ("Chai Latte", "drinks"),
        ("Mocha", "drinks"),
        ("Matcha Latte", "drinks"),
        ("Croissant", "bakery"),
        ("Banana Bread", "bakery"),
        ("Cinnamon Roll", "bakery"),
        ("Toasted Sandwich", "food"),
        ("Granola Cup", "food"),
        ("Iced Tea", "drinks"),
    ],
    "grocery": [
        ("Sourdough Loaf", "bakery"),
        ("Free Range Eggs", "dairy"),
        ("Oat Milk", "dairy"),
        ("Greek Yoghurt", "dairy"),
        ("Apples", "produce"),
        ("Spinach", "produce"),
        ("Basmati Rice", "pantry"),
        ("Pasta", "pantry"),
        ("Olive Oil", "pantry"),
        ("Ground Coffee", "pantry"),
        ("Chicken Thighs", "meat"),
        ("Dish Soap", "household"),
    ],
    "fashion": [
        ("Linen Shirt", "tops"),
        ("Crew Tee", "tops"),
        ("Wool Jumper", "knitwear"),
        ("Chinos", "bottoms"),
        ("Denim Jacket", "outerwear"),
        ("Canvas Tote", "accessories"),
        ("Scarf", "accessories"),
        ("Trainers", "footwear"),
        ("Rain Coat", "outerwear"),
    ],
    "electronics": [
        ("Wireless Earbuds", "audio"),
        ("Bluetooth Speaker", "audio"),
        ("USB-C Charger", "accessories"),
        ("Smart Watch", "wearables"),
        ("Tablet", "computing"),
        ("Laptop", "computing"),
        ("Monitor", "computing"),
        ("Phone Case", "accessories"),
        ("Action Camera", "cameras"),
    ],
    "pharmacy": [
        ("Vitamin C", "supplements"),
        ("Sunscreen", "skincare"),
        ("Hand Cream", "skincare"),
        ("Allergy Relief", "medicine"),
        ("Plasters", "first_aid"),
        ("Toothpaste", "personal_care"),
        ("Shampoo", "personal_care"),
        ("Cold and Flu Sachets", "medicine"),
    ],
}
VARIANTS = ["", " Large", " Small", " Pack", " Classic", " Deluxe", " Mini", " Twin Pack"]

REWARDS = [
    # (name, points_cost, partner category or None for a programme-wide reward, is_active)
    ("Free Pastry", 300, "cafe", True),
    ("Free Coffee", 450, "cafe", True),
    ("5 USD Voucher", 500, None, True),
    ("Grocery Basket Discount", 800, "grocery", True),
    ("10 USD Voucher", 1000, None, True),
    ("Free Delivery Month", 1200, "grocery", True),
    ("Pharmacy Care Pack", 1500, "pharmacy", True),
    ("20 USD Voucher", 2000, None, True),
    ("Tote Bag", 2200, "fashion", True),
    ("Fashion Voucher", 3000, "fashion", True),
    ("Earbuds Discount", 4000, "electronics", True),
    ("50 USD Voucher", 5000, None, True),
    ("Summer Drink Pass", 900, "cafe", False),  # retired before the export
    ("Charity Donation 5 USD", 500, None, True),
]


def _weights(d: dict) -> tuple[list, np.ndarray]:
    keys = list(d)
    return keys, np.array([d[k] for k in keys], dtype=float)


def build_partners(cfg: dict, rng: np.random.Generator, win: Window) -> pd.DataFrame:
    rows = []
    pid = 1
    for cat, spec in cfg["categories"].items():
        names = PARTNER_NAMES[cat]
        if spec["partners"] > len(names):
            raise ValueError(f"only {len(names)} invented names for category {cat}")
        lo, hi = spec["earn"]
        for i in range(spec["partners"]):
            rows.append(
                {
                    "partner_id": pid,
                    "partner_name": names[i],
                    "category": cat,
                    "earn_lo": lo,
                    "earn_hi": hi,
                    "within_cat": i,
                }
            )
            pid += 1
    p = pd.DataFrame(rows)
    n = len(p)
    p["city"] = np.array(CITIES)[rng.choice(len(CITIES), size=n, p=CITY_WEIGHTS)]
    p["earn_rate_pct"] = np.round(p["earn_lo"] + rng.random(n) * (p["earn_hi"] - p["earn_lo"]), 1)
    joined = win.start - rng.integers(120, 900, size=n) * DAY
    # Popularity within a category: first partner is the biggest.
    share = np.array([cfg["categories"][c]["popularity"] for c in p["category"]])
    rank = p["within_cat"].to_numpy()
    within = 1.0 / (1.0 + 0.5 * rank)
    norm = p.assign(w=within).groupby("category")["w"].transform("sum").to_numpy()
    p["popularity"] = share * within / norm

    life = cfg["partner_lifecycle"]
    # The last cafe joins mid-history; the second fashion partner leaves the programme.
    late = int(p.index[(p["category"] == "cafe")].max())
    leaver = int(p.index[(p["category"] == "fashion")][1])
    joined[late] = epoch(life["late_joiner_joined"])
    p["joined_ts"] = joined
    p["active_until"] = win.end
    p.loc[leaver, "active_until"] = epoch(life["leaver_last_day"]) + DAY
    p["is_active"] = p["active_until"] >= win.end
    return p.drop(columns=["earn_lo", "earn_hi", "within_cat"])


def build_products(cfg: dict, rng: np.random.Generator, partners: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for _, prt in partners.iterrows():  # 14 partners, not per-row data
        cat = prt["category"]
        spec = cfg["categories"][cat]
        items = PRODUCT_ITEMS[cat]
        n = spec["products"]
        k = np.arange(n)
        base = [items[i % len(items)] for i in k]
        names = [
            b[0] + VARIANTS[(i // len(items)) % len(VARIANTS)] for i, b in zip(k, base, strict=True)
        ]
        price = np.exp(rng.normal(spec["price_mu"], spec["price_sigma"], size=n))
        price = np.round(np.maximum(price, 0.5), 2)
        frames.append(
            pd.DataFrame(
                {
                    "partner_id": prt["partner_id"],
                    "product_name": names,
                    "category": [b[1] for b in base],
                    "list_price": price,
                    "unit_cost": np.round(price * (0.35 + 0.35 * rng.random(n)), 2),
                    # Pricier items sell less often.
                    "popularity": rng.gamma(1.5, 1.0, size=n) * price**-0.6,
                }
            )
        )
    prod = pd.concat(frames, ignore_index=True)
    prod.insert(0, "product_id", np.arange(1, len(prod) + 1))
    return prod


def build_rewards(partners: pd.DataFrame) -> pd.DataFrame:
    first_by_cat = partners.groupby("category")["partner_id"].min()
    rows = []
    for i, (name, cost, cat, active) in enumerate(REWARDS, start=1):
        rows.append(
            {
                "reward_id": i,
                "reward_name": name,
                "points_cost": cost,
                "partner_id": None if cat is None else int(first_by_cat[cat]),
                "is_active": active,
            }
        )
    r = pd.DataFrame(rows)
    r["partner_id"] = r["partner_id"].astype("Int64")
    return r


def _signup_day_weights(cfg: dict, win: Window) -> tuple[np.ndarray, np.ndarray, list]:
    """Per-day sign-up weight for the in-history sign-ups, plus per-bump extra weight."""
    days = np.arange(win.days)
    t = win.start + days * DAY
    dow = ((t // DAY) + 3) % 7
    base = np.array(cfg["signups"]["weekday_lift"])[dow] * (
        1.0 + cfg["signups"]["growth_per_week"] * days / 7.0
    )
    bumps = []
    for b in cfg["signups"]["bumps"]:
        s = (epoch(b["start"]) - win.start) // DAY
        w = np.zeros(win.days)
        w[s : s + b["days"]] = base[s : s + b["days"]] * b["extra"]
        bumps.append((b["channel"], w))
    return t, base, bumps


def build_customers(cfg: dict, rng: np.random.Generator, win: Window) -> pd.DataFrame:
    """Customer base with latent attributes (segment etc.) that are not exported."""
    n = cfg["scale"]["customers"]
    n_exist = int(round(n * cfg["scale"]["existing_share"]))
    n_new = n - n_exist

    # In-history sign-up days: base seasonality plus campaign bursts (with their own channel).
    t_days, base, bumps = _signup_day_weights(cfg, win)
    comp = [base] + [w for _, w in bumps]
    totals = np.array([c.sum() for c in comp])
    which = rng.choice(len(comp), size=n_new, p=totals / totals.sum())
    day_idx = np.empty(n_new, dtype=np.int64)
    for k, c in enumerate(comp):  # one vectorised draw per component (3 components)
        m = which == k
        day_idx[m] = rng.choice(len(c), size=int(m.sum()), p=c / c.sum())
    hour_w = np.array(
        [1, 0.5, 0.3, 0.2, 0.2, 0.4, 1, 2, 3, 3, 3, 3.5, 4, 3.5, 3, 3, 3.5, 4, 5, 5.5, 5, 4, 3, 2],
        dtype=float,
    )
    sod = rng.choice(24, size=n_new, p=hour_w / hour_w.sum()) * 3600 + rng.integers(0, 3600, n_new)
    signup_new = t_days[day_idx] + sod

    channels, mix = _weights(cfg["signups"]["channel_mix"])
    ch_new = np.array(channels)[rng.choice(len(channels), size=n_new, p=mix)]
    for k, (bch, _) in enumerate(bumps, start=1):
        ch_new[which == k] = bch

    lo, hi = cfg["signups"]["existing_signup_days_before"]
    signup_exist = win.start - rng.integers(lo * DAY, hi * DAY, size=n_exist)
    ch_exist = np.array(channels)[rng.choice(len(channels), size=n_exist, p=mix)]

    signup = np.concatenate([signup_exist, signup_new])
    channel = np.concatenate([ch_exist, ch_new])
    existing = np.concatenate([np.ones(n_exist, bool), np.zeros(n_new, bool)])
    # customer_id follows sign-up order, like a real sequence.
    order = np.argsort(signup, kind="stable")
    signup, channel, existing = signup[order], channel[order], existing[order]

    seg_names, seg_share = _weights({k: v["share"] for k, v in cfg["segments"].items()})
    seg = np.array(seg_names)[rng.choice(len(seg_names), size=n, p=seg_share)]
    for ch, shares in cfg.get("segments_by_channel", {}).items():
        m = (channel == ch) & ~existing
        keys = list(shares)
        p = np.array([shares[k] for k in keys])
        seg[m] = np.array(keys)[rng.choice(len(keys), size=int(m.sum()), p=p / p.sum())]

    first_names = list(NameProvider.first_names)
    last_names = list(NameProvider.last_names)
    fn = np.array(first_names)[rng.integers(0, len(first_names), size=n)]
    ln = np.array(last_names)[rng.integers(0, len(last_names), size=n)]
    cid = np.arange(1, n + 1)
    domain = cfg["privacy"]["email_domain"]
    sep = np.array([".", "_", ""])[rng.choice(3, size=n, p=[0.6, 0.2, 0.2])]
    local = np.char.add(
        np.char.add(np.char.add(np.char.lower(fn), sep), np.char.lower(ln)), cid.astype(str)
    )
    email = np.char.add(local, "@" + domain)

    birth = rng.integers(1950, 2008, size=n).astype(float)
    birth[rng.random(n) < 0.15] = np.nan

    devices, dmix = _weights(cfg["events"]["device_mix"])
    return pd.DataFrame(
        {
            "customer_id": cid,
            "signup_ts": signup.astype(np.int64),
            "email": email,
            "full_name": np.char.add(np.char.add(fn, " "), ln),
            "birth_year": pd.array(birth, dtype="Int64"),
            "city": np.array(CITIES)[rng.choice(len(CITIES), size=n, p=CITY_WEIGHTS)],
            "signup_channel": channel,
            "consent_initial": rng.random(n) < cfg["campaigns"]["consent_rate"],
            "is_test": np.zeros(n, bool),
            # latent, not exported
            "existing": existing,
            "segment": seg,
            "device": np.array(devices)[rng.choice(len(devices), size=n, p=dmix)],
        }
    )
