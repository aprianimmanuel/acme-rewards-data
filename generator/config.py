"""Load and validate config.yaml; time helpers shared by the other modules."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import yaml

DAY = 86_400
HOUR = 3_600
MONTH_DAYS = 30.44

REQUIRED_TOP = (
    "seed",
    "history",
    "scale",
    "segments",
    "funnel",
    "campaigns",
    "points",
    "defects",
    "output",
    "privacy",
    "signups",
    "orders",
    "categories",
    "events",
    "targets",
)


@dataclass(frozen=True)
class Window:
    """History window in epoch seconds: start inclusive, end exclusive (day after `end`)."""

    start: int
    end: int

    @property
    def days(self) -> int:
        return (self.end - self.start) // DAY


def epoch(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    validate(cfg)
    return cfg


def override(cfg: dict, **changes) -> dict:
    """Return a deep copy of cfg with dotted-path overrides, e.g. {"scale.customers": 2000}."""
    out = copy.deepcopy(cfg)
    for dotted, value in changes.items():
        node = out
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    validate(out)
    return out


def validate(cfg: dict) -> None:
    missing = [k for k in REQUIRED_TOP if k not in cfg]
    if missing:
        raise ValueError(f"config.yaml is missing sections: {missing}")
    shares = sum(s["share"] for s in cfg["segments"].values())
    if abs(shares - 1.0) > 1e-9:
        raise ValueError(f"segment shares must sum to 1, got {shares}")
    for name, mix in (
        ("signups.channel_mix", cfg["signups"]["channel_mix"]),
        ("orders.status_mix", cfg["orders"]["status_mix"]),
        ("orders.payment_mix", cfg["orders"]["payment_mix"]),
        ("events.device_mix", cfg["events"]["device_mix"]),
    ):
        if abs(sum(mix.values()) - 1.0) > 1e-9:
            raise ValueError(f"{name} must sum to 1")
    n_partners = sum(c["partners"] for c in cfg["categories"].values())
    if n_partners != cfg["scale"]["partners"]:
        raise ValueError(
            f"categories define {n_partners} partners, scale.partners says "
            f"{cfg['scale']['partners']}"
        )
    n_campaigns = sum(cfg["campaigns"]["mix"].values())
    if n_campaigns != cfg["scale"]["campaigns"]:
        raise ValueError(
            f"campaigns.mix defines {n_campaigns}, scale.campaigns says {cfg['scale']['campaigns']}"
        )
    if not str(cfg["privacy"]["email_domain"]).endswith(".test"):
        raise ValueError("privacy.email_domain must be a reserved .test domain")


def window(cfg: dict) -> Window:
    start = epoch(cfg["history"]["start"])
    end = epoch(cfg["history"]["end"]) + DAY
    if end <= start:
        raise ValueError("history.end must be after history.start")
    return Window(start, end)


def day_of_week(t: np.ndarray) -> np.ndarray:
    """Monday = 0. 1970-01-01 was a Thursday."""
    return ((t // DAY) + 3) % 7


def day_of_month(t: np.ndarray) -> np.ndarray:
    d = t.astype("datetime64[s]").astype("datetime64[D]")
    return (d - d.astype("datetime64[M]")).astype(np.int64) + 1


def fmt_ts(t: np.ndarray) -> np.ndarray:
    """Canonical timestamp text: ISO 8601 UTC, e.g. 2026-05-03T14:22:05Z."""
    s = np.datetime_as_string(np.asarray(t, dtype=np.int64).astype("datetime64[s]"), unit="s")
    return np.char.add(s, "Z")


def fmt_date(t: np.ndarray) -> np.ndarray:
    return np.datetime_as_string(np.asarray(t, dtype=np.int64).astype("datetime64[s]"), unit="D")
