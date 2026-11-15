"""Command line entry point: `python -m generator.cli --config config.yaml [--check]`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from generator import checks
from generator.behavior import simulate
from generator.config import load_config, window
from generator.defects import expected_counts, inject
from generator.export import write_all
from generator.truth import compute_truth


def generate(cfg: dict, out_dir: Path) -> dict:
    """Build clean data, truth, bronze tables and manifest; write them under out_dir."""
    win = window(cfg)
    rng = np.random.default_rng(cfg["seed"])
    clean = simulate(cfg, rng, win)
    exp = expected_counts(cfg, clean)
    truth = compute_truth(clean, cfg, win, exp)
    bronze, manifest, _ = inject(clean, cfg, rng, win)
    counts = write_all(out_dir, bronze, manifest, truth, cfg)
    return {"clean": {k: len(v) for k, v in clean.tables().items()}, "bronze": counts}


def _size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Acme Rewards synthetic dataset generator")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=None, help="output directory (default: output.dir)")
    ap.add_argument(
        "--check", action="store_true", help="verify the written output instead of generating it"
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out_dir = Path(args.out or cfg["output"]["dir"])
    if args.check:
        report = checks.run_checks(cfg, out_dir)
        print(report.text())
        return 0 if report.ok else 1

    t0 = time.time()
    counts = generate(cfg, out_dir)
    print(f"{'table':<16}{'clean':>10}{'bronze':>10}")
    for name, n in counts["bronze"].items():
        print(f"{name:<16}{counts['clean'][name]:>10,}{n:>10,}")
    print(f"wrote {out_dir}/ ({_size_mb(out_dir):.1f} MB) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
