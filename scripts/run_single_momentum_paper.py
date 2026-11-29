#!/usr/bin/env python3
"""Run the one-name momentum bot on the paper account.

The bot that runs on Trading 212, ported to Alpaca: one name a month,
held while its momentum is positive, flat when it is not, with a
trailing stop. See src/trading/single_momentum.py.

Run it after the close, so the decision sees today's close and the
order fills at the next open:

    python scripts/run_single_momentum_paper.py
    python scripts/run_single_momentum_paper.py --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logger = logging.getLogger("single_momentum_paper")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="decide and report, place nothing")
    parser.add_argument("--window", type=int, default=20,
                        help="momentum window in days (default 20, not 5)")
    parser.add_argument("--stop", type=float, default=0.15,
                        help="trailing stop from the peak close (default 0.15)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(message)s")

    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None
    if load_dotenv is not None:
        for candidate in (ROOT / ".env",
                          Path.home() / "Personal/Trading/shares_alpaca/.env"):
            if candidate.exists():
                load_dotenv(candidate)
                break

    import os

    from src.data.alpaca_client import AlpacaClient
    from src.trading import single_momentum as sm

    paper = os.getenv("ALPACA_PAPER", "true").strip().lower() in ("1", "true", "yes")
    client = AlpacaClient(paper=paper)
    account = client.trading_client.get_account()
    logger.info(
        "account %s  equity %.2f  cash %.2f  (%s)",
        account.status, float(account.equity), float(account.cash),
        "paper" if paper else "live",
    )

    cfg = {"window_days": args.window, "stop_pct": args.stop}
    out = sm.step(client, ROOT, cfg, dry_run=args.dry_run)
    logger.info("action: %s", out.get("action"))

    if not args.dry_run:
        sm.reconcile(client, ROOT)

    record = {"run_at": dt.datetime.now().isoformat(timespec="seconds"),
              "dry_run": args.dry_run, **out}
    out_path = ROOT / "reports" / f"single_momentum_{dt.date.today():%Y%m%d}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2))
    logger.info("wrote %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
