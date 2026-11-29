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



def _resolve_env(explicit: str | None) -> tuple[Path, str]:
    """Which credentials file, and what to call this account.

    One strategy per paper account, so each runner has to be told which
    account it is trading. The label comes from the file name, and it
    names the state file too, so two accounts running the same strategy
    cannot read each other's position.

    There is no fallback to another account's file: trading the wrong
    account without saying so is worse than not trading at all.
    """
    path = Path(explicit).expanduser() if explicit else ROOT / ".env.single"
    if not path.exists():
        raise SystemExit(
            f"no credentials file at {path}\n"
            f"This bot trades its own paper account. Put the keys in {path} "
            f"(ALPACA_API_KEY / ALPACA_SECRET_KEY / ALPACA_PAPER=true), or "
            f"pass --env to point it somewhere else."
        )
    values = {}
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        values[k.strip()] = v.strip().strip("'").strip('"')
    if not values.get("ALPACA_API_KEY") or not values.get("ALPACA_SECRET_KEY"):
        raise SystemExit(
            f"{path} has no ALPACA_API_KEY / ALPACA_SECRET_KEY.\n"
            f"Fill them in, or pass --env to point the bot somewhere else."
        )
    label = path.stem if path.stem.startswith(".env") else path.stem
    if label == ".env":
        label = "default"
    return path, label

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="decide and report, place nothing")
    parser.add_argument("--window", type=int, default=20,
                        help="momentum window in days (default 20, not 5)")
    parser.add_argument("--stop", type=float, default=0.15,
                        help="trailing stop from the peak close (default 0.15)")
    parser.add_argument("--env", default=None,
                        help="the credentials file for the account this bot trades")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(message)s")

    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None
    env_path, label = _resolve_env(args.env)
    if load_dotenv is not None and env_path.exists():
        load_dotenv(env_path)
        logger.info("credentials: %s (account '%s')", env_path, label)
    else:
        logger.warning("no credentials file at %s", env_path)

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
    out = sm.step(client, ROOT, cfg, dry_run=args.dry_run, label=label)
    logger.info("action: %s", out.get("action"))

    if not args.dry_run:
        sm.reconcile(client, ROOT, label)

    record = {"run_at": dt.datetime.now().isoformat(timespec="seconds"),
              "dry_run": args.dry_run, **out}
    out_path = ROOT / "reports" / f"single_momentum_{label}_{dt.date.today():%Y%m%d}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2))
    logger.info("wrote %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
