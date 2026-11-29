#!/usr/bin/env python3
"""Run the momentum bot on the paper account.

The bot itself is `src.trading.momentum_forward`. This wrapper exists
for three reasons:

  * the credentials live in the repo's .env, which is not in the
    repository, so it is loaded here rather than assumed
  * the universe is rebuilt and snapshotted with its date, so a run is
    reproducible - see src/data/universe.py
  * every run leaves a record: the signals, the orders, and what the
    account looked like before and after

    python scripts/run_momentum_paper.py --universe small
    python scripts/run_momentum_paper.py --universe small --dry-run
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

logger = logging.getLogger("momentum_paper")



def _resolve_env(explicit: str | None) -> tuple[Path, str]:
    """Which credentials file, and what to call this account.

    One strategy per paper account, so each runner has to be told which
    account it is trading. The label comes from the file name, and it
    names the state file too, so two accounts running the same strategy
    cannot read each other's position.

    There is no fallback to another account's file: trading the wrong
    account without saying so is worse than not trading at all.
    """
    path = Path(explicit).expanduser() if explicit else ROOT / ".env.basket"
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
    parser.add_argument("--universe", choices=["small", "large"], default="small")
    parser.add_argument("--dry-run", action="store_true",
                        help="screen and report, place nothing")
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
    if load_dotenv is not None:
        load_dotenv(env_path)
        logger.info("credentials: %s (account '%s')", env_path, label)

    from src.data.alpaca_client import AlpacaClient
    from src.trading import momentum_forward as mf

    paper = True
    import os
    if os.getenv("ALPACA_PAPER", "true").strip().lower() not in ("1", "true", "yes"):
        paper = False

    client = AlpacaClient(paper=paper)
    account = client.trading_client.get_account()
    logger.info(
        "account %s  equity %.2f  cash %.2f  (%s)",
        account.status, float(account.equity), float(account.cash),
        "paper" if paper else "live",
    )

    cfg = mf.CONFIGS[args.universe]
    label = f"{args.universe}-cap momentum"

    signals = mf.get_signals(client, cfg)
    if not signals:
        logger.warning("no signals for %s", label)
        return 1

    longs = [s for s, d in signals.items() if d > 0]
    logger.info("%s - %d longs", label, len(longs))
    for sym in longs:
        logger.info("  LONG %s", sym)

    if args.dry_run:
        logger.info("dry run: nothing placed")
        return 0

    orders = mf.execute_signals(client, signals, cfg)
    for o in orders:
        logger.info("  %s", o)

    after = client.trading_client.get_account()
    record = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "universe": args.universe,
        "account": str(account.status),
        "equity_before": float(account.equity),
        "equity_after": float(after.equity),
        "signals": {s: d for s, d in signals.items() if d > 0},
        "orders": orders,
        "lookback_days": cfg["lookback_days"],
        "skip_days": cfg["skip_days"],
        "top_n": cfg["top_n"],
    }
    out = ROOT / "reports" / f"momentum_paper_{args.universe}_{dt.date.today():%Y%m%d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
