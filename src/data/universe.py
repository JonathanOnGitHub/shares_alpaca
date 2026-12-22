"""A dated universe, not a hand-picked list.

The momentum bot used to rank a fixed list of 52 tickers - PLTR, COIN,
MDB, DDOG and the rest - that happened to be winners. That is the
survivorship bias the repo's own Experiment 11 debunks: the same rule
with the universe rolled annually instead of fixed compounds 952%, not
1,512%.

A true point-in-time membership needs a historical constituent feed,
which this does not have. What it can do is close the bigger gap: a
broad universe, filtered at each rebalance using only prices known on
the day, and snapshotted with its date so every rebalance is
reproducible and every past universe can be recovered.

The universe is the broker's own list of tradable US equities - about
8,700 names - so anything this selects is something the account can
actually trade. The residual bias, today's listed names rather than the
names listed then, is the one the repo's technical backtests already
document in their own headers.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# The broker will not serve more than ten thousand data points in one
# historical response, so the universe is fetched in chunks sized to
# stay under it.
MAX_POINTS_PER_REQUEST = 9_000


def universe_dir(cfg) -> Path:
    p = Path(cfg.get("data_dir", "data")) / "universe"
    p.mkdir(parents=True, exist_ok=True)
    return p


def tradable_equities(client) -> list[str]:
    """Every US equity the broker says it can trade.

    The broker's list is the one that matters: a name it will not quote
    is a name the account cannot buy.
    """
    from alpaca.trading.requests import GetAssetsRequest

    assets = client.trading_client.get_all_assets(GetAssetsRequest(status="active"))
    out = []
    for a in assets:
        if not getattr(a, "tradable", False):
            continue
        if getattr(a, "asset_class", "") != "us_equity":
            continue
        if getattr(a, "exchange", "") not in ("NASDAQ", "NYSE", "AMEX"):
            continue
        out.append(a.symbol)
    return sorted(set(out))


def _price_and_liquidity(client, symbols: list[str], days: int) -> dict[str, dict]:
    """The last close and the average dollar volume, per name.

    Only bars up to now are used, and the request stops short of the
    present: the feed will not serve the last half hour, and a request
    that reaches into it is refused outright.
    """
    import numpy as np
    import pandas as pd
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    end = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=45)
    start = end - dt.timedelta(days=days)
    out: dict[str, dict] = {}
    per_request = max(1, MAX_POINTS_PER_REQUEST // days)
    for i in range(0, len(symbols), per_request):
        chunk = symbols[i : i + per_request]
        try:
            req = StockBarsRequest(
                symbol_or_symbols=chunk,
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
                adjustment="split",
                feed="sip",
            )
            bars = client.data_client.get_stock_bars(req)
        except Exception as exc:  # noqa: BLE001
            logger.warning("universe: chunk of %d failed: %s", len(chunk), exc)
            continue
        for sym, rows in (bars.data or {}).items():
            if not rows:
                continue
            closes = [float(r.close) for r in rows if r.close]
            volumes = [float(r.volume) for r in rows if r.volume is not None]
            if not closes:
                continue
            out[sym] = {
                "close": closes[-1],
                "dollar_volume": float(np.mean(np.array(closes[-20:]) * np.array(volumes[-20:])))
                if len(closes) >= 20 and len(volumes) >= 20
                else 0.0,
                "bars": len(closes),
            }
    return out


def build(
    cfg: dict,
    client,
    *,
    as_of: dt.date | None = None,
    min_price: float = 2.0,
    max_price: float = 30.0,
    min_dollar_volume: float = 1_000_000.0,
    max_names: int = 2_000,
    history_days: int = 400,
) -> dict:
    """The universe for a date, and the snapshot that records it."""
    as_of = as_of or dt.date.today()
    names = tradable_equities(client)
    logger.info("universe: %d tradable US equities", len(names))
    stats = _price_and_liquidity(client, names, history_days)
    logger.info("universe: %d of them have bars", len(stats))

    keep = []
    for sym, s in stats.items():
        if not (min_price <= s["close"] <= max_price):
            continue
        if s["dollar_volume"] < min_dollar_volume:
            continue
        keep.append(sym)
    keep.sort(key=lambda s: -stats[s]["dollar_volume"])
    keep = keep[:max_names]

    snapshot = {
        "as_of": as_of.isoformat(),
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "source": "the broker's tradable US equities, filtered on price and liquidity",
        "criteria": {
            "min_price": min_price,
            "max_price": max_price,
            "min_dollar_volume": min_dollar_volume,
            "max_names": max_names,
            "history_days": history_days,
        },
        "universe_size": len(names),
        "symbols": keep,
    }
    path = universe_dir(cfg) / f"{as_of.isoformat()}.json"
    path.write_text(json.dumps(snapshot, indent=1))
    logger.info("universe: %d names passed, snapshot at %s", len(keep), path)
    return snapshot


def load_or_build(
    cfg: dict,
    client,
    *,
    max_age_days: int = 30,
    **kwargs,
) -> dict:
    """The universe for today, rebuilt when the snapshot is getting old.

    A snapshot built for different criteria is not the universe that was
    asked for - the backtest harness and the live bot want different
    ones - so the criteria are compared, not just the date.
    """
    as_of = dt.date.today()
    path = universe_dir(cfg) / f"{as_of.isoformat()}.json"
    if path.exists():
        try:
            snap = json.loads(path.read_text())
            built = dt.date.fromisoformat(snap["built_at"][:10])
            wanted = snap.get("criteria") or {}
            same = all(
                abs(float(wanted.get(k, -1)) - float(v)) < 1e-9
                for k, v in kwargs.items()
                if isinstance(v, (int, float))
            )
            if (as_of - built).days < max_age_days and snap.get("symbols") and same:
                logger.info("universe: using the snapshot from %s", snap["built_at"])
                return snap
            if not same:
                logger.info(
                    "universe: the snapshot was built with different criteria - rebuilding"
                )
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    try:
        return build(cfg, client, as_of=as_of, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.error("universe: could not be built: %s", exc)
        return {"as_of": as_of.isoformat(), "symbols": [], "error": str(exc)}


def chunks(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]
