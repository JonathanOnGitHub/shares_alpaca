"""One name, all or nothing: the monthly momentum bot, on Alpaca.

The bot that runs on Trading 212 does this:

  * a monthly screen picks one share
  * the position is held while that share's momentum is positive, and
    flat when it is not
  * the decision is made at the close and executed at the next open
  * a trailing stop from the peak close since entry, with the re-arm
    rule: after a stop-out the name stays flat until the momentum itself
    resets to cash

This is the same thing against Alpaca's paper account, so the execution
and the record live in one place and the fills are visible.

The window is 20 days, not the 5 the Trading 212 bot used. At 30bp a
side the 5-day window flips about 25 round trips a year a name, which is
7.76%/yr of drag, and it consumes the whole gross edge: the same rule
nets -1.17% a year at 5 days against +6.19% at 20. See
technical-backtests/ and docs/T212_HANDOVER.md.

The name comes from the repository's own cross-sectional momentum
ranking, over the dated universe in src/data/universe.py. That is a
stand-in for the Trading 212 screen, which runs on another machine: the
screen's own gates have to be re-derived on the 20-day distribution
before they can be used here.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

logger = logging.getLogger("single_momentum")

WINDOW_DAYS = 20
STOP_PCT = 0.15          # trailing, from the peak close since entry
POSITION_PCT = 0.95       # of equity, all or nothing
COST_PER_SIDE = 0.0015    # 30bp a side, the US-share figure


def state_path(root: Path, label: str = "default") -> Path:
    """The bot's own record, one file per account.

    Two accounts running the same strategy must not share a state file,
    or one bot's position becomes the other bot's.
    """
    p = root / "data" / "state" / f"{label}_single_momentum.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_state(root: Path, label: str = "default") -> dict:
    p = state_path(root, label)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(root: Path, state: dict, label: str = "default") -> None:
    state_path(root, label).write_text(json.dumps(state, indent=2))


def momentum(bars, window: int = WINDOW_DAYS) -> float | None:
    """Simple momentum over the window: the last close against the close
    `window` days before it."""
    if bars is None or len(bars) < window + 1:
        return None
    close = float(bars["close"].iloc[-1])
    then = float(bars["close"].iloc[-1 - window])
    if then <= 0:
        return None
    return close / then - 1.0


def pick_name(client, cfg: dict, exclude: str | None = None) -> str | None:
    """The name for this month, from the repository's momentum ranking.

    The Trading 212 screen picks it from its own gates; that screen is on
    another machine, so the cross-sectional momentum ranking stands in
    until its gates have been re-derived on the 20-day distribution.
    """
    from src.trading import momentum_forward as mf

    signals = mf.get_signals(client, mf.CONFIGS["small"])
    longs = [s for s, d in signals.items() if d > 0 and s != exclude]
    if not longs:
        return None
    return longs[0]


def _submit(client, symbol: str, qty: float, side: str):
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    order = client.trading_client.submit_order(
        MarketOrderRequest(
            symbol=symbol,
            qty=abs(int(qty)),
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
    )
    return order


def _cancel(client, order_id: str | None) -> None:
    if not order_id:
        return
    try:
        client.trading_client.cancel_order_by_id(order_id)
    except Exception as exc:  # noqa: BLE001
        logger.info("stop order %s could not be cancelled: %s", order_id[:8], exc)


def _place_stop(client, symbol: str, qty: float, price: float) -> str | None:
    """A resting sell stop, at the broker, so it fills intraday."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest

    try:
        order = client.trading_client.submit_order(
            StopOrderRequest(
                symbol=symbol,
                qty=abs(int(qty)),
                side=OrderSide.SELL,
                stop_price=round(float(price), 2),
                time_in_force=TimeInForce.GTC,
            )
        )
        return str(order.id)
    except Exception as exc:  # noqa: BLE001
        logger.error("stop order for %s refused: %s", symbol, exc)
        return None


def step(client, root: Path, cfg: dict | None = None, dry_run: bool = False,
        label: str = "default") -> dict:
    """One day's decision: read the tape, act, record."""
    cfg = cfg or {}
    window = int(cfg.get("window_days", WINDOW_DAYS))
    stop_pct = float(cfg.get("stop_pct", STOP_PCT))
    position_pct = float(cfg.get("position_pct", POSITION_PCT))

    state = load_state(root, label)
    account = client.trading_client.get_account()
    equity = float(account.equity)
    positions = {p.symbol: p for p in client.trading_client.get_all_positions()}
    held = next(iter(positions), None)

    out = {
        "at": dt.datetime.now().isoformat(timespec="seconds"),
        "equity": equity,
        "held": held,
        "action": None,
    }

    # ---- an order that has not filled yet is still an order -----------
    pending = state.get("pending")
    if pending:
        out["action"] = f"a {pending['side']} for {pending.get('qty')} {pending.get('symbol')} is still open"
        logger.info("%s", out["action"])
        return out

    # ---- the name for this month ---------------------------------------
    name = state.get("name")
    month = dt.date.today().strftime("%Y-%m")
    if not name or state.get("month") != month:
        logger.info("picking this month's name")
        name = pick_name(client, cfg, exclude=held)
        if not name:
            out["action"] = "no name"
            logger.warning("no name to trade")
            return out
        state = {
            "name": name,
            "month": month,
            "picked_at": out["at"],
            "in_market": False,
            "peak_close": None,
            "stop_order_id": None,
            "rearm": False,
        }
        logger.info("this month: %s", name)
    out["name"] = name

    bars = client.get_bars([name], "Day", 60)
    df = bars.get(name)
    mom = momentum(df, window) if df is not None else None
    out["momentum"] = mom
    logger.info("%s momentum over %dd: %s", name, window, "n/a" if mom is None else f"{mom:+.2%}")

    # ---- flat: is it time in? ------------------------------------------
    if held is None:
        if state.get("rearm") and mom is not None and mom <= 0:
            # the momentum has reset to cash, so the bot is allowed to
            # look for a name again
            state["rearm"] = False
            logger.info("momentum has reset to cash: the bot may trade again")
        if mom is not None and mom > 0 and not state.get("rearm"):
            price = float(df["close"].iloc[-1])
            qty = int((equity * position_pct) / price) if price > 0 else 0
            if qty >= 1:
                if dry_run:
                    out["action"] = f"would buy {qty} {name}"
                else:
                    order = _submit(client, name, qty, "buy")
                    state["pending"] = {"side": "buy", "qty": qty, "symbol": name,
                                        "order_id": str(order.id)}
                    out["action"] = f"bought {qty} {name} (fills at the open)"
                logger.info("%s", out["action"])
            else:
                out["action"] = "cash"
        else:
            out["action"] = "cash"
        save_state(root, state, label)
        return out

    # ---- in the market --------------------------------------------------
    if held != name:
        # something else is held; leave it alone
        out["action"] = f"holding {held}, not {name}"
        save_state(root, state, label)
        return out

    close = float(df["close"].iloc[-1])
    peak = max(float(state.get("peak_close") or close), close)
    state["peak_close"] = peak
    stop_price = peak * (1 - stop_pct)

    # the momentum has turned: go flat at the open
    if mom is not None and mom <= 0:
        if dry_run:
            out["action"] = f"would sell {name}"
        else:
            _cancel(client, state.get("stop_order_id"))
            order = _submit(client, name, float(positions[name].qty), "sell")
            state["pending"] = {"side": "sell", "qty": int(positions[name].qty),
                                    "symbol": name, "order_id": str(order.id)}
            state["stop_order_id"] = None
            out["action"] = f"sold {name} (momentum turned, fills at the open)"
        logger.info("%s", out["action"])
        save_state(root, state, label)
        return out

    # the stop: cancel the old one and rest it at the new peak
    if not dry_run:
        _cancel(client, state.get("stop_order_id"))
        state["stop_order_id"] = _place_stop(
            client, name, float(positions[name].qty), stop_price
        )
    out["stop"] = round(stop_price, 4)
    out["action"] = f"holding {name}, stop {stop_price:.4f}"
    save_state(root, state, label)
    return out


def reconcile(client, root: Path, label: str = "default") -> dict:
    """After the open: what actually filled, and where the peak is.

    The order's own status is the thing to read, not the position: an
    order that has not filled yet still shows no position, and clearing
    the pending state on that would let the bot place a second order
    for the same name.
    """
    state = load_state(root, label)
    pending = state.get("pending")
    if not pending:
        return state

    order_id = pending.get("order_id")
    filled_qty = 0.0
    status = ""
    try:
        order = client.trading_client.get_order_by_id(order_id)
        filled_qty = float(getattr(order, "filled_qty", 0) or 0)
        status = str(getattr(order, "status", ""))
    except Exception as exc:  # noqa: BLE001
        logger.info("order %s unreadable: %s", str(order_id)[:8], exc)
        return state

    if filled_qty > 0:
        if pending["side"] == "buy":
            state["in_market"] = True
            state["peak_close"] = None
        else:
            state["in_market"] = False
            state["peak_close"] = None
            state["stop_order_id"] = None
            # the re-arm rule: after a stop-out the name stays flat until
            # the momentum itself resets to cash
            state["rearm"] = True
        state.pop("pending", None)
        logger.info("order filled: %s %s %s", pending["side"], filled_qty, pending.get("symbol"))
    elif "cancel" in status.lower() or "expire" in status.lower():
        state.pop("pending", None)
        logger.info("order %s did not fill (%s)", str(order_id)[:8], status)
    else:
        logger.info("order %s still open (%s)", str(order_id)[:8], status)
    save_state(root, state, label)
    return state
