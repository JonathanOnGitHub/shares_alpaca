#!/usr/bin/env python3
"""Put a strategy's paper-account keys into the .env, without fumbling them.

Alpaca shows two strings on the same page - the API Key ID and the Secret
Key - and pasting the wrong one twice is easy. This asks for both, checks
them, and refuses to write a secret that is really the key.

    python scripts/set_paper_keys.py ALPACA_ONE_NAME_MOMENTUM
"""
from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: set_paper_keys.py <PREFIX>   e.g. ALPACA_ONE_NAME_MOMENTUM")
        return 2
    prefix = sys.argv[1].strip().upper()
    key_var = f"{prefix}_API_KEY"
    secret_var = f"{prefix}_SECRET_KEY"

    print(f"Account: {prefix}")
    print("Alpaca's paper account page shows the API Key ID and the Secret Key")
    print("as two separate strings. The secret is the long one.\n")

    key = getpass.getpass("API Key ID   : ").strip()
    secret = getpass.getpass("Secret Key  : ").strip()

    if not key or not secret:
        print("both are needed")
        return 1
    if key == secret:
        print("\nThose are the same string. The API Key ID and the Secret Key")
        print("are two different values on the same page - paste the second one")
        print("for the secret.")
        return 1
    if len(secret) < 40:
        print(f"\nThe secret is {len(secret)} characters; Alpaca's are 44. That")
        print("looks like the key again, or a truncated paste.")
        return 1

    # check them against the paper endpoint before writing anything
    import requests

    r = requests.get(
        "https://paper-api.alpaca.markets/v2/account",
        headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret},
        timeout=30,
    )
    if r.status_code != 200:
        print(f"\nAlpaca rejected them: {r.status_code} {r.text[:120]}")
        print("Nothing was written.")
        return 1
    acct = r.json()
    print(f"\nauthenticated: account {acct.get('account_number')}, "
          f"{acct.get('status')}, equity {acct.get('equity')} {acct.get('currency')}")

    lines = []
    if ENV.exists():
        lines = ENV.read_text().splitlines()
    out = []
    for line in lines:
        if line.split("=")[0].strip() in (key_var, secret_var):
            continue
        out.append(line)
    out.append(f"{key_var}={key}")
    out.append(f"{secret_var}={secret}")
    ENV.write_text("\n".join(out).rstrip() + "\n")
    os.chmod(ENV, 0o600)
    print(f"written to {ENV} (mode 600)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
